"""Restricted F1 smoke cohort and adapters for unchanged Phase 3 models."""
import json
import numpy as np
import torch

from .phase3_baselines import MODELS
from .phase5_dataset import Phase5Dataset, circular_inputs, circular_targets, manifest, transform
from .phase5_metrics import LINEAR, balanced_loss, physical
from .phase5_preprocessing import eligibility, fit, geometry, save
from .phase5_raw import CACHE, OUT, START, check, digest
from .phase5_split_design import FEATURES

TRAIN = [str(START+i) for i in range(8,16)]
INNER = [str(START+i) for i in range(377,381)]
SAMPLE = 512


def subset_stats(raw, ref, static):
    # Rebase the shared fitter on Nov 2, the first usable history day.
    train = raw[1:16]
    ids = eligibility(train,ref[1:16],15)
    stats = fit(train,static,ids,15,"F1")
    for key in ("features","targets","delta"):
        for bound in ("start","end"):
            stats[key][bound] = str(np.datetime64(stats[key][bound])+1)
    check(stats["targets"]["start"] == TRAIN[0] and stats["targets"]["end"] == TRAIN[-1],
          "Invalid smoke dates")
    return ids, stats


def prepare(folder):
    report = json.loads((OUT/"preprocessing_manifest.json").read_text())
    check(report["features"] == FEATURES and report["targets"] == FEATURES[:8]
          and report["wind"] == "B" and report["units"][7] == "hPa", "Invalid schema")
    for name, sha in report["protocol"].items():
        check(digest(OUT/name) == sha, "Changed protocol")
    check(digest(CACHE/"sources.npz") == report["files"]["sources.npz"]["sha256"], "Static grid")
    with np.load(CACHE/"sources.npz") as src:
        static, nodes = src["static"], src["nodes"]
    raw = np.load(CACHE/"daily.npy","r")
    ids, stats = subset_stats(raw,np.load(CACHE/"reference_A.npy","r"),static)
    graph = geometry(static,nodes,ids,stats["features"]["scale"][8])
    check(len(ids) == 12225 and graph["edge_index"].shape == (2,97800), "Smoke graph")
    save(folder/"scaler.json",stats)
    np.savez(folder/"graph.npz",**graph)


class SmokeData(Phase5Dataset):
    """Same lazy indexing as Phase5Dataset, no full-fold scaler or fitted masks."""
    def __init__(self, folder, split):
        dates = {"train":TRAIN, "inner_validation":INNER}[split]
        self.rows = [r for r in manifest() if r["fold"] == "F1" and r["split"] == split
                     and r["target_date"] in dates]
        check([r["target_date"] for r in self.rows] == dates, "Invalid subset")
        self.split = split
        self.folder, self.fold, self.scaled = folder, "F1", False
        self.stats = json.loads((folder/"scaler.json").read_text())
        with np.load(folder/"graph.npz") as graph:
            self.graph = dict(graph)
        self.ids, self.nodes = self.graph["indices"], self.graph["nodes"]
        self.raw = np.load(CACHE/"daily.npy","r")
        # Selected histories have complete support. Parent history() rejects any gap.
        self.age = np.broadcast_to(np.uint8(0),(381,len(self.ids),8))
        self.means = np.full((381,8),np.nan)
        self.usable_indices = np.arange(len(dates))

    def __getstate__(self):
        return dict(folder=self.folder,split=self.split)

    def __setstate__(self,state):
        self.__init__(**state)


def training_item(dataset, index):
    check(dataset.split == "train" and len(dataset) == 8, "Training split required")
    item = dataset[index]
    check(item["target_date"] == TRAIN[index], "Forbidden training date")
    return item


def encode(item, stats):
    x = item["x"]
    check(x.shape == (7,len(item["nodes"]),13) and np.isfinite(x).all(), "Invalid history")
    # Persistence is in physical units and must be mapped through TARGET moments.
    base = transform(x[-1,:,:8],stats["targets"])[:,LINEAR]
    return circular_inputs(transform(x,stats["features"])), base


def labels(item, stats):
    return circular_targets(transform(item["y"],stats["targets"]))


def ridge_fit(dataset):
    rng = np.random.default_rng(42)
    xs, ys, masks = [], [], []
    for i in range(8):
        item = training_item(dataset,i)
        idx = rng.choice(len(item["nodes"]),SAMPLE,replace=False)
        x, _ = encode(item,dataset.stats)
        xs.append(x[:,idx].transpose(1,0,2).reshape(SAMPLE,98))
        ys.append(labels(item,dataset.stats)[idx])
        masks.append(item["valid_targets"][idx][:,LINEAR+[6,6]])
    x = np.column_stack((np.concatenate(xs).astype(float),np.ones(SAMPLE*8)))
    y, mask = np.concatenate(ys), np.concatenate(masks)
    penalty = np.diag([1.]*98+[0.])
    coefficients = []
    for j, valid in enumerate(mask.T):
        check(valid.any(),"Empty Ridge target")
        a = x[valid]
        coefficients.append(np.linalg.solve(a.T@a+penalty, a.T@y[valid,j]))
    result = np.column_stack(coefficients)
    check(np.isfinite(result).all(),"Nonfinite Ridge fit")
    return torch.from_numpy(result)


def forward(model, item, stats, edges):
    x, base = encode(item,stats)
    return model(torch.as_tensor(x,device=edges.device)[None],edges,None,None,
                 torch.as_tensor(base,device=edges.device)[None])


def step(model, optimizer, dataset, index, edges):
    item = training_item(dataset,index)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    linear, direction = forward(model,item,dataset.stats,edges)
    truth = torch.as_tensor(labels(item,dataset.stats),device=edges.device)[None]
    mask = torch.as_tensor(item["valid_targets"],device=edges.device)[None]
    loss = balanced_loss(linear,direction,truth,mask,dataset.stats)
    check(torch.isfinite(loss).item(),"Nonfinite loss")
    loss.backward()
    check(all(p.grad is not None for p in model.parameters()),"Absent gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), norm.item()


@torch.inference_mode()
def predict(name, model, item, stats, edges):
    latest = item["x"][-1,:,:8]
    if name == "persistence":
        return latest.copy()
    if name == "ridge":
        x, _ = encode(item,stats)
        z = x.transpose(1,0,2).reshape(len(latest),98)
        out = z @ model[:-1].numpy() + model[-1].numpy()
        linear, direction = out[:,:7],out[:,7:]
    else:
        model.eval()
        linear, direction = (a[0].cpu().numpy() for a in forward(model,item,stats,edges))
    return physical(linear,direction,latest[:,6],stats)

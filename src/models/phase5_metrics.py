"""Phase 5 masked loss and physical-unit engineering diagnostics."""
import numpy as np
import torch

from .phase5_raw import check

LINEAR = [0, 1, 2, 3, 4, 5, 7]


def balanced_loss(linear, direction, encoded, mask, stats):
    """Operate in target z space except for the unit direction pair."""
    keep = mask[..., LINEAR]
    angular = mask[..., 6]
    if not keep.reshape(-1,7).any(0).all() or not angular.any():
        raise ValueError("Missing entire training target")
    scale = linear.new_tensor(stats["targets"]["scale"])[LINEAR]
    delta = linear.new_tensor(stats["delta"]["scale"])[LINEAR]
    truth = torch.where(keep, encoded[..., :7], 0.)
    errors = ((linear-truth)*(scale/delta)).square()
    per_field = (errors*keep).reshape(-1,7).sum(0) / keep.reshape(-1,7).sum(0)
    angle = .5*(direction[angular]-encoded[...,7:][angular]).square().sum(-1).mean()
    offset = linear.new_tensor(stats["targets"]["offset"])[4:6]
    negative = torch.relu(-linear[...,4:6]-offset/scale[4:6])
    physics = negative[keep[...,4:6]].square().mean()
    return (per_field.sum()+angle)/8 + .05*physics


def physical(linear, pair, last_angle, stats):
    check(linear.shape == (*last_angle.shape,7) and pair.shape == (*last_angle.shape,2),
          "Unexpected forecast shape")
    check(np.isfinite(pair).all() and np.isfinite(linear).all(), "Nonfinite prediction")
    result = np.empty((*last_angle.shape,8), dtype=float)
    scale, offset = (np.asarray(stats["targets"][k])[LINEAR] for k in ("scale","offset"))
    result[...,LINEAR] = linear*scale + offset
    angle = np.degrees(np.arctan2(pair[...,0],pair[...,1])) % 360
    result[...,6] = np.where(np.linalg.norm(pair,axis=-1)<1e-6,last_angle,angle) % 360
    return result


def errors(pred, truth, valid):
    check(pred.shape == truth.shape == valid.shape and pred.shape[-1] == 8, "Target shape")
    check(np.isfinite(pred[valid]).all() and np.isfinite(truth[valid]).all(), "Invalid score")
    check(valid.any(0).all(), "No valid labels")
    diff = np.where(valid,pred.astype(float)-truth,0)
    diff[:,6] = (diff[:,6]+180)%360-180
    return np.abs(diff).sum(0)/valid.sum(0), (diff**2).sum(0)/valid.sum(0)

"""Effective-batch regression checks. No ocean model training."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.models.phase5_accumulation import (contribution, groups, read_table, recover,
                                             save_boundary, setup)
from src.models.phase5_metrics import balanced_loss


class AccumulationTests(unittest.TestCase):
    def test_masked_gradients_and_short_groups(self):
        stats = dict(targets=dict(scale=[2.]*8,offset=[.2]*8),delta=dict(scale=[.7]*8))
        rng = torch.Generator().manual_seed(42)
        for n in (4,3,2,1):
            a = torch.randn(n,5,7,generator=rng,requires_grad=True)
            b = torch.randn(n,5,2,generator=rng,requires_grad=True)
            y = torch.randn(n,5,9,generator=rng)
            mask = torch.rand(n,5,8,generator=rng)>.35
            mask[-1,0,:] = True
            if n>2:
                mask[:2,:,6] = False
                mask[:2,:,4:6] = False
                y[:2,:,7:] = float("nan")
                y[:2,:,4:6] = float("nan")
            ref = balanced_loss(a,b,y,mask,stats)
            expected = torch.autograd.grad(ref,(a,b))
            for size in (1,2):
                loss = sum(contribution(a[i:i+size],b[i:i+size],y[i:i+size],mask[i:i+size],
                                        mask.sum((0,1)),stats) for i in range(0,n,size))
                torch.testing.assert_close(loss,ref)
                for g,h in zip(torch.autograd.grad(loss,(a,b)),expected):
                    torch.testing.assert_close(g,h)

    def test_groups_preserve_tail(self):
        for n in (1,2,3,4,8,369,490,613):
            parts = list(groups(list(range(n))))
            self.assertEqual(sum(parts,[]),list(range(n)))
            self.assertEqual(len(parts),(n+3)//4)
            self.assertEqual(len(parts[-1]),(n-1)%4+1)

    def test_scheduler_and_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"boundary.pt"
            state = setup("cpu")
            model,opt,scheduler = state
            self.assertFalse(any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm)
                                 for m in model.modules()))
            self.assertTrue(any(isinstance(m,torch.nn.Dropout) and m.p==.1 for m in model.modules()))
            self.assertEqual(opt.param_groups[0]["weight_decay"],.0001)
            for _ in range(4):
                scheduler.step(1.)
            self.assertAlmostEqual(opt.param_groups[0]["lr"],.00075)
            save_boundary(path,"test",state,4)
            draw = torch.rand(8)
            restored,k = recover(path,"test","cpu")
            self.assertEqual(k,4)
            self.assertTrue(torch.equal(draw,torch.rand(8)))
            self.assertEqual(restored[2].state_dict(),scheduler.state_dict())
            self.assertAlmostEqual(restored[1].param_groups[0]["lr"],.00075)
            with self.assertRaises(ValueError):
                recover(path,"wrong","cpu")

    def test_diagnostics(self):
        rows = read_table("gradient_accumulation_benchmark")
        self.assertEqual([int(r["updates"]) for r in rows],[2,4,6,8,10,12])
        for r in rows:
            self.assertEqual(int(r["microbatch"])*int(r["steps"]),4)
            self.assertLess(float(r["gradient_relative_l2"]),1e-5)
            self.assertLess(float(r["update_relative_l2"]),1e-4)
            self.assertLessEqual(int(r["peak_reserved_bytes"]),int(r["initial_free_bytes"]))
            self.assertLess(float(r["benchmark_seconds"]),300)
            self.assertEqual(r["finite"],"True")
        self.assertEqual(rows[-1]["recovery_exact"],"True")

    def test_projection(self):
        rows = read_table("final_compute_budget")
        self.assertEqual(len({(r["model"],r["fold"]) for r in rows}),18)
        for r in rows:
            if r["model"]=="pigt_v3":
                self.assertEqual(int(r["microbatch"])*int(r["accumulation_steps"]),4)
                self.assertAlmostEqual(float(r["cap_s"]),30*(float(r["train_pass_s"])+
                                                           float(r["inner_pass_s"])))
            else:
                self.assertEqual(float(r["cap_s"]),float(r["previous_cap_s"]))

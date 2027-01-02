"""Run with python scripts_nonlinear/test_cil_controls.py."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_cil_controls import run_pair
from run_e2e_sweep import Net
from run_e2e_multitask_proj import Projector
from src.selection import class_control_subsets, select_random
from plot_cil_controls import first_crossing, paired_interactions


class ClassControlTests(unittest.TestCase):
    def test_paired_subsets(self):
        labels = torch.arange(5).repeat(500)
        # Interleaved classes, with class 0 entirely absent from the global top 70%.
        scores = torch.arange(len(labels)).float() + (labels > 0) * len(labels)
        subsets = class_control_subsets(scores, labels, 0.7, seed=7)
        repeat = class_control_subsets(scores, labels, 0.7, seed=7)
        for name, idx in subsets.items():
            with self.subTest(name=name):
                self.assertEqual(idx.dtype, torch.long)
                self.assertEqual(len(idx), 1750)
                self.assertEqual(len(idx.unique()), len(idx))
                self.assertTrue(((idx >= 0) & (idx < len(labels))).all())
                self.assertTrue(torch.equal(idx, repeat[name]))

        self.assertTrue(torch.equal(subsets["random"], select_random(2500, 1750, 7)))
        self.assertTrue(torch.equal(subsets["novelty"], scores.topk(1750).indices))
        self.assertTrue(torch.equal(labels[subsets["novelty"]], labels[subsets["random_matched"]]))
        self.assertFalse(torch.equal(subsets["novelty"].sort().values,
                                     subsets["random_matched"].sort().values))
        for name in ("random_bal", "novelty_bal"):
            self.assertEqual(labels[subsets[name]].bincount().tolist(), [350] * 5)

    def test_invalid_controls(self):
        with self.assertRaisesRegex(ValueError, "equal input class sizes"):
            class_control_subsets(torch.arange(3), torch.tensor([0, 1, 1]), 1, 0)
        with self.assertRaisesRegex(ValueError, "budget"):
            class_control_subsets(torch.arange(6), torch.tensor([0, 1] * 3), 0.5, 0)

    def test_projection_resets_each_epoch(self):
        weight = torch.nn.Parameter(torch.zeros(1, 2))
        hook = Projector()
        hook.add(weight, torch.tensor([[1.], [0.]]))
        for grad, expected in [([3., 4.], 16 / 25), ([1., 0.], 0.)]:
            weight.grad = torch.tensor([grad])
            hook(None)
            self.assertAlmostEqual(hook.pop_kept_fraction(), expected)
        # Whole-stage pooled fraction must remain intact after per-epoch pops: (16 + 0) / (25 + 1).
        self.assertAlmostEqual(hook.total_kept_fraction(), 16 / 26)
        self.assertTrue(pd.isna(hook.kept_fraction()))

    def test_class_epoch_eval_includes_test_mse(self):
        from run_e2e_multitask import class_epoch_eval
        torch.manual_seed(0)
        net = Net(None, 8, 25)
        labels = torch.arange(5).repeat(4)
        test_sets = [(torch.randn(20, 8), labels) for _ in range(2)]
        snap = class_epoch_eval(test_sets, stage=2, C=5)(net)
        self.assertIn("mse_task1", snap)
        self.assertIn("mse_current", snap)
        self.assertGreater(snap["mse_task1"], 0.0)
        self.assertGreater(snap["mse_current"], 0.0)

    def test_parse_chain_balanced_gpm(self):
        from run_e2e_multitask_proj import parse_chain
        c1 = parse_chain("gpm_0.95")
        self.assertEqual((c1.select, c1.balanced, c1.eps), ("random", False, 0.95))
        c2 = parse_chain("novelty_gpm_0.95")
        self.assertEqual((c2.select, c2.balanced, c2.eps), ("novelty", False, 0.95))
        c3 = parse_chain("random_bal_gpm_0.95")
        self.assertEqual((c3.select, c3.balanced, c3.eps), ("random", True, 0.95))
        c4 = parse_chain("novelty_bal_gpm_0.95")
        self.assertEqual((c4.select, c4.balanced, c4.eps), ("novelty", True, 0.95))
        c5 = parse_chain("residual_bal_gpm_0.90")
        self.assertEqual((c5.select, c5.balanced, c5.eps), ("residual", True, 0.90))
        with self.assertRaises(SystemExit):
            parse_chain("bogus_bal_gpm_0.95")

    def test_paired_training_without_downloads(self):
        torch.manual_seed(0)
        net = Net(None, 8, 25)
        args = SimpleNamespace(seed=0, lr=.001, head_lr=.01, batch_size=20, momentum=.9,
                               epochs_task1=1, epochs_later=2, pca_rank=3, budget=.5,
                               gpm_images=20, gpm_max_vectors=100, gpm_eps=.7)
        labels = torch.arange(5).repeat(4)
        train = [(torch.randn(20, 8), labels, None) for _ in range(2)]
        test = [(torch.randn(20, 8), labels) for _ in range(2)]
        df = pd.DataFrame(run_pair(net, train, test, args))
        self.assertEqual(len(df), 30)
        self.assertEqual(df[df.epoch == 0].mse_current.nunique(), 1)
        self.assertTrue(df.groupby("selection").class_counts.nunique().eq(1).all())
        active = (df.epoch > 0) & (df.projection == "gpm")
        self.assertTrue(df[active].grad_kept.between(0, 1).all())
        self.assertTrue(df[~active].grad_kept.isna().all())

    def test_matching(self):
        curve = pd.DataFrame({"mse_current": [4., 2., 3., 1.], "mse_task1": [0., 2., 4., 6.]})
        self.assertEqual(first_crossing(curve, 3.), 1.)
        self.assertEqual(first_crossing(curve, 2.), 2.)
        self.assertIsNone(first_crossing(curve, 0.))
        self.assertIsNone(first_crossing(curve, 5.))
        gains = pd.DataFrame(dict(seq_name=["a", "a", "b"], projection=["off", "gpm", "gpm"],
                                  control="random", method="novelty", mse_current=.01,
                                  gain=[.04, .01, .02]))
        pairs = paired_interactions(gains)
        self.assertEqual(pairs.seq_name.tolist(), ["a"])
        self.assertAlmostEqual(pairs.interaction.iloc[0], -.03)


if __name__ == "__main__":
    unittest.main()

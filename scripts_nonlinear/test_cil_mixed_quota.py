"""CPU unit tests for Step 4 mixed high/low-novelty quota selection and analysis.

Run with: python scripts_nonlinear/test_cil_mixed_quota.py
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze_cil_mixed_quota as acmq
import run_cil_logit_analysis as rla
from run_e2e_sweep import Net
from src.selection import select_mixed_novelty_per_class, select_topk_per_class


class MixedQuotaTests(unittest.TestCase):
    def test_mixed_quota_pools_counts_disjointness_and_determinism(self):
        torch.manual_seed(123)
        n_classes = 5
        n_per_class = 500
        budget = 0.7
        k_c = int(budget * n_per_class)  # 350; low_pool = 150
        labels = torch.arange(n_classes).repeat_interleave(n_per_class)
        # Strictly unique continuous scores to make pool membership unambiguous.
        scores = torch.randn(n_classes * n_per_class)

        # Reference high_pool and low_pool per class
        high_sets, low_sets = {}, {}
        for c in range(n_classes):
            members = torch.nonzero(labels == c).flatten()
            ordered = members[torch.argsort(scores[members], descending=True, stable=True)]
            high_sets[c] = set(ordered[:k_c].tolist())
            low_sets[c] = set(ordered[k_c:].tolist())
            self.assertEqual(len(high_sets[c] & low_sets[c]), 0)

        # high_frac = 1.0 matches select_topk_per_class exactly (set & counts)
        idx_100 = select_mixed_novelty_per_class(scores, labels, budget, high_frac=1.0, seed=0)
        idx_topk = select_topk_per_class(scores, labels, budget)
        self.assertEqual(set(idx_100.tolist()), set(idx_topk.tolist()))
        self.assertTrue(torch.equal(labels[idx_100], labels[idx_topk]))

        # Check 90/10, 80/20, 70/30 quotas
        for high_frac, exp_high, exp_low in [(0.9, 315, 35), (0.8, 280, 70), (0.7, 245, 105)]:
            idx_a = select_mixed_novelty_per_class(scores, labels, budget, high_frac=high_frac, seed=7)
            idx_b = select_mixed_novelty_per_class(scores, labels, budget, high_frac=high_frac, seed=7)
            self.assertTrue(torch.equal(idx_a, idx_b), "Selection must be deterministic for fixed seed")
            self.assertEqual(len(idx_a), n_classes * k_c)
            self.assertEqual(len(set(idx_a.tolist())), n_classes * k_c, "Must sample without replacement")
            # Identical class label at every position as novelty_bal -> identical minibatch class counts
            self.assertTrue(torch.equal(labels[idx_a], labels[idx_topk]))

            for c in range(n_classes):
                c_idx = set(idx_a[labels[idx_a] == c].tolist())
                self.assertEqual(len(c_idx), k_c)
                self.assertEqual(len(c_idx & high_sets[c]), exp_high)
                self.assertEqual(len(c_idx & low_sets[c]), exp_low)

        # Infeasible quota: budget=0.7 has low_pool=150 < k_low=175 at high_frac=0.5
        with self.assertRaises(ValueError):
            select_mixed_novelty_per_class(scores, labels, budget=0.7, high_frac=0.5, seed=0)

        # Invalid high_frac outside [0, 1]
        with self.assertRaises(ValueError):
            select_mixed_novelty_per_class(scores, labels, budget=0.7, high_frac=1.1, seed=0)

        # Unequal class sizes rejected
        bad_labels = labels.clone()
        bad_labels[-1] = 0
        with self.assertRaises(ValueError):
            select_mixed_novelty_per_class(scores, bad_labels, budget=0.7, high_frac=0.8, seed=0)

    def test_runner_mixed_quotas_projections_and_resume(self):
        torch.manual_seed(0)
        net0 = Net(None, 8, 25)
        init_state = {k: v.clone() for k, v in net0.state_dict().items()}
        # N_c = 10 per class, budget = 0.7 -> k_c = 7, low_pool = 3:
        # 90/10 -> k_high=6, k_low=1; 80/20 -> k_high=6, k_low=1; 70/30 -> k_high=5, k_low=2 (all feasible!)
        labels = torch.arange(5).repeat_interleave(10)
        train_sets = [(torch.randn(50, 8), labels, None) for _ in range(2)]
        test_sets = [(torch.randn(40, 8), torch.arange(5).repeat_interleave(8)) for _ in range(2)]

        args_base = SimpleNamespace(
            seed=0, lr=0.001, head_lr=0.01, batch_size=25, momentum=0.9,
            epochs_task1=1, epochs_later=2, pca_rank=3, budget=0.7,
            gpm_images=20, gpm_max_vectors=100, gpm_eps=0.7,
            selections=["random_bal", "novelty_bal"],
            projections=["off", "gpm"], logit_dtype="float32",
        )
        net1 = Net(None, 8, 25)
        net1.load_state_dict(init_state)
        ep_base, pr_base, pl_base = rla.run_pair(net1, train_sets, test_sets, args_base)

        args_mix = SimpleNamespace(**vars(args_base))
        args_mix.selections = ["mix_90_10", "mix_80_20", "mix_70_30"]
        net2 = Net(None, 8, 25)
        net2.load_state_dict(init_state)
        ep_mix, pr_mix, pl_mix = rla.run_pair(net2, train_sets, test_sets, args_mix)

        # GPM-only run works without running 'off'
        args_gpm = SimpleNamespace(**vars(args_base))
        args_gpm.selections = ["mix_100_0", "mix_80_20"]
        args_gpm.projections = ["gpm"]
        net3 = Net(None, 8, 25)
        net3.load_state_dict(init_state)
        ep_gpm, pr_gpm, pl_gpm = rla.run_pair(net3, train_sets, test_sets, args_gpm)
        self.assertEqual(set(pl_gpm["logits"].keys()), {"mix_100_0__gpm", "mix_80_20__gpm"})

        # mix_100_0 under gpm must reproduce novelty_bal under gpm identically!
        df_base_nb = pd.DataFrame(ep_base)
        df_base_nb = df_base_nb[(df_base_nb["selection"] == "novelty_bal") & (df_base_nb["projection"] == "gpm")]
        df_gpm_100 = pd.DataFrame(ep_gpm)
        df_gpm_100 = df_gpm_100[(df_gpm_100["selection"] == "mix_100_0") & (df_gpm_100["projection"] == "gpm")]
        np.testing.assert_allclose(
            df_base_nb["test_cil_current"].to_numpy(),
            df_gpm_100["test_cil_current"].to_numpy(),
            atol=1e-7,
        )

        # Test filter_complete_sequences with custom projections=["gpm"]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ep_gpm_df = pd.DataFrame(ep_gpm).assign(seq_name="randseq_s0")
            pr_gpm_df = pd.DataFrame(pr_gpm).assign(seq_name="randseq_s0")
            torch.save(pl_gpm, td_p / "randseq_s0.pt")
            _, _, valid_gpm = rla.filter_complete_sequences(
                ep_gpm_df, pr_gpm_df, td_p,
                expected_selections=["mix_100_0", "mix_80_20"],
                epochs_later=2,
                expected_projections=["gpm"],
            )
            self.assertEqual(valid_gpm, {"randseq_s0"})
            # Asking for both off & gpm should reject it
            _, _, valid_both = rla.filter_complete_sequences(
                ep_gpm_df, pr_gpm_df, td_p,
                expected_selections=["mix_100_0", "mix_80_20"],
                epochs_later=2,
                expected_projections=["off", "gpm"],
            )
            self.assertEqual(valid_both, set())

        # Test merged two-input analysis end-to-end (base + mix sharing exact task-1 checkpoint)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            base_csv = td_p / "base_epochs.csv"
            mix_csv = td_p / "mix_epochs.csv"
            for csv_p, ep_r, pr_r, pl in [
                (base_csv, ep_base, pr_base, pl_base),
                (mix_csv, ep_mix, pr_mix, pl_mix),
            ]:
                pr_csv, ldir = rla.sidecar_paths(csv_p)
                ldir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(ep_r).assign(seq_name="randseq_s0").to_csv(csv_p, index=False)
                pd.DataFrame(pr_r).assign(seq_name="randseq_s0").to_csv(pr_csv, index=False)
                torch.save(pl, ldir / "randseq_s0.pt")

            outdir = td_p / "analysis"
            df_out = acmq.analyze_mixed_quota([base_csv, mix_csv], outdir, epoch=2)
            # 5 strategies x 2 projections = 10 rows
            self.assertEqual(len(df_out), 10)
            self.assertEqual(
                set(df_out["selection"]),
                {"random_bal", "novelty_bal", "mix_90_10", "mix_80_20", "mix_70_30"},
            )
            for fname in ("quota_metrics.csv", "quota_summary.md", "cil_mixed_quota.png"):
                self.assertTrue((outdir / fname).exists(), f"Missing {fname}")
            # Check finite key metrics
            for col in ("cil1", "cil2", "q1_cil2", "q1_cil2_fpr2", "q1_auroc",
                        "oracle_best_b_closest_zero", "actual_fpr1_fpr2"):
                self.assertTrue(np.isfinite(df_out[col]).all(), f"Non-finite values in {col}")


if __name__ == "__main__":
    unittest.main()

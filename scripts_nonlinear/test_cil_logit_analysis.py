"""Run with python scripts_nonlinear/test_cil_logit_analysis.py."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_cil_controls
import run_cil_logit_analysis as rla
from analyze_cil_logits import analyze, bias_sweep_curve, optimal_bias_metrics
from run_e2e_sweep import Net


class CilLogitAnalysisTests(unittest.TestCase):
    def test_margin_and_bias_sweep_match_bruteforce_argmax(self):
        torch.manual_seed(42)
        n1, n2, c = 60, 60, 5
        l1 = torch.randn(n1, 25)
        l2 = torch.randn(n2, 25)
        # Force an exact tie at b = 0 on sample 0 to verify tie-breaking parity.
        l1[0, :c] = torch.tensor([1.0, 0.2, 0.1, 0.0, -0.5])
        l1[0, c:2 * c] = torch.tensor([1.0, 0.3, -0.1, 0.0, -0.2])
        y1 = torch.randint(0, c, (n1,))
        y1[0] = 0
        y2 = torch.randint(0, c, (n2,))

        b_grid = np.array([-5.0, -1.0, 0.0, 0.5, 2.0, 5.0])
        c1_fast, c2_fast = bias_sweep_curve(l1, y1, l2, y2, b_grid, c=c)

        for idx, b in enumerate(b_grid):
            shift = torch.zeros(25)
            shift[c:2 * c] = float(b)
            p1 = (l1 + shift)[:, :2 * c].argmax(dim=1)
            p2 = (l2 + shift)[:, :2 * c].argmax(dim=1)
            self.assertAlmostEqual(c1_fast[idx], float((p1 == y1).double().mean()), places=12)
            self.assertAlmostEqual(c2_fast[idx], float((p2 == y2 + c).double().mean()), places=12)

        opt = optimal_bias_metrics(l1, y1, l2, y2, c=c)
        # Exact optimum must be >= every point on any grid.
        self.assertGreaterEqual(opt["avg_cil_best"] + 1e-12, float(np.max(0.5 * (c1_fast + c2_fast))))
        self.assertAlmostEqual(opt["cil1_b0"], c1_fast[2], places=12)
        self.assertAlmostEqual(opt["cil2_b0"], c2_fast[2], places=12)
        self.assertTrue(0.0 <= opt["pareto_auc"] <= 1.0)
        self.assertTrue(0.0 <= opt["margin_auroc"] <= 1.0)

    def test_margin_auroc_perfect_and_inverted(self):
        m1 = torch.tensor([-3.0, -2.0, -1.0])
        m2 = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(rla.margin_auroc(m1, m2), 1.0)
        self.assertAlmostEqual(rla.margin_auroc(m2, m1), 0.0)
        self.assertAlmostEqual(rla.margin_auroc(m1, m1), 0.5)

    def test_readout_subspace_energy(self):
        # Orthonormal V1 = first 3 standard basis vectors in R^8.
        v1 = torch.eye(8)[:, :3]
        w = torch.zeros(25, 8)
        w[:5, 0] = 2.0
        w1_init = w[:5].clone()

        # W2 purely inside V1 -> w2_v1_energy == 1.0
        w[5:10, :3] = 1.0
        rm_in = rla.readout_metrics(w, w1_init, v1, c=5)
        self.assertAlmostEqual(rm_in["w2_v1_energy"], 1.0, places=6)
        self.assertAlmostEqual(rm_in["w1_drift"], 0.0, places=6)

        # W2 purely orthogonal to V1 -> w2_v1_energy == 0.0
        w[5:10, :] = 0.0
        w[5:10, 3:] = 1.0
        rm_perp = rla.readout_metrics(w, w1_init, v1, c=5)
        self.assertAlmostEqual(rm_perp["w2_v1_energy"], 0.0, places=6)

    def test_matches_run_cil_controls_and_analyzes_end_to_end(self):
        torch.manual_seed(0)
        net0 = Net(None, 8, 25)
        init_state = {k: v.clone() for k, v in net0.state_dict().items()}
        args = SimpleNamespace(
            seed=0, lr=0.001, head_lr=0.01, batch_size=20, momentum=0.9,
            epochs_task1=1, epochs_later=3, pca_rank=3, budget=0.5,
            gpm_images=20, gpm_max_vectors=100, gpm_eps=0.7,
            selections=["random_bal", "novelty_bal"], logit_dtype="float32",
        )
        labels = torch.arange(5).repeat(4)
        train_sets = [(torch.randn(20, 8), labels, None) for _ in range(2)]
        test_sets = [(torch.randn(20, 8), labels) for _ in range(2)]

        # Run baseline run_cil_controls.run_pair and new run_cil_logit_analysis.run_pair.
        net_ref = Net(None, 8, 25)
        net_ref.load_state_dict(init_state)
        ref_rows = pd.DataFrame(run_cil_controls.run_pair(net_ref, train_sets, test_sets, args))
        ref_sub = ref_rows[ref_rows["selection"].isin(args.selections)].sort_values(
            ["selection", "projection", "epoch"]
        ).reset_index(drop=True)

        net_new = Net(None, 8, 25)
        net_new.load_state_dict(init_state)
        ep_rows, pr_rows, payload = rla.run_pair(net_new, train_sets, test_sets, args)
        new_df = pd.DataFrame(ep_rows).sort_values(
            ["selection", "projection", "epoch"]
        ).reset_index(drop=True)

        # Exact trajectory parity with run_cil_controls.py!
        for col in ("test_cil_task1", "test_cil_current", "test_til_task1", "test_til_current",
                    "mse_task1", "mse_current", "frac_newest_task1", "grad_kept"):
            np.testing.assert_allclose(new_df[col].to_numpy(), ref_sub[col].to_numpy(),
                                       rtol=1e-6, atol=1e-7, equal_nan=True)

        # Verify saved logits and sidecar analysis end-to-end.
        self.assertEqual(set(payload["logits"].keys()),
                         {"random_bal__off", "random_bal__gpm", "novelty_bal__off", "novelty_bal__gpm"})
        for pair_dict in payload["logits"].values():
            self.assertEqual(tuple(pair_dict["task1"].shape), (4, 20, 25))
            self.assertEqual(tuple(pair_dict["task2"].shape), (4, 20, 25))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ep_csv = td_path / "epochs.csv"
            pr_csv, logits_dir = rla.sidecar_paths(ep_csv)
            logits_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(ep_rows).assign(seq_name="randseq_s0").to_csv(ep_csv, index=False)
            pd.DataFrame(pr_rows).assign(seq_name="randseq_s0").to_csv(pr_csv, index=False)
            torch.save(payload, logits_dir / "randseq_s0.pt")

            outdir = td_path / "out"
            margin_df, quart_df, bias_sum_df, curves_df = analyze(
                ep_csv, outdir, epoch=3, b_min=-4.0, b_max=4.0, n_grid=17
            )
            self.assertEqual(len(margin_df), 4)
            self.assertEqual(len(quart_df), 16)   # 4 conditions x 4 quartiles
            self.assertEqual(len(bias_sum_df), 4)
            self.assertEqual(len(curves_df), 4 * 17)
            for fname in ("margin_summary.csv", "novelty_quartiles.csv",
                          "bias_sweep_summary.csv", "bias_sweep_curves.csv",
                          "cil_logit_analysis.png"):
                self.assertTrue((outdir / fname).exists(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()

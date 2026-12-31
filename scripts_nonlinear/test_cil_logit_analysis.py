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
from analyze_cil_logits import (
    _exact_bias_intervals,
    analyze,
    bias_sweep_curve,
    matched_cil_envelope,
    optimal_bias_metrics,
    paired_matched_cil_summary,
)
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
        self.assertGreaterEqual(opt["oracle_avg_cil_best"] + 1e-12,
                                float(np.max(0.5 * (c1_fast + c2_fast))))
        self.assertAlmostEqual(opt["cil1_b0"], c1_fast[2], places=12)
        self.assertAlmostEqual(opt["cil2_b0"], c2_fast[2], places=12)
        self.assertTrue(0.0 <= opt["oracle_pareto_auc"] <= 1.0)
        self.assertTrue(0.0 <= opt["margin_auroc"] <= 1.0)

    def test_optimal_bias_interval_and_zero_already_optimal(self):
        # Construct m1 = -4, m2 = 2 -> optimal interval is (-2, 4], which contains 0.
        l1 = torch.full((1, 25), -10.0)
        l1[0, 0] = 4.0
        l1[0, 5] = 0.0
        l2 = torch.full((1, 25), -10.0)
        l2[0, 0] = 0.0
        l2[0, 5] = 2.0
        y1 = torch.tensor([0])
        y2 = torch.tensor([0])

        opt = optimal_bias_metrics(l1, y1, l2, y2, c=5)
        self.assertTrue(opt["b0_is_optimal"])
        self.assertAlmostEqual(opt["avg_cil_b0"], 1.0)
        self.assertAlmostEqual(opt["oracle_avg_cil_best"], 1.0)
        self.assertAlmostEqual(opt["oracle_best_b_lo"], -2.0)
        self.assertAlmostEqual(opt["oracle_best_b_hi"], 4.0)
        self.assertAlmostEqual(opt["oracle_best_b_mid"], 1.0)
        self.assertAlmostEqual(opt["oracle_best_b_closest_zero"], 0.0)

        # Shifted case: m1 = 1, m2 = 5 -> optimal interval is (-5, -1], closest point to 0 is -1.
        l1_s = l1.clone()
        l1_s[0, 0], l1_s[0, 5] = 0.0, 1.0
        l2_s = l2.clone()
        l2_s[0, 0], l2_s[0, 5] = 0.0, 5.0
        opt_s = optimal_bias_metrics(l1_s, y1, l2_s, y2, c=5)
        self.assertFalse(opt_s["b0_is_optimal"])
        self.assertAlmostEqual(opt_s["oracle_best_b_lo"], -5.0)
        self.assertAlmostEqual(opt_s["oracle_best_b_hi"], -1.0)
        self.assertAlmostEqual(opt_s["oracle_best_b_closest_zero"], -1.0)

    def test_matched_cil_envelope_invariant_to_per_sequence_shifts(self):
        # Two sequences with perfect separation shifted by opposite offsets (+5 and -5):
        # shared-b averaging degrades to 0.75, while per-sequence matched-CIL_2 stays 1.0.
        c2_grid = np.array([0.0, 0.5, 0.8, 1.0])
        envelopes = []
        for shift in (-5.0, 5.0):
            l1 = torch.full((4, 25), -20.0)
            l2 = torch.full((4, 25), -20.0)
            l1[:, 0] = 0.0
            l1[:, 5] = -2.0 + shift   # m1 = -2 + shift
            l2[:, 0] = 0.0
            l2[:, 5] = 2.0 + shift    # m2 = +2 + shift
            y = torch.zeros(4, dtype=torch.long)
            _, _, _, _, _, _, c1_all, c2_all = _exact_bias_intervals(l1, y, l2, y, c=5)
            envelopes.append(matched_cil_envelope(c2_all, c1_all, c2_grid))

        mean_env = np.mean(envelopes, axis=0)
        np.testing.assert_allclose(mean_env, np.ones_like(c2_grid), atol=1e-12)

        # Also test paired_matched_cil_summary when both methods have identical envelopes.
        rows = []
        for seq_i, env in enumerate(envelopes):
            for sel in ("random_bal", "novelty_bal"):
                for t, c1 in zip(c2_grid, env):
                    rows.append(dict(seq_name=f"randseq_s{seq_i}", selection=sel,
                                     projection="gpm", cil2_target=float(t), oracle_cil1=float(c1)))
        summary = paired_matched_cil_summary(pd.DataFrame(rows), targets=(0.5, 0.8))
        self.assertEqual(len(summary), 2)
        np.testing.assert_allclose(summary["gain_mean"].to_numpy(), [0.0, 0.0], atol=1e-12)
        self.assertTrue((summary["n_paired"] == 2).all())

    def test_resume_preserves_sequences_beyond_n_seqs(self):
        with tempfile.TemporaryDirectory() as td:
            logits_dir = Path(td)
            all_names = [f"randseq_s{i}" for i in range(30)]
            results = pd.DataFrame({"seq_name": all_names, "val": range(30)})
            probes = pd.DataFrame({"seq_name": all_names, "val": range(30)})
            # Create .pt files for all 30 EXCEPT randseq_s2.
            for name in all_names:
                if name != "randseq_s2":
                    (logits_dir / f"{name}.pt").write_bytes(b"ok")

            res_f, pr_f, valid = rla.filter_complete_sequences(results, probes, logits_dir)
            # All 20 sequences beyond --n-seqs 10 must be preserved; only randseq_s2 dropped.
            self.assertEqual(len(valid), 29)
            self.assertNotIn("randseq_s2", valid)
            for i in range(10, 30):
                self.assertIn(f"randseq_s{i}", valid)
            self.assertEqual(set(res_f["seq_name"]), valid)
            self.assertEqual(set(pr_f["seq_name"]), valid)

            seqs_10 = [{"name": f"randseq_s{i}"} for i in range(10)]
            todo = [s["name"] for s in seqs_10 if s["name"] not in valid]
            self.assertEqual(todo, ["randseq_s2"])

    def test_margin_auroc_perfect_and_inverted(self):
        m1 = torch.tensor([-3.0, -2.0, -1.0])
        m2 = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(rla.margin_auroc(m1, m2), 1.0)
        self.assertAlmostEqual(rla.margin_auroc(m2, m1), 0.0)
        self.assertAlmostEqual(rla.margin_auroc(m1, m1), 0.5)

    def test_readout_subspace_energy(self):
        v1 = torch.eye(8)[:, :3]
        w = torch.zeros(25, 8)
        w[:5, 0] = 2.0
        w1_init = w[:5].clone()

        w[5:10, :3] = 1.0
        rm_in = rla.readout_metrics(w, w1_init, v1, c=5)
        self.assertAlmostEqual(rm_in["w2_v1_energy"], 1.0, places=6)
        self.assertAlmostEqual(rm_in["w1_drift"], 0.0, places=6)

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

        for col in ("test_cil_task1", "test_cil_current", "test_til_task1", "test_til_current",
                    "mse_task1", "mse_current", "frac_newest_task1", "grad_kept"):
            np.testing.assert_allclose(new_df[col].to_numpy(), ref_sub[col].to_numpy(),
                                       rtol=1e-6, atol=1e-7, equal_nan=True)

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
            margin_df, quart_df, bias_sum_df, matched_df, matched_sum_df, curves_df = analyze(
                ep_csv, outdir, epoch=3, b_min=-4.0, b_max=4.0, n_grid=17, n_cil2_grid=21
            )
            self.assertEqual(len(margin_df), 4)
            self.assertEqual(len(quart_df), 16)
            self.assertEqual(len(bias_sum_df), 4)
            self.assertEqual(len(curves_df), 4 * 17)
            self.assertGreater(len(matched_df), 0)
            for fname in ("margin_summary.csv", "novelty_quartiles.csv",
                          "bias_sweep_summary.csv", "matched_cil_curves.csv",
                          "matched_cil_summary.csv", "bias_sweep_curves.csv",
                          "cil_logit_analysis.png"):
                self.assertTrue((outdir / fname).exists(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()

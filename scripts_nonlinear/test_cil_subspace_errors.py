"""Run with python scripts_nonlinear/test_cil_subspace_errors.py."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_cil_logit_analysis as rla
from analyze_cil_subspace_errors import (
    analyze_subspace_errors,
    bias_for_target_fpr1,
    quartile_metrics_at_bias,
)
from run_cil_logit_analysis import compute_margin, margin_auroc


class SubspaceErrorTests(unittest.TestCase):
    def test_bias_for_target_fpr1_and_shift_invariance(self):
        rng = np.random.default_rng(7)
        m1 = rng.normal(-3.0, 1.5, size=200)
        m2_q = rng.normal(2.0, 1.5, size=50)
        til2_ok = rng.random(50) > 0.1

        for alpha in (0.0, 0.01, 0.05, 0.10):
            b_a, act_fpr = bias_for_target_fpr1(m1, alpha)
            self.assertLessEqual(act_fpr, alpha + 1e-12)
            # Exact invariance under arbitrary uniform scalar shift c added to ALL Task-2 logits!
            shift = -4.25
            b_s, act_fpr_s = bias_for_target_fpr1(m1 + shift, alpha)
            self.assertAlmostEqual(b_s, b_a - shift, places=12)
            self.assertAlmostEqual(act_fpr_s, act_fpr, places=12)
            qm_orig = quartile_metrics_at_bias(m2_q, til2_ok, b_a)
            qm_shift = quartile_metrics_at_bias(m2_q + shift, til2_ok, b_s)
            for k in ("cil2", "til2", "total_err", "within_err", "cross_err", "task_tpr"):
                self.assertAlmostEqual(qm_orig[k], qm_shift[k], places=12)
            # Exact error partition identity: total_err == within_err + cross_err, cross_err >= 0.
            self.assertAlmostEqual(qm_orig["total_err"],
                                   qm_orig["within_err"] + qm_orig["cross_err"], places=12)
            self.assertGreaterEqual(qm_orig["cross_err"], -1e-12)

        # AUROC_q invariance under scalar shift.
        auc_orig = margin_auroc(torch.from_numpy(m1), torch.from_numpy(m2_q))
        auc_shift = margin_auroc(torch.from_numpy(m1 - 7.3), torch.from_numpy(m2_q - 7.3))
        self.assertAlmostEqual(auc_orig, auc_shift, places=12)

    def test_end_to_end_synthetic_subspace_analysis(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ep_csv = td_path / "epochs.csv"
            _, logits_dir = rla.sidecar_paths(ep_csv)
            logits_dir.mkdir(parents=True, exist_ok=True)

            ep_rows = []
            for s in range(2):
                seq = f"randseq_s{s}"
                y1 = torch.arange(5).repeat(8)
                y2 = torch.arange(5).repeat(8)
                nov2 = torch.linspace(0.05, 0.95, 40)
                logits_map = {}
                for sel in ("random_bal", "novelty_bal"):
                    for proj in ("off", "gpm"):
                        l1 = torch.randn(2, 40, 25)
                        l2 = torch.randn(2, 40, 25)
                        # Make T1 favor C1 and T2 favor C2, with Q1 weakened under novelty_bal + gpm.
                        l1[:, torch.arange(40), y1] += 4.0
                        l2[:, torch.arange(40), y2 + 5] += 4.0
                        if sel == "novelty_bal" and proj == "gpm":
                            l2[:, :10, 5:10] -= 2.0
                        logits_map[f"{sel}__{proj}"] = {"task1": l1, "task2": l2}
                        for ep in (0, 1):
                            ep_rows.append({"seq_name": seq, "selection": sel,
                                            "projection": proj, "epoch": ep})
                torch.save({
                    "y_task1": y1, "y_task2": y2,
                    "novelty_task1": nov2, "novelty_task2": nov2,
                    "logits": logits_map,
                }, logits_dir / f"{seq}.pt")

            pd.DataFrame(ep_rows).to_csv(ep_csv, index=False)
            outdir = td_path / "out"
            decomp_df, fpr_df = analyze_subspace_errors(ep_csv, outdir, epoch=1)
            self.assertEqual(len(decomp_df), 2 * 4 * 4)   # 2 seqs x 4 conds x 4 quartiles
            self.assertGreater(len(fpr_df), 0)
            for fname in ("subspace_error_decomp.csv", "subspace_fpr_sweep.csv",
                          "subspace_summary.md", "cil_subspace_errors.png"):
                self.assertTrue((outdir / fname).exists(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
Five-task linear CIFAR-100: retention at matched current-task loss.

Empirical counterpart of the five-task Gaussian figure
(scripts_theory/run_5tasks.py + plot_5tasks_manuscript_lambda.py), built on the
two-task reweighting experiment (scripts_linear_cifar/run_reweight_sweep.py). All model,
loss, score and split conventions are inherited from that experiment; the
config file only records them (configs/five_task_cifar.json).

Sequences
---------
50 sequences of 5 tasks x 5 disjoint fine classes. Tasks 1-2 of sequence i are
exactly randpair_s{i} of the two-task experiment (generate_random_pairs, seed 0),
so stage 2 reproduces results/reweight/lambda_sweep.csv (checked). Tasks 3-5 are
15 further classes drawn from the remaining 90 with RandomState(1000 + i).
The class lists are stored in configs/five_task_cifar_sequences.json and READ
from there; the generator is kept (generate_sequences) and the file is checked
against it in validation.txt.
Single shared 5-neuron head: class k (sorted CIFAR index) of every task -> row k.

Learning (float64, CPU)
-----------------------
W1 = ridge fit on task 1 (1e-3 tr(X1^T X1)/D, float32 as in the two-task code).
For mu = 2..5, with ONE constant lambda = ratio * lambda_ref per trajectory:
    W_mu = argmin_W  sum_i w_i ||W x_i - y_i||^2 + lambda ||W - W_{mu-1}||_F^2
    (X^T diag(w) X + lambda I) V = X^T diag(w) Y + lambda V_{mu-1},   V = W^T
lambda_ref = 1e-2 tr(X2^T X2)/D (task-2 full train set, fixed schedule).
Weights: raw-score power, beta = 1 (src.reweight.raw_power_weights), uniform w = 1.
    residual  ||W_{mu-1} x - y||^2 / ||x||^2, W_{mu-1} = the method's own head
    novelty   ||P_perp x||^2 / ||x||^2, P_perp = complement of the span of the
              top-20 PCA directions of tasks 1..mu-1 (two-task estimator per task)

Matched comparison (post-processing, same as the Gaussian Fig. 8 protocol)
-----------------------------------------------------------------------
At stage mu and uniform reference ratio r: target = uniform's current-task test
loss L_mu(W_mu) at r. For each scored method, its candidate constant-lambda
trajectories are restricted to the monotone branch of L_mu(W_mu) (scan from
high lambda, keep running minima, as in src.reweight.monotone_branch); the two
branch nodes bracketing the target give ONE interpolation weight that is applied
to every loss term of that point. No extrapolation: a target outside the branch
range is recorded as unmatched and excluded. The interpolated lambda* (log-linear
with the same weight) is then re-run directly; |L_mu(lambda*) - target| is the
reported matching error, and the directly evaluated retention terms are saved
next to the interpolated ones.

Outputs (results/five_task_cifar/)
    losses.npz       L[seq, method, lam, after_task, eval_task] test MSE, acc, lams;
                     L_unif_ref[seq, ref, after, eval]: uniform at EXACTLY each reference
                     ratio (references off the candidate grid, e.g. 10^3.699, are run
                     directly; candidates for matching stay on the grid)
    matched.csv      one row per (seq, ref, method, stage): target, gaps, lambda*,
                     matching error, direct-check values, flags
    sequences.json   class lists per sequence and task
    meta.json        config, lambda_ref per sequence, runtime
    validation.txt   checks (stage-2 reproduction, normal equations, disjointness)

Usage (repo root):
    python scripts_linear_cifar/run_5task_cifar.py                 # 50 sequences, ~10 min CPU
    python scripts_linear_cifar/run_5task_cifar.py --limit 2 --out some_dir   # smoke
"""

import argparse
import csv
import json
import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)

import numpy as np
import torch

from src.data import (ALL_FINE_CLASSES, TaskSplit, generate_random_pairs,
                      get_full_head_targets)
from src.reweight import raw_power_weights
from src.subspace import compute_pca
from src.training import _adaptive_reg, train_from_zero
from src.utils import set_seed

torch.set_default_dtype(torch.float32)
CFG_PATH = os.path.join(_REPO, "configs", "five_task_cifar.json")
CFG = json.load(open(CFG_PATH))
SEQ_PATH = os.path.join(_REPO, CFG["sequences_file"])
METHODS = ("unif", "nov", "res")
C = CFG["classes_per_task"]
T = CFG["n_tasks"]
F64 = torch.float64


def lam_ratios():
    lo, hi, per = CFG["lam_ratio_log10_grid"]
    k = np.arange(int(round(lo * per)), int(round(hi * per)) + 1)
    return 10.0 ** (k / per), k


# ---------------------------------------------------------------------
# sequences
# ---------------------------------------------------------------------
def build_sequences():
    """Class lists per sequence and task, read from the sequences file."""
    with open(SEQ_PATH) as fh:
        return json.load(fh)


def generate_sequences():
    """The generator that produced the sequences file (kept for provenance)."""
    pairs = generate_random_pairs(n_pairs=CFG["n_sequences"], classes_per_task=C,
                                  seed=CFG["pair_generator_seed"])
    seqs = []
    for i, p in enumerate(pairs):
        used = [str(c) for c in p.task1.fine_classes] + [str(c) for c in p.task2.fine_classes]
        rest = [c for c in ALL_FINE_CLASSES if c not in used]
        rng = np.random.RandomState(CFG["extra_class_seed_base"] + i)
        extra = [str(c) for c in rng.choice(rest, size=(T - 2) * C, replace=False)]
        tasks = [used[:C], used[C:]] + [extra[j * C:(j + 1) * C] for j in range(T - 2)]
        seqs.append(dict(name=p.name, tasks=tasks))
    return seqs


def task_data(seq, feats):
    out = []
    for j, cls in enumerate(seq["tasks"]):
        ts = TaskSplit(name=f"{seq['name']}_task{j + 1}", fine_classes=cls)
        Xtr, Ytr = get_full_head_targets(feats["train_features"], feats["train_labels"], ts, C)
        Xte, Yte = get_full_head_targets(feats["test_features"], feats["test_labels"], ts, C)
        out.append(dict(Xtr32=Xtr, Ytr32=Ytr, Xtr=Xtr.to(F64), Ytr=Ytr.to(F64),
                        Xte=Xte.to(F64), Yte=Yte.to(F64), yte=torch.argmax(Yte, 1)))
    return out


def prepare(seq, feats):
    """Everything independent of method and lambda."""
    td = task_data(seq, feats)
    W1 = train_from_zero(td[0]["Xtr32"], td[0]["Ytr32"],
                         ridge_lambda=_adaptive_reg(td[0]["Xtr32"], multiplier=CFG["w1_multiplier"]))
    lam_ref = _adaptive_reg(td[1]["Xtr32"], multiplier=CFG["lambda_ref_multiplier"])
    # novelty: per-task top-k PCA (same estimator and seeding as the two-task code:
    # set_seed(0) then PCA(X1), PCA(X2), ...), union orthonormalised.
    set_seed(CFG["pca_seed"])
    Vs = [torch.from_numpy(compute_pca(td[j]["Xtr32"], CFG["pca_rank"])[0]).to(F64)
          for j in range(T - 1)]
    nov, ranks = [None], [0]
    for mu in range(1, T):
        B = torch.cat(Vs[:mu], dim=1)
        U, s, _ = torch.linalg.svd(B, full_matrices=False)
        Q = U[:, s > s[0] * 1e-10]
        X = td[mu]["Xtr"]
        Xp = X - (X @ Q) @ Q.T
        nov.append(torch.sum(Xp ** 2, 1) / torch.sum(X ** 2, 1))
        ranks.append(int(Q.shape[1]))
    trD = [float(torch.sum(d["Xtr"] ** 2) / d["Xtr"].shape[1]) for d in td]
    return dict(td=td, W1=W1.to(F64), lam_ref=lam_ref, nov=nov, ranks=ranks, trD=trD)


# ---------------------------------------------------------------------
# trajectories
# ---------------------------------------------------------------------
def evaluate(td, W):
    """W (L, C, D) -> mse (L, T), acc (L, T) on every task's test set."""
    L = W.shape[0]
    m, a = np.zeros((L, T)), np.zeros((L, T))
    for j, d in enumerate(td):
        P = torch.einsum("nd,lcd->lnc", d["Xte"], W)
        m[:, j] = torch.mean((P - d["Yte"]) ** 2, dim=(1, 2)).numpy()
        a[:, j] = (torch.argmax(P, 2) == d["yte"]).to(F64).mean(1).numpy()
    return m, a


def trajectory(prep, method, lams, check=None):
    """Constant-lambda trajectories for one method. lams: (L,) ABSOLUTE lambdas.
    Returns mse, acc (L, T after, T eval)."""
    td, L = prep["td"], len(lams)
    D = td[0]["Xtr"].shape[1]
    I = torch.eye(D, dtype=F64)
    lam = torch.as_tensor(np.asarray(lams, float), dtype=F64)
    W = prep["W1"].unsqueeze(0).repeat(L, 1, 1)                     # (L, C, D)
    mse, acc = np.zeros((L, T, T)), np.zeros((L, T, T))
    mse[:, 0], acc[:, 0] = evaluate(td, W)
    for mu in range(1, T):
        X, Y = td[mu]["Xtr"], td[mu]["Ytr"]
        Vp = W.transpose(1, 2)                                      # (L, D, C)
        if method in ("unif", "nov"):
            w = (torch.ones(X.shape[0], dtype=F64) if method == "unif"
                 else raw_power_weights(prep["nov"][mu], CFG["beta"]))
            G = X.T @ (w[:, None] * X)
            H = X.T @ (w[:, None] * Y)
            s, U = torch.linalg.eigh(0.5 * (G + G.T))
            A = (U.T @ H)[None] + lam[:, None, None] * (U.T[None] @ Vp)
            V = U[None] @ (A / (s[None, :, None] + lam[:, None, None]))
            Wts = w[None].expand(L, -1)
        elif method == "res":
            R = torch.einsum("nd,lcd->lnc", X, W) - Y[None]
            sc = torch.sum(R ** 2, 2) / torch.sum(X ** 2, 1)[None]  # (L, N)
            Wts = torch.stack([raw_power_weights(sc[l], CFG["beta"]) for l in range(L)])
            G = torch.einsum("nd,ln,ne->lde", X, Wts, X)
            H = torch.einsum("nd,ln,nc->ldc", X, Wts, Y)
            V = torch.linalg.solve(G + lam[:, None, None] * I, H + lam[:, None, None] * Vp)
        else:
            raise ValueError(method)
        if check is not None:                                        # normal equations
            for l in (0, L // 2, L - 1):
                g = X.T @ (Wts[l][:, None] * (X @ V[l] - Y)) + lam[l] * (V[l] - Vp[l])
                ref = torch.linalg.norm(X.T @ (Wts[l][:, None] * Y)) + lam[l] * torch.linalg.norm(Vp[l])
                check.append(float(torch.linalg.norm(g) / ref))
        W = V.transpose(1, 2)
        mse[:, mu], acc[:, mu] = evaluate(td, W)
    return mse, acc


# ---------------------------------------------------------------------
# matched-loss post-processing
# ---------------------------------------------------------------------
def branch(x_desc):
    """indices (into a high->low lambda ordering) of running minima."""
    keep, best = [], np.inf
    for i, v in enumerate(x_desc):
        if v < best:
            keep.append(i)
            best = v
    return np.asarray(keep)


def match_point(lams, Lm, mu, target):
    """Bracket `target` on method's monotone branch of L_mu(W_mu) vs lambda.
    Lm: (L, T, T) for one method. Returns dict or reason string."""
    order = np.argsort(-lams)
    x = Lm[order, mu, mu]
    b = branch(x)
    xb = x[b]
    if not (xb[-1] <= target <= xb[0]):
        return "below_range" if target < xb[-1] else "above_range"
    k = int(np.searchsorted(-xb, -target, side="right")) - 1        # xb[k] >= target
    k = min(k, len(b) - 2)
    x0, x1 = xb[k], xb[k + 1]
    w = 0.0 if x0 == x1 else (x0 - target) / (x0 - x1)
    i0, i1 = order[b[k]], order[b[k + 1]]
    def terms(i):
        return dict(cur=Lm[i, mu, mu], task1=Lm[i, mu, 0], avgpast=np.mean(Lm[i, mu, :mu]))
    t0, t1 = terms(i0), terms(i1)
    interp = {key: (1 - w) * t0[key] + w * t1[key] for key in t0}
    lam_star = float(np.exp((1 - w) * np.log(lams[i0]) + w * np.log(lams[i1])))
    return dict(w=w, i0=int(i0), i1=int(i1), skipped=int(b[k + 1] - b[k] - 1),
                lam_star=lam_star, **{f"{k_}_interp": v for k_, v in interp.items()})


def on_branch(lams, Lu, mu, i_ref):
    order = np.argsort(-lams)
    pos = int(np.where(order == i_ref)[0][0])
    return pos in set(branch(Lu[order, mu, mu]).tolist())


MCOLS = ["seq", "seq_index", "ref_log10", "ref_ratio", "lam_ref", "method", "stage", "status",
         "target_cur", "unif_task1", "unif_avgpast", "unif_on_branch",
         "lam_star", "lam_star_ratio", "interp_w", "skipped_nodes",
         "cur_interp", "task1_interp", "avgpast_interp",
         "cur_direct", "task1_direct", "avgpast_direct", "match_rel_err",
         "gap_task1", "gap_avgpast", "gap_task1_direct", "gap_avgpast_direct",
         "gap_task1_rel", "gap_avgpast_rel"]


def ref_ratios():
    return 10.0 ** np.asarray(CFG["reference_ratios_log10"], float)


def match_sequence(si, seq, prep, ratios, Lall, Lref):
    """Lref: (n_ref, T, T) uniform trajectory run at EXACTLY each reference ratio
    (a reference need not lie on the candidate grid, e.g. 50 tr/D = 10^3.699 lambda_0).
    Candidates for novelty / residual are the grid trajectories only."""
    lams = ratios * prep["lam_ref"]
    rows, pending = [], []
    for k, rl in enumerate(CFG["reference_ratios_log10"]):
        rr = 10.0 ** rl
        on_grid = np.isclose(np.log10(ratios), rl, rtol=0, atol=1e-9)
        if on_grid.any():
            i_ref = int(np.where(on_grid)[0][0])
            assert np.allclose(Lref[k], Lall[0][i_ref], rtol=1e-10, atol=0), rl
            lam_aug, Lu_aug, i_aug = lams, Lall[0], i_ref
        else:                                     # insert the reference into uniform's grid
            lam_aug = np.append(lams, rr * prep["lam_ref"])
            Lu_aug = np.concatenate([Lall[0], Lref[k][None]], 0)
            i_aug = len(lams)
        Lu = Lref[k]
        for mi, meth in ((1, "nov"), (2, "res")):
            for mu in range(1, T):
                tgt = Lu[mu, mu]
                r = dict(seq=seq["name"], seq_index=si, ref_log10=rl, ref_ratio=rr,
                         lam_ref=prep["lam_ref"], method=meth, stage=mu + 1,
                         target_cur=tgt, unif_task1=Lu[mu, 0],
                         unif_avgpast=float(np.mean(Lu[mu, :mu])),
                         unif_on_branch=on_branch(lam_aug, Lu_aug, mu, i_aug))
                m = match_point(lams, Lall[mi], mu, tgt)
                if isinstance(m, str):
                    r["status"] = m
                else:
                    r.update(status="matched", lam_star=m["lam_star"],
                             lam_star_ratio=m["lam_star"] / prep["lam_ref"], interp_w=m["w"],
                             skipped_nodes=m["skipped"], cur_interp=m["cur_interp"],
                             task1_interp=m["task1_interp"], avgpast_interp=m["avgpast_interp"],
                             gap_task1=r["unif_task1"] - m["task1_interp"],
                             gap_avgpast=r["unif_avgpast"] - m["avgpast_interp"])
                    r["gap_task1_rel"] = r["gap_task1"] / r["unif_task1"]
                    r["gap_avgpast_rel"] = r["gap_avgpast"] / r["unif_avgpast"]
                    pending.append((len(rows), meth, mu, m["lam_star"]))
                rows.append(r)
    # direct re-solve at lambda*: one batched trajectory per method
    for meth in ("nov", "res"):
        P = [p for p in pending if p[1] == meth]
        if not P:
            continue
        Ld, _ = trajectory(prep, meth, np.array([p[3] for p in P]))
        for j, (ri, _, mu, _) in enumerate(P):
            r = rows[ri]
            r["cur_direct"] = Ld[j, mu, mu]
            r["task1_direct"] = Ld[j, mu, 0]
            r["avgpast_direct"] = float(np.mean(Ld[j, mu, :mu]))
            r["match_rel_err"] = (r["cur_direct"] - r["target_cur"]) / r["target_cur"]
            r["gap_task1_direct"] = r["unif_task1"] - r["task1_direct"]
            r["gap_avgpast_direct"] = r["unif_avgpast"] - r["avgpast_direct"]
    return rows


# ---------------------------------------------------------------------
# validation against the two-task CSV
# ---------------------------------------------------------------------
def stage2_check(seqs, ratios, LAM, lam_refs, lines):
    path = os.path.join(_REPO, "results", "reweight", "lambda_sweep.csv")
    if not os.path.exists(path):
        lines.append("[stage-2] results/reweight/lambda_sweep.csv missing; skipped")
        return
    import pandas as pd
    df = pd.read_csv(path)
    df = df[(df["mode"] == "reweight") & (df.beta.isin([0.0, 1.0]))]
    rule = {"unif": "uniform", "nov": "novelty", "res": "residual"}
    worst, worst_lam, n = 0.0, 0.0, 0
    for si, seq in enumerate(seqs):
        g = df[df.pair_name == seq["name"]]
        for mi, meth in enumerate(METHODS):
            s = g[g.rule == rule[meth]]
            for li, r in enumerate(ratios):
                hit = s[np.isclose(s.lam_ratio, r, rtol=1e-9)]
                if len(hit) != 1:
                    continue
                n += 1
                worst_lam = max(worst_lam, abs(float(hit.lam.iloc[0]) / lam_refs[si] - r) / r)
                for col, j in (("eps1", 0), ("eps2", 1)):
                    v = float(hit[col].iloc[0])
                    worst = max(worst, abs(LAM[si, mi, li, 1, j] - v) / v)
    lines.append(f"[stage-2] reproduces results/reweight/lambda_sweep.csv: {n} (seq, method, lambda) "
                 f"points, max rel diff eps1/eps2 = {worst:.2e}, lambda grid rel diff = {worst_lam:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(_REPO, "results", "five_task_cifar"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    feats = torch.load(os.path.join(_REPO, "cache", "dino_features.pt"), weights_only=False)
    for k in ("train_features", "test_features"):
        feats[k] = feats[k].float()
    seqs = build_sequences()
    seq_file_ok = seqs == generate_sequences()
    if args.limit:
        seqs = seqs[: args.limit]
    ratios, _ = lam_ratios()
    nS, nL = len(seqs), len(ratios)
    LAM = np.zeros((nS, len(METHODS), nL, T, T))
    ACC = np.zeros_like(LAM)
    LREF = np.zeros((nS, len(ref_ratios()), T, T))
    lam_refs, ranks, trDs, ne, rows = [], [], [], [], []
    lines = []
    for si, seq in enumerate(seqs):
        allc = [c for t in seq["tasks"] for c in t]
        assert len(set(allc)) == T * C, seq["name"]
        prep = prepare(seq, feats)
        lam_refs.append(prep["lam_ref"]); ranks.append(prep["ranks"]); trDs.append(prep["trD"])
        lams = ratios * prep["lam_ref"]
        for mi, meth in enumerate(METHODS):
            LAM[si, mi], ACC[si, mi] = trajectory(prep, meth, lams, check=ne)
        LREF[si], _ = trajectory(prep, "unif", ref_ratios() * prep["lam_ref"])
        rows += match_sequence(si, seq, prep, ratios, LAM[si], LREF[si])
        print(f"  seq {si + 1}/{nS} {seq['name']}  {time.time() - t0:.0f}s", flush=True)

    lines.append(f"[tasks] {nS} sequences x {T} tasks x {C} classes, all classes disjoint within a sequence")
    lines.append(f"[tasks] {CFG['sequences_file']} equals the generator output: {seq_file_ok}")
    lines.append(f"[novelty] combined PCA basis rank by stage (min..max over sequences): " + ", ".join(
        f"mu={mu + 1}: {min(r[mu] for r in ranks)}..{max(r[mu] for r in ranks)}" for mu in range(1, T)))
    tr = np.array(trDs)
    lines.append(f"[scale] tr(X_j^T X_j)/D relative to task 2, per task j (min..max): " + ", ".join(
        f"j={j + 1}: {np.min(tr[:, j] / tr[:, 1]):.3f}..{np.max(tr[:, j] / tr[:, 1]):.3f}" for j in range(T)))
    lines.append(f"[solve] normal-equation residual (rel, max over checked points) = {max(ne):.2e}")
    stage2_check(seqs, ratios, LAM, lam_refs, lines)
    st = {}
    for r in rows:
        st.setdefault((r["ref_log10"], r["method"], r["stage"], r["status"]), 0)
        st[(r["ref_log10"], r["method"], r["stage"], r["status"])] += 1
    nob = sum(1 for r in rows if not r["unif_on_branch"])
    lines.append(f"[match] uniform reference not on its own monotone branch: {nob} of {len(rows)} rows")
    for key in sorted(st):
        if key[3] != "matched":
            lines.append(f"[match] UNMATCHED ref 10^{key[0]:g} {key[1]} stage {key[2]}: {st[key]} ({key[3]})")
    me = np.array([abs(r["match_rel_err"]) for r in rows if r["status"] == "matched"])
    lines.append(f"[match] direct re-solve at lambda*: |L_mu(lambda*) - target| / target median "
                 f"{np.median(me):.2e}, 95th pct {np.percentile(me, 95):.2e}, max {me.max():.2e}")
    sk = sum(1 for r in rows if r["status"] == "matched" and r["skipped_nodes"] > 0)
    lines.append(f"[match] brackets spanning non-monotone grid points: {sk}")

    np.savez_compressed(os.path.join(args.out, "losses.npz"), L=LAM, acc=ACC, ratios=ratios,
                        L_unif_ref=LREF, ref_log10=np.asarray(CFG["reference_ratios_log10"], float),
                        lam_ref=np.array(lam_refs), methods=np.array(METHODS),
                        seqs=np.array([s["name"] for s in seqs]))
    with open(os.path.join(args.out, "matched.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MCOLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MCOLS})
    json.dump(seqs, open(os.path.join(args.out, "sequences.json"), "w"), indent=1)
    json.dump(dict(config=CFG, lam_ref=lam_refs, n_sequences=nS, runtime_s=time.time() - t0,
                   command="python scripts_linear_cifar/run_5task_cifar.py",
                   torch=torch.__version__, numpy=np.__version__),
              open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    with open(os.path.join(args.out, "validation.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()

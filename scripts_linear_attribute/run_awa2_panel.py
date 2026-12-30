#!/usr/bin/env python3
"""
AwA2 random-pair panel (the exp4 design with a shared attribute readout).

Task 1 = a random subset of 4-8 AwA2 classes, task 2 = a DISJOINT subset of 4-8 classes.
Targets, identical for both tasks on the same K neurons: the top-K-by-variance attributes
of one semantic predicate group (class-level continuous values, as in the CUB sweeps).

Two dials spread the (rho_a, rho_b) plane:
  * taxonomic closeness of the two class subsets -- sibling (both drawn inside one
    attribute-space cluster), near (two neighbouring clusters), distant (the two most
    dissimilar clusters), or free;
  * GRADED block derangement of task 2's class -> attribute mapping: for a random subset
    of `d` of the K target neurons, task 2 reports the value of a cyclically permuted
    class instead of its own (d = 0 is the natural route). The tag records d and which
    neurons.

--mode dry   : pair generation + estimators + reachability + score health (no solves).
--mode solve : the reweighting protocol (uniform / residual / novelty / residual-permuted,
               beta = 1, anchored solve, full lambda grid, matched-eps2).

Usage:
    python scripts_linear_attribute/run_awa2_panel.py --mode dry --awa-dir data/Animals_with_Attributes2 --n-pairs 200
"""
import argparse
import itertools
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.backbone import add_model_args, resolve_cache_args
from src.data_awa2 import (load_class_attributes, load_classes, parse_attribute_groups,
                           select_top_k_attributes_by_variance, class_clusters)
from src.scores import compute_all_scores
from src.subspace import (estimate_rho_a, estimate_rho_a_corrected, estimate_rho_b, estimate_pair_fixed)
from src.training import train_from_zero
from src.utils import set_seed
from src.reweight import (LAM_RATIOS, U_GRID, lambda_ref, lambda_grid, weighted_spectrum,
                          raw_power_weights, effective_sample_size,
                          monotone_branch, matched_gap, gap_on_grid, branch_slope_on_grid,
                          eps_curves, matched_gap_pairs)
from run_sweep_exp4_cub import (CSVAppender, SupergroupData, compute_global_pca_proj,
                                         compute_supergroup_pca, PAIR_CTX_SEED, RHO_A_THRESHOLD)
from src.panel_common import RULES, CSV_COLUMNS, NU, PAPER_PCA_RANK, write_spectra

PROJ, RANK = 100, PAPER_PCA_RANK      # RANK is the default of --pca-rank (the paper's 20)
RANK_COLS = ["pca_rank", "score_rank"]   # appended to both CSV schemas, after every older column
N_IMG_MAX = 1500          # cap on task images (train side), to keep N comparable across pairs
CLOSENESS = ["sibling", "near", "distant", "free"]
DER_GRADES = [0, 2, 4, 6, 8]


HS_ID = ["pair", "kind", "t", "direction", "seed_id", "draw_id", "classes", "N1", "N2",
         "rho_a", "rho_a_raw", "rho_b", "margin", "regime", "rho_a_fixed", "rho_b_fixed",
         "k_fixed", "n_shared", "alpha_fixed", "margin_fixed", "acc1_W1", "acc2_W1",
         "mean_score_a_norm", "mean_score_c_norm", "cv_score_a_norm", "cv_score_c_norm",
         "eps2_W1_rel"]


def keep_mask(n, idx):
    """0/1 weights: the anchored Gram then sums only the kept rows, i.e. hard selection."""
    w = torch.zeros(n, dtype=torch.float64)
    w[idx] = 1.0
    return w


def targets(labels, attributes, sel, der_neurons=(), n_classes_perm=None, col_src=None):
    """[n, K] class-level attribute targets; for neurons in `der_neurons` the value of a
    cyclically permuted class is reported instead (graded derangement). With `col_src`
    ({neuron j: neuron i}) neuron j instead reports its OWN class's value of attribute
    sel[i] -- a column shuffle across attributes, not a relabelling of classes."""
    Y = attributes[labels.numpy()][:, sel].copy()
    if col_src:
        Y0 = Y.copy()
        for j, i in col_src.items():
            Y[:, j] = Y0[:, i]
    elif der_neurons and n_classes_perm is not None:
        Y_perm = attributes[n_classes_perm[labels.numpy()]][:, sel]
        for j in der_neurons:
            Y[:, j] = Y_perm[:, j]
    return torch.from_numpy(Y).float()


def pick_classes(rng, clusters, closeness, n1, n2, attributes):
    """Disjoint class subsets under the requested taxonomic closeness."""
    K = clusters.max() + 1
    sizes = np.bincount(clusters, minlength=K)
    if closeness == "sibling":
        ok = [c for c in range(K) if sizes[c] >= 6]
        if not ok:
            return None
        c = rng.choice(ok); pool = np.nonzero(clusters == c)[0]
        p = rng.permutation(pool)
        half = len(pool) // 2                      # cap the sizes to what the cluster holds
        a1, a2 = min(n1, half), min(n2, len(pool) - half)
        return p[:a1], p[half:half + a2]
    if closeness in ("near", "distant"):
        cen = np.stack([attributes[clusters == c].mean(0) for c in range(K)])
        D = np.linalg.norm(cen[:, None] - cen[None], axis=2)
        np.fill_diagonal(D, np.inf if closeness == "near" else -np.inf)
        c1 = rng.randint(K)
        c2 = int(np.argmin(D[c1]) if closeness == "near" else np.argmax(D[c1]))
        p1, p2 = np.nonzero(clusters == c1)[0], np.nonzero(clusters == c2)[0]
        if len(p1) < n1 or len(p2) < n2:
            return None
        return rng.permutation(p1)[:n1], rng.permutation(p2)[:n2]
    p = rng.permutation(50)
    return p[:n1], p[n1:n1 + n2]


def draw_pair(a, tried, Xtr, ytr, Xte, yte, clusters, attributes):
    """Attempt number `tried` (1-based) of the pair stream: class subsets, sampled images
    and the joint projection. Returns None when the attempt is rejected.

    Everything is a function of (draw_id, seed_id) = divmod(tried - 1, n_seeds) and the
    options in `a`, so a case of an earlier run can be rebuilt from the draw_id and
    seed_id columns of its CSV (run_awa2_paired.py does that). The returned `rng` is the
    image-sampling generator in the state draw_permutation() expects.
    """
    draw_id = (tried - 1) // max(a.n_seeds, 1)
    seed_id = (tried - 1) % max(a.n_seeds, 1)
    did = draw_id + a.draw_offset
    drng = np.random.RandomState(2000 + did)                  # class subsets: per draw
    rng = np.random.RandomState(900000 + 97 * did + seed_id)   # image sampling: per seed
    modes = a.closeness_modes or CLOSENESS
    closeness = modes[draw_id % len(modes)]
    n1 = drng.randint(a.min_classes, a.max_classes + 1)
    n2 = drng.randint(a.min_classes, a.max_classes + 1)
    pick = pick_classes(drng, clusters, closeness, n1, n2, attributes)
    if pick is None:
        return None
    C1, C2 = pick
    if len(C1) < 2 or len(C2) < 2:
        return None
    m1 = np.isin(ytr.numpy(), C1); m2 = np.isin(ytr.numpy(), C2)
    i1 = rng.permutation(np.nonzero(m1)[0])[:a.n_img_max]
    i2 = rng.permutation(np.nonzero(m2)[0])[:a.n_img_max]
    j1, j2 = np.nonzero(np.isin(yte.numpy(), C1))[0], np.nonzero(np.isin(yte.numpy(), C2))[0]
    if len(i1) < 300 or len(i2) < 300:
        return None
    X1a, X2a = Xtr[i1], Xtr[i2]
    if a.proj_dim:
        Pp = compute_global_pca_proj(torch.cat([X1a, X2a]), a.proj_dim)
        X1, X2 = X1a @ Pp, X2a @ Pp
        X1t, X2t = Xte[j1] @ Pp, Xte[j2] @ Pp
    else:
        X1, X2 = X1a, X2a                      # raw feature space, no joint projection
        X1t, X2t = Xte[j1], Xte[j2]
    return SimpleNamespace(draw_id=draw_id, seed_id=seed_id, closeness=closeness, C1=C1, C2=C2,
                           i1=i1, i2=i2, j1=j1, j2=j2, X1=X1, X2=X2, X1t=X1t, X2t=X2t,
                           y1=ytr[i1], y2=ytr[i2], y1t=yte[j1], y2t=yte[j2], rng=rng)


def draw_permutation(rng, K, a):
    """The task-2 target permutation of a case: (d, der_neurons, route, tag, col_src).
    d = number of permuted target neurons (0 = natural). Consumes `rng` right after the
    image sampling of draw_pair()."""
    d = 0 if rng.rand() > a.der_frac else int(rng.choice(a.der_grades))
    der_neurons = tuple(sorted(rng.choice(K, size=d, replace=False).tolist())) if d else ()
    route = "natural" if d == 0 else "deranged"
    tag = "none" if d == 0 else f"d{d}:" + ",".join(map(str, der_neurons))
    col_src = None
    if d and a.der_kind == "column":
        order = rng.permutation(np.array(der_neurons))
        col_src = {int(order[i]): int(order[(i + 1) % d]) for i in range(d)}
        tag = "col" + tag
    return d, der_neurons, route, tag, col_src


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["dry", "solve"], default="dry")
    add_model_args(p, dataset="awa2")
    p.add_argument("--awa-dir", default="data/Animals_with_Attributes2")
    p.add_argument("--output", default=None)
    p.add_argument("--n-pairs", type=int, default=200)
    p.add_argument("--group", default=None, help="attribute group for the targets (default: highest total variance)")
    p.add_argument("--attr-indices", nargs="+", type=int, default=None,
                   help="explicit attribute indices for the target vector (overrides --group; "
                        "e.g. the transferability-screened selection)")
    p.add_argument("--unit-scale", action="store_true",
                   help="per-task unit scaling: standardise each target dimension with that task's "
                        "own training mean/std (dimensions constant within a task become zero)")
    p.add_argument("--output-dim", type=int, default=8)
    p.add_argument("--n-clusters", type=int, default=8)
    p.add_argument("--n-img-max", type=int, default=N_IMG_MAX,
                   help="cap on train-side images per task. Raising it lowers the "
                        "Marchenko-Pastur noise floor, so fewer noise directions clear it "
                        "and the fixed estimators see a smaller effective rank.")
    p.add_argument("--proj-dim", type=int, default=PROJ,
                   help="global PCA dimension applied to both tasks' features before anything "
                        "else; 0 disables it and works in the raw feature space. The projection "
                        "is fitted on the UNION of the two tasks, so it can only raise measured "
                        "subspace overlap -- 0 is the control for that.")
    p.add_argument("--closeness-modes", nargs="+", default=None, choices=CLOSENESS,
                   help="restrict the closeness dial to these modes (default: cycle all four). "
                        "Use to target the rho_a extremes: 'distant' reaches low rho_a, "
                        "'sibling' high rho_a")
    p.add_argument("--draw-offset", type=int, default=0,
                   help="shift the class-subset seed stream, so a top-up run draws pairs "
                        "disjoint from an earlier one")
    p.add_argument("--der-frac", type=float, default=1 / 3)
    p.add_argument("--der-kind", choices=["class", "column"], default="class",
                   help="class = deranged neurons report another task-2 class's value of the "
                        "same attribute; column = they report the own class's value of another "
                        "attribute (one random cycle over the d chosen neurons)")
    p.add_argument("--der-grades", nargs="+", type=int, default=DER_GRADES[1:],
                   help="numbers of deranged target neurons to draw from on the deranged "
                        "route (default 2 4 6 8, sized for K = 8)")
    p.add_argument("--n-seeds", type=int, default=1, help="image-sampling seeds per class-subset draw")
    p.add_argument("--min-classes", type=int, default=4)
    p.add_argument("--max-classes", type=int, default=8)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--pca-rank", type=int, default=RANK,
                   help="rank of the task PCA subspaces behind the similarity estimators: "
                        "rho_a compares the two tasks' rank-k subspaces and rho_b projects both "
                        "heads onto task 1's. Written to the CSV as pca_rank")
    p.add_argument("--score-rank", type=int, default=None,
                   help="rank of the task-1 PCA subspace the novelty score projects out "
                        "(default: --pca-rank; rho_a / rho_b keep --pca-rank). The residual "
                        "score does not use it. Written to the CSV as score_rank")
    p.add_argument("--hardsel-budgets", nargs="+", type=float, default=None,
                   help="HARD SELECTION mode: for each budget b keep the rule's top "
                        "k = int(b*N2) samples and compare against random keep-sets at "
                        "MATCHED task-2 error. Writes the hard-selection schema instead of "
                        "the reweighting one. Pair generation is identical either way.")
    p.add_argument("--n-rand", type=int, default=3,
                   help="independent random keep-sets per (pair, budget) in hard-selection mode")
    return p


def load_inputs(a):
    """Feature cache, class attributes and names, target attribute selection and class
    clusters for the options in `a`. Sets a.output_dim when --attr-indices is given."""
    cache_path = a.cache or f"cache/dino_awa2_features_{a.model or 'dino_vits16'}.pt"
    cache = torch.load(cache_path, weights_only=False)
    Xtr, ytr = cache["train_features"].float(), cache["train_labels"]
    Xte, yte = cache["test_features"].float(), cache["test_labels"]
    attributes = load_class_attributes(a.awa_dir)
    names = load_classes(a.awa_dir)
    groups = parse_attribute_groups()
    if a.attr_indices:
        grp, sel = "explicit", list(a.attr_indices)
        a.output_dim = len(sel)
    else:
        grp = a.group or max(groups, key=lambda g: attributes[:, groups[g]].var(0).sum())
        sel = select_top_k_attributes_by_variance(groups[grp], attributes, a.output_dim)
    clusters = class_clusters(attributes, a.n_clusters)
    return Xtr, ytr, Xte, yte, attributes, names, grp, sel, clusters


def main():
    a = build_parser().parse_args()
    if a.score_rank is None:
        a.score_rank = a.pca_rank
    out = a.output or f"awa2_panel_{a.mode}.csv"
    if a.mode == "solve" and os.path.exists(out):
        raise SystemExit(f"{out} exists; remove it first (not resumable)")

    Xtr, ytr, Xte, yte, attributes, names, grp, sel, clusters = load_inputs(a)
    K = a.output_dim
    print(f"AwA2: {len(Xtr)} train / {len(Xte)} test images, D = {Xtr.shape[1]}; "
          f"target group '{grp}', K = {K}, attributes {sel}, unit_scale = {a.unit_scale}; "
          f"projection = {'global PCA -> %d' % a.proj_dim if a.proj_dim else 'NONE (raw D)'}; "
          f"PCA rank = {a.pca_rank} (novelty score: {a.score_rank})", flush=True)

    hs_cols = (HS_ID + ["method", "budget", "k_sel", "n_refs", "eps1_W0", "eps2_W0", "n_overlap"]
               + [f"retgap_u{k:02d}" for k in range(NU)]
               + [f"Grel_u{k:02d}" for k in range(NU)] + RANK_COLS)
    writer = (CSVAppender(out, hs_cols if a.hardsel_budgets else CSV_COLUMNS + RANK_COLS)
              if a.mode == "solve" else None)
    rows, t0, worst_self, cond_idx, tried = [], time.time(), 0.0, 0, 0
    made = 0
    spectra = []
    while made < a.n_pairs and tried < a.n_pairs * 20:
        tried += 1
        pr = draw_pair(a, tried, Xtr, ytr, Xte, yte, clusters, attributes)
        if pr is None:
            continue
        draw_id, seed_id, closeness, rng = pr.draw_id, pr.seed_id, pr.closeness, pr.rng
        C1, C2, i1, i2 = pr.C1, pr.C2, pr.i1, pr.i2
        X1, X2, X1t, X2t = pr.X1, pr.X2, pr.X1t, pr.X2t
        y1, y2, y1t, y2t = pr.y1, pr.y2, pr.y1t, pr.y2t
        Y1, Y1t = targets(y1, attributes, sel), targets(y1t, attributes, sel)
        if a.unit_scale:
            mu, sd = Y1.mean(0, keepdim=True), Y1.std(0, keepdim=True)
            keep = (sd > 1e-6).float()
            Y1 = (Y1 - mu) / torch.where(sd > 1e-6, sd, torch.ones_like(sd)) * keep
            Y1t = (Y1t - mu) / torch.where(sd > 1e-6, sd, torch.ones_like(sd)) * keep
        set_seed(PAIR_CTX_SEED)
        W1 = train_from_zero(X1, Y1); W1d = W1.double()
        V1, V1_np = compute_supergroup_pca(SupergroupData("a", X1, X1t, y1, y1t), a.pca_rank)
        X1t_, Y1td = X1t.double(), Y1t.double(); e1_0 = float((Y1td ** 2).mean())
        rho_a_raw, cc, _, _ = estimate_rho_a(X1, X2, k=a.pca_rank)
        rho_a = estimate_rho_a_corrected(cc, RHO_A_THRESHOLD)
        lam_ref = lambda_ref(X2); lams = lambda_grid(lam_ref)
        # class -> permuted class map for the deranged route (cyclic within task 2's classes)
        cmap = np.arange(50); cmap[np.array(C2)] = np.roll(np.array(C2), 1)
        d, der_neurons, route, tag, col_src = draw_permutation(rng, K, a)
        Y2 = targets(y2, attributes, sel, der_neurons, cmap, col_src)
        Y2t = targets(y2t, attributes, sel, der_neurons, cmap, col_src)
        if a.unit_scale:
            mu2, sd2 = Y2.mean(0, keepdim=True), Y2.std(0, keepdim=True)
            keep2 = (sd2 > 1e-6).float()
            Y2 = (Y2 - mu2) / torch.where(sd2 > 1e-6, sd2, torch.ones_like(sd2)) * keep2
            Y2t = (Y2t - mu2) / torch.where(sd2 > 1e-6, sd2, torch.ones_like(sd2)) * keep2
        X2t_, Y2td = X2t.double(), Y2t.double(); e2_0 = float((Y2td ** 2).mean())
        set_seed(PAIR_CTX_SEED)
        W2 = train_from_zero(X2, Y2)
        rho_b = estimate_rho_b(W1, W2, V1_np)
        fx = estimate_pair_fixed(X1, X2, W1, W2, threshold=RHO_A_THRESHOLD)
        eta = 1 - 2 * fx["rho_a_fixed"] * fx["rho_b_fixed"] + fx["rho_a_fixed"] ** 2
        e2_W1 = float(((X2t_ @ W1d.T - Y2td) ** 2).mean())
        V1s = V1 if a.score_rank == a.pca_rank else compute_supergroup_pca(
            SupergroupData("a", X1, X1t, y1, y1t), a.score_rank)[0]
        sc = compute_all_scores(X2, Y2, W1, V1s)
        res, nov = sc["score_a_norm"].numpy(), sc["score_c_norm"].numpy()
        rec = dict(pair=made, kind=route, t=float(d), direction=tag, seed_id=seed_id, draw_id=draw_id,
                   classes=f"{closeness}|{'+'.join(names[c] for c in C1)}|{'+'.join(names[c] for c in C2)}",
                   N1=len(i1), N2=len(i2), rho_a=rho_a, rho_a_raw=rho_a_raw, rho_b=rho_b,
                   margin=rho_b - rho_a / 2, regime="catastrophic" if rho_b < rho_a / 2 else "benign",
                   rho_a_fixed=fx["rho_a_fixed"], rho_b_fixed=fx["rho_b_fixed"], k_fixed=fx["k"],
                   n_shared=fx["n_shared"], alpha_fixed=fx["alpha_fixed"],
                   margin_fixed=fx["rho_b_fixed"] - fx["rho_a_fixed"] / 2, acc1_W1=np.nan, acc2_W1=np.nan,
                   pca_rank=a.pca_rank, score_rank=a.score_rank)
        spectra.append(dict(pair=made, **{f"cc{j + 1:02d}": float(c) for j, c in enumerate(cc)}))
        health = dict(mean_score_a_norm=float(res.mean()), mean_score_c_norm=float(nov.mean()),
                      cv_score_a_norm=float(res.std() / res.mean()), cv_score_c_norm=float(nov.std() / nov.mean()),
                      eps2_W1_rel=e2_W1 / e2_0)
        made += 1
        if a.mode == "dry":
            rows.append(dict(rec, **health, closeness=closeness, n_cls1=len(C1), n_cls2=len(C2), der_d=d,
                             seed=seed_id, draw=draw_id,
                             eta_fixed=eta, onman=(e2_W1 / e2_0 >= eta), band_nonempty=(eta <= 1),
                             r_res_nov=float(spearmanr(res, nov)[0]),
                             neff_res=float(res.sum() ** 2 / (len(res) * (res ** 2).sum())),
                             neff_nov=float(nov.sum() ** 2 / (len(nov) * (nov ** 2).sum()))))
            continue

        if a.hardsel_budgets:
            N2n = len(res)

            def branch_of(w):
                return monotone_branch(lams, *eps_curves(
                    weighted_spectrum(X2, Y2, W1, w), lams, X1t_, Y1td, X2t_, Y2td))

            for b in a.hardsel_budgets:
                kk = max(1, int(b * N2n))
                srng = np.random.RandomState(777000 + 131 * cond_idx + int(round(b * 100)))
                refs = [branch_of(keep_mask(N2n, srng.choice(N2n, size=kk, replace=False)))
                        for _ in range(a.n_rand)]
                worst_self = max(worst_self,
                                 float(np.max(np.abs(matched_gap(refs[0], refs[0])["G"]))))

                def emit_hs(method, pairs_):
                    m, ov, _, _, m_rel = matched_gap_pairs(pairs_, e1_0)
                    row = dict(rec); row.update(health)
                    row.update(method=method, budget=b, k_sel=kk, n_refs=len(pairs_),
                               eps1_W0=e1_0, eps2_W0=e2_0, n_overlap=ov)
                    for j in range(NU):
                        row[f"retgap_u{j:02d}"] = m[j]
                        row[f"Grel_u{j:02d}"] = m_rel[j]
                    writer.append(row)

                emit_hs("random", [(refs[i], refs[j])
                                   for i, j in itertools.permutations(range(a.n_rand), 2)])
                for rule, key in RULES.items():
                    if key is None or rule.endswith("_perm"):
                        continue
                    top = torch.topk(sc[key].flatten(), kk).indices.numpy()
                    run = branch_of(keep_mask(N2n, top))
                    emit_hs(rule, [(r_, run) for r_ in refs])
                cond_idx += 1
            if made % 25 == 0:
                print(f"  {made} pairs ({time.time() - t0:.0f}s)", flush=True)
            continue

        spec_u = weighted_spectrum(X2, Y2, W1, None)
        e1u, e2u = eps_curves(spec_u, lams, X1t_, Y1td, X2t_, Y2td)
        ref = monotone_branch(lams, e1u, e2u)
        worst_self = max(worst_self, float(np.max(np.abs(matched_gap(ref, ref)["G"]))))
        slope = branch_slope_on_grid(ref); i_ref = 1 + int(np.argmin(np.abs(LAM_RATIOS - 1.0)))
        cond_idx += 1

        def emit(method, run, e1, e2, neff):
            g = matched_gap(ref, run)
            retgap = gap_on_grid(g, "G") / e1_0; grel = gap_on_grid(g, "G_rel")
            row = dict(rec); row.update(health)
            row.update(method=method, beta=(a.beta if method != "uniform" else 0.0), lam_ref=lam_ref,
                       neff_frac=neff, eps1_W0=e1_0, eps2_W0=e2_0,
                       ret_lamref=1 - e1[i_ref] / e1_0, t2_lamref=1 - e2[i_ref] / e2_0,
                       eps2_min_ref=g["eps2_min"], eps2_max_ref=g["eps2_max"],
                       n_branch_ref=len(ref[0]), n_branch_run=len(run[0]), n_overlap=len(g["u"]),
                       u_min=float(g["u"].min()) if len(g["u"]) else np.nan,
                       u_max=float(g["u"].max()) if len(g["u"]) else np.nan)
            for k in range(NU):
                row[f"retgap_u{k:02d}"] = retgap[k]; row[f"Grel_u{k:02d}"] = grel[k]
                row[f"slope_u{k:02d}"] = slope[k] if method == "uniform" else np.nan
            writer.append(row)

        emit("uniform", ref, e1u, e2u, 1.0)
        for rule, key in RULES.items():
            if key is None:
                continue
            w = raw_power_weights(sc[key], a.beta)
            if rule.endswith("_perm"):
                w = w[torch.from_numpy(np.random.RandomState(1000 + cond_idx).permutation(len(res)))]
            spec = weighted_spectrum(X2, Y2, W1, w)
            e1r, e2r = eps_curves(spec, lams, X1t_, Y1td, X2t_, Y2td)
            emit(rule, monotone_branch(lams, e1r, e2r), e1r, e2r, effective_sample_size(w) / len(res))
        if made % 25 == 0:
            print(f"  {made} pairs ({time.time() - t0:.0f}s)", flush=True)

    if writer:
        writer.close()
        print(f"wrote {write_spectra(out, spectra)}")
        print(f"Done. {cond_idx} conditions in {time.time() - t0:.1f}s -> {out}. "
              f"Uniform-vs-uniform self check: max|G| = {worst_self:.1e} (must be 0).")
        return

    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    print(f"\n{len(df)} pairs ({int((df.kind=='natural').sum())} natural + {int((df.kind=='deranged').sum())} deranged) "
          f"from {tried} draws; N per task {df.N1.min()}-{df.N1.max()}; classes/task {df.n_cls1.min()}-{df.n_cls1.max()}; "
          f"k_fixed {df.k_fixed.min()}-{df.k_fixed.max()}; n_shared {df.n_shared.min()}-{df.n_shared.max()}")
    for route in ("natural", "deranged", "ALL"):
        d = df if route == "ALL" else df[df.kind == route]
        if not len(d):
            continue
        print(f"\n=== {route} (n={len(d)}) ===")
        for c in ("rho_a_fixed", "rho_b_fixed", "margin_fixed", "eps2_W1_rel", "eta_fixed", "r_res_nov", "neff_res", "cv_score_a_norm"):
            s = d[c].describe(percentiles=q)
            print(f"  {c:16s} min {s['min']:+.3f} | 5% {s['5%']:+.3f} | 25% {s['25%']:+.3f} | 50% {s['50%']:+.3f} | 75% {s['75%']:+.3f} | 95% {s['95%']:+.3f} | max {s['max']:+.3f}")
        m = d.margin_fixed
        print(f"  margin bins: < -0.18 {int((m<-0.18).sum())} | [-0.18,-0.06) {int(((m>=-0.18)&(m<-0.06)).sum())} | "
              f"inside +/-0.06 {int(m.abs().le(0.06).sum())} | (0.06,0.18] {int(((m>0.06)&(m<=0.18)).sum())} | > 0.18 {int((m>0.18).sum())}")
        print(f"  conflict side (margin < 0): {int((m<0).sum())}; below -0.06: {int((m<-0.06).sum())}; "
              f"band non-empty {int(d.band_nonempty.sum())}; on-manifold {int(d.onman.sum())}; "
              f"ratio<0.15 {int((d.eps2_W1_rel<0.15).sum())}; ratio>0.9 {int((d.eps2_W1_rel>0.9).sum())}")
    print("\n=== by taxonomic closeness (natural route) ===")
    n = df[df.kind == "natural"]
    print(n.groupby("closeness").agg(n=("pair", "size"), rho_a=("rho_a_fixed", "mean"), rho_b=("rho_b_fixed", "mean"),
                                     margin=("margin_fixed", "mean"), ratio=("eps2_W1_rel", "mean")).round(3).to_string())
    print("\n=== by derangement grade d (deranged route) ===")
    dd = df[df.kind == "deranged"]
    if len(dd):
        print(dd.groupby("der_d").agg(n=("pair", "size"), rho_b=("rho_b_fixed", "mean"), margin=("margin_fixed", "mean"),
                                      ratio=("eps2_W1_rel", "mean")).round(3).to_string())
    print("\n=== occupancy of the (rho_a, rho_b) plane, natural | deranged ===")
    gx, gy = pd.cut(df.rho_a_fixed, 5), pd.cut(df.rho_b_fixed, 5)
    tn = pd.crosstab(gy[df.kind == "natural"], gx[df.kind == "natural"])
    td = pd.crosstab(gy[df.kind == "deranged"], gx[df.kind == "deranged"]).reindex_like(tn).fillna(0).astype(int)
    print((tn.astype(str) + " | " + td.astype(str)).iloc[::-1].to_string())


if __name__ == "__main__":
    main()

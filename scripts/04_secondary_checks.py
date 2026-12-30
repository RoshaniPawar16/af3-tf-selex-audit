#!/usr/bin/env python3
"""
Run bias, transfer, and intermediate-cohort diagnostics on the cleaned table:
  1. Ref vs Alt directional bias per TF and GC->AT decomposition of ddG_sym.
  2. SNP-disjoint leave-one-TF-out selective abstention (AURC) comparing
     AF3-FoldX agreement against stacked model confidence.
  3. Score monotonicity and |PBS| correlation on Intermed (0.01 <= p <= 0.5).
  4. Plot summary figures under results/figures/.

Writes:
  - results/04_secondary_checks.json
  - results/figures/fig1_baseline_ladder.png
  - results/figures/fig2_bias_and_abstention.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

N_BOOT = 1000
SEED = 42


def boot_mean_ci(vals: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    pt = float(np.mean(vals))
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return pt, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compute_aurc(risks: np.ndarray, scores: np.ndarray, min_cov: float = 0.1) -> float:
    """
    Exact Area Under Risk-Coverage curve (normalized over [min_cov, 1.0]).
    Higher score = retained first (higher confidence/agreement).
    Deterministic tie handling: average risk across tied scores.
    """
    n = len(risks)
    # Sort descending by score; average risks within exact ties so tie order doesn't matter
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    r_sorted = risks[order].astype(np.float64)

    # Replace tied groups with group mean risk
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            r_sorted[i:j] = r_sorted[i:j].mean()
        i = j

    cum_risk = np.cumsum(r_sorted) / np.arange(1, n + 1, dtype=np.float64)
    covs = np.arange(1, n + 1, dtype=np.float64) / n
    mask = covs >= min_cov
    c_sel = covs[mask]
    r_sel = cum_risk[mask]
    if len(c_sel) < 2:
        return float(cum_risk[-1])
    return float(np.trapezoid(r_sel, c_sel) / (c_sel[-1] - c_sel[0]))


def clustered_boot_aurc(
    risks: np.ndarray,
    groups: np.ndarray,
    score_dict: dict[str, np.ndarray],
    baseline_key: str = "stack_conf",
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    rng = np.random.default_rng(seed)
    uniq_c, inv = np.unique(groups, return_inverse=True)
    c_to_rows = [np.where(inv == c)[0] for c in range(len(uniq_c))]
    n_c = len(uniq_c)
    one_to_one = (n_c == len(risks))

    keys = list(score_dict.keys())
    pt = {k: compute_aurc(risks, score_dict[k]) for k in keys}
    boot = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

    for b in range(n_boot):
        sc = rng.integers(0, n_c, size=n_c)
        idx = sc if one_to_one else np.concatenate([c_to_rows[c] for c in sc])
        rb = risks[idx]
        for k in keys:
            boot[k][b] = compute_aurc(rb, score_dict[k][idx])

    out = {
        "full_coverage_risk": round(float(risks.mean()), 4),
        "aurc": {
            k: {
                "point": round(pt[k], 4),
                "ci95": [round(float(np.percentile(boot[k], 2.5)), 4), round(float(np.percentile(boot[k], 97.5)), 4)],
            }
            for k in keys
        },
        "delta_vs_stack_conf": {},
    }
    for k in keys:
        if k == baseline_key:
            continue
        d_pt = pt[k] - pt[baseline_key]
        d_b = boot[k] - boot[baseline_key]
        p_val = float(2.0 * min(np.mean(d_b <= 0), np.mean(d_b >= 0)))
        p_val = max(p_val, 1.0 / (n_boot + 1))
        out["delta_vs_stack_conf"][k] = {
            "delta_aurc": round(d_pt, 4),
            "ci95": [round(float(np.percentile(d_b, 2.5)), 4), round(float(np.percentile(d_b, 97.5)), 4)],
            "p_val": round(p_val, 4),
        }
    return out


def run_ref_alt_bias_audit(df: pd.DataFrame) -> dict:
    """Check 1: Reference vs Alternative allele directional bias per TF & GC->AT decomposition."""
    df = df.copy()
    df["sub_class"] = df["ref"] + "->" + df["alt"]

    # Non-pbSNP global substitution-class means for diagnostic GC decomposition
    nonpb_all = df[df["clean_type"] == "Non-pbSNPs"]
    sub_means = nonpb_all.groupby("sub_class")["ddG_sym"].mean().to_dict()
    df["ddG_sym_gc_resid_diag"] = df["ddG_sym"] - df["sub_class"].map(sub_means)

    gc_decomp = {}
    for label, val in [("GC_to_AT", 1), ("AT_to_GC", -1), ("GC_neutral", 0)]:
        sub = nonpb_all[nonpb_all["is_gc_to_at_signed"] == val]
        m_ddg, lo, hi = boot_mean_ci(sub["ddG_sym"].to_numpy())
        m_di, di_lo, di_hi = boot_mean_ci(sub["delta_ipTM"].to_numpy())
        gc_decomp[label] = {
            "n_nonpb": int(len(sub)),
            "ddG_sym_mean": round(m_ddg, 4),
            "ddG_sym_ci95": [round(lo, 4), round(hi, 4)],
            "ddG_sym_median": round(float(sub["ddG_sym"].median()), 4),
            "delta_ipTM_mean": round(m_di, 5),
            "delta_ipTM_ci95": [round(di_lo, 5), round(di_hi, 5)],
        }

    per_tf = {}
    metrics_null = ["PBS_best", "delta_pwm", "delta_ipTM", "ddG_sym", "ddG_sym_gc_resid_diag", "delta_Interface"]
    metrics_dir = ["delta_pwm", "delta_ipTM", "ddG_sym", "ddG_sym_gc_resid_diag", "delta_Interface"]

    for tf, g in df.groupby("TF"):
        nonpb = g[g["clean_type"] == "Non-pbSNPs"]
        pb_ref = g[g["clean_pref"] == "Ref preference"]
        pb_alt = g[g["clean_pref"] == "Alt preference"]

        null_stats = {}
        for m in metrics_null:
            arr = nonpb[m].to_numpy(dtype=np.float64)
            pt, lo, hi = boot_mean_ci(arr)
            null_stats[m] = {
                "mean": round(pt, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "median": round(float(np.median(arr)), 4),
                "frac_pos": round(float(np.mean(arr > 0)), 4),
                "frac_neg": round(float(np.mean(arr < 0)), 4),
            }

        # Directional sign accuracy asymmetry on Ref-pref vs Alt-pref pbSNPs
        dir_asym = {}
        for m in metrics_dir:
            acc_ref = float(np.mean(pb_ref[m].to_numpy() > 0))
            acc_alt = float(np.mean(pb_alt[m].to_numpy() < 0))
            dir_asym[m] = {
                "acc_ref_pref": round(acc_ref, 4),
                "acc_alt_pref": round(acc_alt, 4),
                "ref_minus_alt_acc": round(acc_ref - acc_alt, 4),
                "med_ref_pref": round(float(pb_ref[m].median()), 4),
                "med_alt_pref": round(float(pb_alt[m].median()), 4),
            }

        per_tf[tf] = {
            "n_nonpb": int(len(nonpb)),
            "n_pb_ref": int(len(pb_ref)),
            "n_pb_alt": int(len(pb_alt)),
            "nonpb_gc_to_at_frac": round(float((nonpb["is_gc_to_at_signed"] == 1).mean()), 4),
            "nonpb_at_to_gc_frac": round(float((nonpb["is_gc_to_at_signed"] == -1).mean()), 4),
            "nonpb_null_bias": null_stats,
            "pbsnp_directional_asymmetry": dir_asym,
        }

    return {"nonpb_gc_decomposition": gc_decomp, "per_tf": per_tf}


def fit_loto_meta(
    X_af3_tr: np.ndarray,
    X_fx_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_af3_te: np.ndarray,
    X_fx_te: np.ndarray,
    class_weight: str | None = "balanced",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit AF3, FoldX, and OOF meta-stacked logistic models strictly on training TFs."""
    # Inner OOF on training TFs to fit meta-stacker without overfitting
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_af3 = np.zeros(len(y_tr), dtype=np.float64)
    oof_fx = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in sgkf.split(X_af3_tr, y_tr, groups=g_tr):
        sc_a = StandardScaler().fit(X_af3_tr[itr])
        m_a = LogisticRegression(class_weight=class_weight, max_iter=1000).fit(
            sc_a.transform(X_af3_tr[itr]), y_tr[itr]
        )
        oof_af3[iva] = m_a.predict_proba(sc_a.transform(X_af3_tr[iva]))[:, 1]

        sc_f = StandardScaler().fit(X_fx_tr[itr])
        m_f = LogisticRegression(class_weight=class_weight, max_iter=1000).fit(
            sc_f.transform(X_fx_tr[itr]), y_tr[itr]
        )
        oof_fx[iva] = m_f.predict_proba(sc_f.transform(X_fx_tr[iva]))[:, 1]

    eps = 1e-5
    Z_tr = np.column_stack([logit(np.clip(oof_af3, eps, 1 - eps)), logit(np.clip(oof_fx, eps, 1 - eps))])
    sc_m = StandardScaler().fit(Z_tr)
    meta = LogisticRegression(class_weight=class_weight, max_iter=1000).fit(sc_m.transform(Z_tr), y_tr)

    # Refit base models on all training TFs and predict on held-out TF
    sc_a_full = StandardScaler().fit(X_af3_tr)
    m_a_full = LogisticRegression(class_weight=class_weight, max_iter=1000).fit(
        sc_a_full.transform(X_af3_tr), y_tr
    )
    p_af3_te = m_a_full.predict_proba(sc_a_full.transform(X_af3_te))[:, 1]

    sc_f_full = StandardScaler().fit(X_fx_tr)
    m_f_full = LogisticRegression(class_weight=class_weight, max_iter=1000).fit(
        sc_f_full.transform(X_fx_tr), y_tr
    )
    p_fx_te = m_f_full.predict_proba(sc_f_full.transform(X_fx_te))[:, 1]

    Z_te = np.column_stack([logit(np.clip(p_af3_te, eps, 1 - eps)), logit(np.clip(p_fx_te, eps, 1 - eps))])
    p_stack_te = meta.predict_proba(sc_m.transform(Z_te))[:, 1]
    return p_af3_te, p_fx_te, p_stack_te


def run_loto_abstention_and_intermed(df: pd.DataFrame) -> dict:
    """Check 2: Strictly SNP-disjoint LOTO selective abstention + Intermed behaviour."""
    df = df.copy()
    df["sub_class"] = df["ref"] + "->" + df["alt"]
    tfs = sorted(df["TF"].unique().tolist())

    # --- LOTO Task 1: pbSNP vs Non-pbSNP (and apply to Intermed!) ---
    t1_per_tf = {}
    t1_pool_rows = []
    intermed_per_tf = {}
    intermed_pool = []

    bin_df = df[df["clean_type"].isin(["pbSNPs", "Non-pbSNPs"])].copy()
    int_df = df[df["clean_type"] == "Intermed"].copy()

    for target_tf in tfs:
        te = bin_df[bin_df["TF"] == target_tf].reset_index(drop=True)
        te_int = int_df[int_df["TF"] == target_tf].reset_index(drop=True)
        target_snps = set(df.loc[df["TF"] == target_tf, "global_snp_id"])

        tr_raw = bin_df[bin_df["TF"] != target_tf]
        tr = tr_raw[~tr_raw["global_snp_id"].isin(target_snps)].reset_index(drop=True)
        n_excluded = int(len(tr_raw) - len(tr))

        # Fit substitution-class ddG_sym mean strictly on training TFs
        tr_sub_means = tr.groupby("sub_class")["ddG_sym"].mean().to_dict()
        tr_gmean = float(tr["ddG_sym"].mean())

        def make_t1_feats(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            ddg_r = d["ddG_sym"].to_numpy() - np.array([tr_sub_means.get(s, tr_gmean) for s in d["sub_class"]])
            X_af3 = np.column_stack([np.abs(d["delta_ipTM"].to_numpy()), d["top_ipTM"].to_numpy()])
            X_fx = np.column_stack([np.abs(ddg_r), d["ddG_maxipTM"].to_numpy(), np.abs(d["delta_Interface"].to_numpy())])
            return X_af3, X_fx

        X_af3_tr, X_fx_tr = make_t1_feats(tr)
        X_af3_te, X_fx_te = make_t1_feats(te)
        y_tr = (tr["clean_type"] == "pbSNPs").astype(int).to_numpy()
        y_te = (te["clean_type"] == "pbSNPs").astype(int).to_numpy()
        g_tr = tr["global_snp_id"].to_numpy()
        g_te = te["global_snp_id"].to_numpy()

        p_af3, p_fx, p_stack = fit_loto_meta(
            X_af3_tr, X_fx_tr, y_tr, g_tr, X_af3_te, X_fx_te, class_weight="balanced"
        )

        # Evaluate selective abstention using balanced 0-1 error risk (threshold 0.5 on class-balanced probs)
        # AND continuous Brier risk
        err_01 = ((p_stack >= 0.5).astype(int) != y_te).astype(np.float64)
        brier = (p_stack - y_te) ** 2

        scores = {
            "stack_conf": np.abs(p_stack - 0.5),
            "af3_foldx_agree": 1.0 - np.abs(p_af3 - p_fx),
            "hybrid_conf_agree": np.abs(p_stack - 0.5) * (1.0 - np.abs(p_af3 - p_fx)),
        }

        t1_per_tf[target_tf] = {
            "n_test": int(len(te)),
            "n_pos": int(y_te.sum()),
            "n_train_after_snp_exclusion": int(len(tr)),
            "n_overlap_train_rows_excluded": n_excluded,
            "auroc_af3": round(float(roc_auc_score(y_te, p_af3)), 4),
            "auroc_foldx": round(float(roc_auc_score(y_te, p_fx)), 4),
            "auroc_stack": round(float(roc_auc_score(y_te, p_stack)), 4),
            "abstention_err01": clustered_boot_aurc(err_01, g_te, scores),
            "abstention_brier": clustered_boot_aurc(brier, g_te, scores),
        }

        te_store = pd.DataFrame({
            "TF": target_tf,
            "global_snp_id": g_te,
            "y": y_te,
            "p_af3": p_af3,
            "p_fx": p_fx,
            "p_stack": p_stack,
            "err_01": err_01,
            "brier": brier,
        })
        t1_pool_rows.append(te_store)

        # Apply exact same LOTO models to held-out Intermed cohort for target_tf
        X_af3_int, X_fx_int = make_t1_feats(te_int)
        p_af3_i, p_fx_i, p_stack_i = fit_loto_meta(
            X_af3_tr, X_fx_tr, y_tr, g_tr, X_af3_int, X_fx_int, class_weight="balanced"
        )
        abs_pbs_i = np.abs(te_int["PBS_best"].to_numpy())
        neglogp_i = -np.log10(np.clip(te_int["pval_min"].to_numpy(), 1e-300, 1.0))

        def sp(x: np.ndarray, yv: np.ndarray) -> dict:
            r, p = spearmanr(x, yv)
            return {"rho": round(float(r), 4), "p": float(f"{p:.2e}")}

        # Tier comparison: Non-pbSNPs -> Intermed -> pbSNPs
        m_non = (y_te == 0)
        m_pb = (y_te == 1)
        intermed_per_tf[target_tf] = {
            "n_intermed": int(len(te_int)),
            "n_pure_intermed": int(te_int["is_pure_intermed"].sum()),
            "mean_p_stack_by_tier": {
                "Non_pbSNPs": round(float(p_stack[m_non].mean()), 4),
                "Intermed": round(float(p_stack_i.mean()), 4),
                "pbSNPs": round(float(p_stack[m_pb].mean()), 4),
            },
            "mean_disagreement_by_tier": {
                "Non_pbSNPs": round(float(np.abs(p_af3[m_non] - p_fx[m_non]).mean()), 4),
                "Intermed": round(float(np.abs(p_af3_i - p_fx_i).mean()), 4),
                "pbSNPs": round(float(np.abs(p_af3[m_pb] - p_fx[m_pb]).mean()), 4),
            },
            "mean_abs_delta_pwm_by_tier": {
                "Non_pbSNPs": round(float(te.loc[m_non, "abs_delta_pwm"].mean()), 4),
                "Intermed": round(float(te_int["abs_delta_pwm"].mean()), 4),
                "pbSNPs": round(float(te.loc[m_pb, "abs_delta_pwm"].mean()), 4),
            },
            "intermed_spearman_vs_abs_PBS": {
                "p_stack": sp(p_stack_i, abs_pbs_i),
                "abs_delta_ipTM": sp(np.abs(te_int["delta_ipTM"].to_numpy()), abs_pbs_i),
                "ddG_maxipTM": sp(te_int["ddG_maxipTM"].to_numpy(), abs_pbs_i),
                "abs_delta_pwm": sp(te_int["abs_delta_pwm"].to_numpy(), abs_pbs_i),
            },
            "intermed_spearman_vs_neglog10_pval": {
                "p_stack": sp(p_stack_i, neglogp_i),
                "abs_delta_ipTM": sp(np.abs(te_int["delta_ipTM"].to_numpy()), neglogp_i),
                "ddG_maxipTM": sp(te_int["ddG_maxipTM"].to_numpy(), neglogp_i),
                "abs_delta_pwm": sp(te_int["abs_delta_pwm"].to_numpy(), neglogp_i),
            },
        }
        intermed_pool.append(pd.DataFrame({
            "TF": target_tf,
            "global_snp_id": te_int["global_snp_id"].to_numpy(),
            "p_af3": p_af3_i,
            "p_fx": p_fx_i,
            "p_stack": p_stack_i,
            "abs_pbs": abs_pbs_i,
            "neglogp": neglogp_i,
            "abs_delta_pwm": te_int["abs_delta_pwm"].to_numpy(),
            "abs_delta_ipTM": np.abs(te_int["delta_ipTM"].to_numpy()),
            "ddG_maxipTM": te_int["ddG_maxipTM"].to_numpy(),
        }))

    t1_pool_df = pd.concat(t1_pool_rows, ignore_index=True)
    t1_pool_scores = {
        "stack_conf": np.abs(t1_pool_df["p_stack"].to_numpy() - 0.5),
        "af3_foldx_agree": 1.0 - np.abs(t1_pool_df["p_af3"].to_numpy() - t1_pool_df["p_fx"].to_numpy()),
        "hybrid_conf_agree": np.abs(t1_pool_df["p_stack"].to_numpy() - 0.5)
        * (1.0 - np.abs(t1_pool_df["p_af3"].to_numpy() - t1_pool_df["p_fx"].to_numpy())),
    }
    t1_pooled = {
        "n_rows": int(len(t1_pool_df)),
        "n_unique_snps": int(t1_pool_df["global_snp_id"].nunique()),
        "auroc_af3": round(float(roc_auc_score(t1_pool_df["y"], t1_pool_df["p_af3"])), 4),
        "auroc_foldx": round(float(roc_auc_score(t1_pool_df["y"], t1_pool_df["p_fx"])), 4),
        "auroc_stack": round(float(roc_auc_score(t1_pool_df["y"], t1_pool_df["p_stack"])), 4),
        "abstention_err01": clustered_boot_aurc(
            t1_pool_df["err_01"].to_numpy(), t1_pool_df["global_snp_id"].to_numpy(), t1_pool_scores
        ),
        "abstention_brier": clustered_boot_aurc(
            t1_pool_df["brier"].to_numpy(), t1_pool_df["global_snp_id"].to_numpy(), t1_pool_scores
        ),
    }

    # --- LOTO Task 2: Ref vs Alt Preference on pbSNPs (balanced directional task!) ---
    t2_per_tf = {}
    t2_pool_rows = []
    dir_df = df[df["clean_pref"].isin(["Ref preference", "Alt preference"])].copy()

    for target_tf in tfs:
        te = dir_df[dir_df["TF"] == target_tf].reset_index(drop=True)
        target_snps = set(df.loc[df["TF"] == target_tf, "global_snp_id"])
        tr_raw = dir_df[dir_df["TF"] != target_tf]
        tr = tr_raw[~tr_raw["global_snp_id"].isin(target_snps)].reset_index(drop=True)

        # Fit substitution-class ddG_sym mean on Non-pbSNPs of training TFs (unbiased GC baseline!)
        tr_nonpb = df[(df["TF"] != target_tf) & (~df["global_snp_id"].isin(target_snps)) & (df["clean_type"] == "Non-pbSNPs")]
        tr_sub_means = tr_nonpb.groupby("sub_class")["ddG_sym"].mean().to_dict()
        tr_gmean = float(tr_nonpb["ddG_sym"].mean())

        def make_t2_feats(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            ddg_r = d["ddG_sym"].to_numpy() - np.array([tr_sub_means.get(s, tr_gmean) for s in d["sub_class"]])
            X_af3 = d[["delta_ipTM"]].to_numpy(dtype=np.float64)
            X_fx = np.column_stack([ddg_r, d["delta_Interface"].to_numpy(dtype=np.float64)])
            return X_af3, X_fx

        X_af3_tr, X_fx_tr = make_t2_feats(tr)
        X_af3_te, X_fx_te = make_t2_feats(te)
        y_tr = (tr["clean_pref"] == "Ref preference").astype(int).to_numpy()
        y_te = (te["clean_pref"] == "Ref preference").astype(int).to_numpy()
        g_tr = tr["global_snp_id"].to_numpy()
        g_te = te["global_snp_id"].to_numpy()

        p_af3, p_fx, p_stack = fit_loto_meta(
            X_af3_tr, X_fx_tr, y_tr, g_tr, X_af3_te, X_fx_te, class_weight=None
        )
        err_01 = ((p_stack >= 0.5).astype(int) != y_te).astype(np.float64)
        brier = (p_stack - y_te) ** 2
        sign_agree = ((p_af3 >= 0.5) == (p_fx >= 0.5))

        scores = {
            "stack_conf": np.abs(p_stack - 0.5),
            "af3_foldx_agree": 1.0 - np.abs(p_af3 - p_fx),
            "hybrid_conf_agree": np.abs(p_stack - 0.5) * (1.0 - np.abs(p_af3 - p_fx)),
        }
        t2_per_tf[target_tf] = {
            "n_test": int(len(te)),
            "auroc_af3": round(float(roc_auc_score(y_te, p_af3)), 4),
            "auroc_foldx": round(float(roc_auc_score(y_te, p_fx)), 4),
            "auroc_stack": round(float(roc_auc_score(y_te, p_stack)), 4),
            "sign_agree_frac": round(float(sign_agree.mean()), 4),
            "err_when_agree": round(float(err_01[sign_agree].mean()), 4) if sign_agree.any() else None,
            "err_when_disagree": round(float(err_01[~sign_agree].mean()), 4) if (~sign_agree).any() else None,
            "abstention_err01": clustered_boot_aurc(err_01, g_te, scores),
            "abstention_brier": clustered_boot_aurc(brier, g_te, scores),
        }
        t2_pool_rows.append(pd.DataFrame({
            "TF": target_tf,
            "global_snp_id": g_te,
            "y": y_te,
            "p_af3": p_af3,
            "p_fx": p_fx,
            "p_stack": p_stack,
            "err_01": err_01,
            "brier": brier,
            "sign_agree": sign_agree.astype(int),
        }))

    t2_pool_df = pd.concat(t2_pool_rows, ignore_index=True)
    t2_pool_scores = {
        "stack_conf": np.abs(t2_pool_df["p_stack"].to_numpy() - 0.5),
        "af3_foldx_agree": 1.0 - np.abs(t2_pool_df["p_af3"].to_numpy() - t2_pool_df["p_fx"].to_numpy()),
        "hybrid_conf_agree": np.abs(t2_pool_df["p_stack"].to_numpy() - 0.5)
        * (1.0 - np.abs(t2_pool_df["p_af3"].to_numpy() - t2_pool_df["p_fx"].to_numpy())),
    }
    sa = t2_pool_df["sign_agree"].to_numpy().astype(bool)
    t2_pooled = {
        "n_rows": int(len(t2_pool_df)),
        "n_unique_snps": int(t2_pool_df["global_snp_id"].nunique()),
        "auroc_af3": round(float(roc_auc_score(t2_pool_df["y"], t2_pool_df["p_af3"])), 4),
        "auroc_foldx": round(float(roc_auc_score(t2_pool_df["y"], t2_pool_df["p_fx"])), 4),
        "auroc_stack": round(float(roc_auc_score(t2_pool_df["y"], t2_pool_df["p_stack"])), 4),
        "sign_agree_frac": round(float(sa.mean()), 4),
        "err_when_agree": round(float(t2_pool_df.loc[sa, "err_01"].mean()), 4),
        "err_when_disagree": round(float(t2_pool_df.loc[~sa, "err_01"].mean()), 4),
        "abstention_err01": clustered_boot_aurc(
            t2_pool_df["err_01"].to_numpy(), t2_pool_df["global_snp_id"].to_numpy(), t2_pool_scores
        ),
        "abstention_brier": clustered_boot_aurc(
            t2_pool_df["brier"].to_numpy(), t2_pool_df["global_snp_id"].to_numpy(), t2_pool_scores
        ),
    }

    int_pool_df = pd.concat(intermed_pool, ignore_index=True)
    intermed_pooled = {
        "n_intermed": int(len(int_pool_df)),
        "spearman_vs_abs_PBS": {
            c: {
                "rho": round(float(spearmanr(int_pool_df[c], int_pool_df["abs_pbs"]).statistic), 4),
                "p": float(f"{spearmanr(int_pool_df[c], int_pool_df['abs_pbs']).pvalue:.2e}"),
            }
            for c in ["p_stack", "abs_delta_ipTM", "ddG_maxipTM", "abs_delta_pwm"]
        },
        "spearman_vs_neglog10_pval": {
            c: {
                "rho": round(float(spearmanr(int_pool_df[c], int_pool_df["neglogp"]).statistic), 4),
                "p": float(f"{spearmanr(int_pool_df[c], int_pool_df['neglogp']).pvalue:.2e}"),
            }
            for c in ["p_stack", "abs_delta_ipTM", "ddG_maxipTM", "abs_delta_pwm"]
        },
    }

    return {
        "loto_pb_vs_nonpb": {"per_tf": t1_per_tf, "pooled": t1_pooled},
        "loto_pref_direction": {"per_tf": t2_per_tf, "pooled": t2_pooled},
        "intermed_cohort": {"per_tf": intermed_per_tf, "pooled": intermed_pooled},
    }, t2_pool_df


def make_figures(bias_res: dict, loto_res: dict, t2_pool_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ladder = json.loads((RESULTS_DIR / "03_baseline_ladder_results.json").read_text())

    # Figure 1: Per-TF Baseline Ladder (pbSNP vs Non-pbSNP AUROC + paired ΔAUROC over Step B)
    r1 = ladder["primary_pb_vs_nonpb"]
    tfs = ["ELK3", "SF-1", "SPIB", "ETV4", "MEIS2", "PAX5_DBD"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

    # Panel A: AUROC ladder
    ax = axes[0]
    x = np.arange(len(tfs))
    steps = [
        ("Step_A_compact", "Step A: Seq comp", "#94a3b8"),
        ("Step_B", "Step B: + JASPAR PWM", "#1d4ed8"),
        ("Step_C_iptm_full", "Step C: + AF3 ipTM", "#0ea5e9"),
        ("Step_C_foldx_full", "Step C: + FoldX ddG", "#f59e0b"),
        ("Step_C_both", "Step C: + Both", "#10b981"),
    ]
    w = 0.16
    for i, (m, lbl, col) in enumerate(steps):
        vals = [r1[t]["models"][m]["auroc"] for t in tfs]
        lo = [r1[t]["models"][m]["auroc"] - r1[t]["models"][m]["auroc_ci95"][0] for t in tfs]
        hi = [r1[t]["models"][m]["auroc_ci95"][1] - r1[t]["models"][m]["auroc"] for t in tfs]
        ax.bar(x + (i - 2) * w, vals, width=w, label=lbl, color=col, alpha=0.9)
        ax.errorbar(x + (i - 2) * w, vals, yerr=[lo, hi], fmt="none", ecolor="#1e293b", elinewidth=0.9, capsize=2)
    ax.axhline(0.5, color="#cbd5e1", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(tfs, fontsize=9)
    ax.set_ylim(0.45, 1.08)
    ax.set_ylabel("Out-of-Fold AUROC (95% clustered boot CI)")
    ax.set_title("A. pbSNP vs Non-pbSNP Baseline Ladder")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper right")

    # Panel B: Paired incremental ΔAUROC over Step B
    ax = axes[1]
    deltas = [
        ("Step_C_iptm__minus__Step_B", "+ ΔipTM only", "#0284c7"),
        ("Step_C_iptm_full__minus__Step_B", "+ ΔipTM & top_ipTM", "#38bdf8"),
        ("Step_C_foldx_full__minus__Step_B", "+ FoldX (GC-adj)", "#f59e0b"),
        ("Step_C_both__minus__Step_B", "+ AF3 + FoldX", "#10b981"),
    ]
    w2 = 0.19
    for i, (k, lbl, col) in enumerate(deltas):
        vals = [r1[t]["paired_deltas"][k]["delta_auroc"] for t in tfs]
        lo = [vals[j] - r1[t]["paired_deltas"][k]["delta_auroc_ci95"][0] for j, t in enumerate(tfs)]
        hi = [r1[t]["paired_deltas"][k]["delta_auroc_ci95"][1] - vals[j] for j, t in enumerate(tfs)]
        ax.bar(x + (i - 1.5) * w2, vals, width=w2, label=lbl, color=col, alpha=0.9)
        ax.errorbar(x + (i - 1.5) * w2, vals, yerr=[lo, hi], fmt="none", ecolor="#1e293b", elinewidth=0.9, capsize=2)
    ax.axhline(0.0, color="#334155", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(tfs, fontsize=9)
    ax.set_ylabel("Paired ΔAUROC over Step B (95% CI)")
    ax.set_title("B. Incremental Signal Above Sequence + JASPAR PWM")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_baseline_ladder.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Panel A = GC->AT FoldX ddG_sym directional bias; Panel B = LOTO Task 2 Risk-Coverage
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)

    ax = axes[0]
    tfs_all = sorted(bias_res["per_tf"].keys())
    x = np.arange(len(tfs_all))
    w = 0.26
    raw_asym = [bias_res["per_tf"][t]["pbsnp_directional_asymmetry"]["ddG_sym"]["ref_minus_alt_acc"] for t in tfs_all]
    adj_asym = [bias_res["per_tf"][t]["pbsnp_directional_asymmetry"]["ddG_sym_gc_resid_diag"]["ref_minus_alt_acc"] for t in tfs_all]
    iptm_asym = [bias_res["per_tf"][t]["pbsnp_directional_asymmetry"]["delta_ipTM"]["ref_minus_alt_acc"] for t in tfs_all]
    ax.bar(x - w, raw_asym, width=w, label="FoldX ddG_sym (raw)", color="#ef4444", alpha=0.88)
    ax.bar(x, adj_asym, width=w, label="FoldX ddG_sym (GC-adj)", color="#f59e0b", alpha=0.88)
    ax.bar(x + w, iptm_asym, width=w, label="AF3 ΔipTM", color="#0284c7", alpha=0.88)
    ax.axhline(0.0, color="#334155", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(tfs_all, fontsize=9)
    ax.set_ylabel("Acc(Ref pref) − Acc(Alt pref) on pbSNPs")
    ax.set_title("A. Ref vs Alt Directional Accuracy Asymmetry")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    err = t2_pool_df["err_01"].to_numpy()
    curves = [
        ("Stacked confidence |p − 0.5|", np.abs(t2_pool_df["p_stack"].to_numpy() - 0.5), "#1d4ed8", "-"),
        ("AF3–FoldX agreement (1 − |pA − pF|)", 1.0 - np.abs(t2_pool_df["p_af3"].to_numpy() - t2_pool_df["p_fx"].to_numpy()), "#f59e0b", "--"),
        ("Hybrid (conf × agreement)", np.abs(t2_pool_df["p_stack"].to_numpy() - 0.5) * (1.0 - np.abs(t2_pool_df["p_af3"].to_numpy() - t2_pool_df["p_fx"].to_numpy())), "#10b981", "-."),
    ]
    cov_grid = np.linspace(0.1, 1.0, 91)
    for lbl, sc, col, ls in curves:
        order = np.argsort(-sc, kind="mergesort")
        r_sorted = err[order]
        cum_r = np.cumsum(r_sorted) / np.arange(1, len(r_sorted) + 1)
        covs = np.arange(1, len(r_sorted) + 1) / len(r_sorted)
        r_interp = np.interp(cov_grid, covs, cum_r)
        aurc = compute_aurc(err, sc)
        ax.plot(cov_grid, r_interp, label=f"{lbl} (AURC={aurc:.3f})", color=col, ls=ls, lw=2)
    ax.set_ylim(0.05, 0.315)
    ax.set_xlabel("Coverage (fraction of pbSNPs retained)")
    ax.set_ylabel("Selective 0–1 Directional Error Risk")
    ax.set_title("B. SNP-Disjoint LOTO Selective Abstention (Ref vs Alt)")
    ax.legend(fontsize=7.5, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="center right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_bias_and_abstention.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "features_table.csv")
    bias_res = run_ref_alt_bias_audit(df)
    loto_res, t2_pool_df = run_loto_abstention_and_intermed(df)

    out = {
        "ref_alt_bias_audit": bias_res,
        "loto_and_intermed": loto_res,
    }
    (RESULTS_DIR / "04_secondary_checks.json").write_text(json.dumps(out, indent=2))
    make_figures(bias_res, loto_res, t2_pool_df)

    print("=== CHECK 1: Non-pbSNP GC->AT DECOMPOSITION OF FoldX ddG_sym ===")
    print(json.dumps(bias_res["nonpb_gc_decomposition"], indent=2))

    print("\n=== CHECK 1B: Ref vs Alt DIRECTIONAL ASYMMETRY ON pbSNPs (Acc_Ref - Acc_Alt) ===")
    for tf, d in bias_res["per_tf"].items():
        da = d["pbsnp_directional_asymmetry"]
        print(
            f"  {tf:8s} | ddG_sym raw: Ref={da['ddG_sym']['acc_ref_pref']:.3f} Alt={da['ddG_sym']['acc_alt_pref']:.3f} (diff={da['ddG_sym']['ref_minus_alt_acc']:+.3f}) | "
            f"ddG_sym GC-adj: Ref={da['ddG_sym_gc_resid_diag']['acc_ref_pref']:.3f} Alt={da['ddG_sym_gc_resid_diag']['acc_alt_pref']:.3f} (diff={da['ddG_sym_gc_resid_diag']['ref_minus_alt_acc']:+.3f}) | "
            f"dIPTM: Ref={da['delta_ipTM']['acc_ref_pref']:.3f} Alt={da['delta_ipTM']['acc_alt_pref']:.3f} (diff={da['delta_ipTM']['ref_minus_alt_acc']:+.3f})"
        )

    print("\n=== CHECK 2A: SNP-DISJOINT LOTO POOLED SELECTIVE ABSTENTION (AURC) ===")
    for name in ("loto_pb_vs_nonpb", "loto_pref_direction"):
        p = loto_res[name]["pooled"]
        print(f"\n  [{name}] n={p['n_rows']} (uniq SNPs={p['n_unique_snps']}) | AUROC: AF3={p['auroc_af3']:.3f}, FoldX={p['auroc_foldx']:.3f}, Stack={p['auroc_stack']:.3f}")
        if "sign_agree_frac" in p:
            print(f"    Sign agreement={p['sign_agree_frac']:.3f} | err(agree)={p['err_when_agree']:.3f} vs err(disagree)={p['err_when_disagree']:.3f}")
        for rname in ("abstention_err01", "abstention_brier"):
            ab = p[rname]
            print(
                f"    {rname}: stack_conf={ab['aurc']['stack_conf']['point']:.4f} | "
                f"agree={ab['aurc']['af3_foldx_agree']['point']:.4f} (Δ={ab['delta_vs_stack_conf']['af3_foldx_agree']['delta_aurc']:+.4f}, CI={ab['delta_vs_stack_conf']['af3_foldx_agree']['ci95']}) | "
                f"hybrid={ab['aurc']['hybrid_conf_agree']['point']:.4f} (Δ={ab['delta_vs_stack_conf']['hybrid_conf_agree']['delta_aurc']:+.4f}, CI={ab['delta_vs_stack_conf']['hybrid_conf_agree']['ci95']})"
            )

    print("\n=== CHECK 2B: INTERMED COHORT (0.01 <= p <= 0.5) SUMMARY ===")
    print(json.dumps(loto_res["intermed_cohort"]["pooled"], indent=2))


if __name__ == "__main__":
    main()

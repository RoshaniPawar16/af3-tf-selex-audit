#!/usr/bin/env python3
"""
Evaluate incremental AUROC/AUPRC from sequence composition -> JASPAR PWM ->
AlphaFold 3 delta_ipTM and FoldX ddG, per TF and SNP-disjoint pooled across
all 6 TFs, using 1,000x paired SNP-clustered bootstrap CIs.

Evaluates both pbSNP vs Non-pbSNP and Ref vs Alt preference on pbSNPs, plus
strict replicate-concordant and alternate JASPAR motif sensitivity checks.

Writes:
  - results/03_baseline_ladder_results.json
  - results/03_baseline_ladder_table.csv
  - results/03_oof_predictions.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

N_BOOT = 1000
SEED = 42
ALPHAS_GRID = np.logspace(-2, 3, 9)


def get_step_a_compact_cols(df: pd.DataFrame, signed: bool) -> list[str]:
    if not signed:
        sub6 = [c for c in df.columns if c.startswith("sub6_")]
        dinuc = [c for c in df.columns if c.startswith("dinuc_mean_")]
        return [
            "gc_full_mean",
            "gc_win21_mean",
            "cpg_full_mean",
            "cpg_win21_mean",
            "abs_delta_cpg",
            "is_gc_change_abs",
            "is_transition",
        ] + sub6 + dinuc
    else:
        sub12 = [c for c in df.columns if c.startswith("sub12_")]
        dinuc_d = [c for c in df.columns if c.startswith("dinuc_diff_")]
        return [
            "is_gc_to_at_signed",
            "delta_cpg",
        ] + sub12 + dinuc_d


def build_feature_matrix(
    df_sub: pd.DataFrame,
    kmer_npz: dict[str, np.ndarray],
    orig_idx: np.ndarray,
    model_name: str,
    signed: bool,
    use_alt_motif: bool = False,
    ddg_gc_resid: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble feature matrix for a given ladder step (no leakage; ddg_gc_resid passed per fold)."""
    sfx = "_alt_motif" if use_alt_motif else ""
    step_a_cols = get_step_a_compact_cols(df_sub, signed=signed)
    X_a = df_sub[step_a_cols].to_numpy(dtype=np.float64)

    if model_name == "Step_A_compact":
        return X_a

    if model_name == "Step_A_kmer":
        if not signed:
            extra = np.hstack([
                kmer_npz["k1_mean"][orig_idx],
                kmer_npz["k3_mean"][orig_idx],
                kmer_npz["k4_mean"][orig_idx],
            ])
        else:
            extra = np.hstack([
                kmer_npz["k1_diff"][orig_idx],
                kmer_npz["k3_diff"][orig_idx],
                kmer_npz["k4_diff"][orig_idx],
            ])
        return np.hstack([X_a, extra.astype(np.float64)])

    if not signed:
        X_pwm = df_sub[[
            f"abs_delta_pwm{sfx}",
            f"top_pwm{sfx}",
            f"abs_delta_pwm_aligned{sfx}",
        ]].to_numpy(dtype=np.float64)
        X_iptm_delta = np.abs(df_sub[["delta_ipTM"]].to_numpy(dtype=np.float64))
        X_iptm_full = np.column_stack([
            np.abs(df_sub["delta_ipTM"].to_numpy(dtype=np.float64)),
            df_sub["top_ipTM"].to_numpy(dtype=np.float64),
        ])
        X_foldx_raw = np.column_stack([
            np.abs(df_sub["ddG_sym"].to_numpy(dtype=np.float64)),
            df_sub["ddG_maxipTM"].to_numpy(dtype=np.float64),
        ])
        ddg_r = np.abs(ddg_gc_resid) if ddg_gc_resid is not None else np.abs(df_sub["ddG_sym"].to_numpy(dtype=np.float64))
        X_foldx_full = np.column_stack([
            ddg_r,
            df_sub["ddG_maxipTM"].to_numpy(dtype=np.float64),
            np.abs(df_sub["delta_Interface"].to_numpy(dtype=np.float64)),
        ])
    else:
        X_pwm = df_sub[[
            f"delta_pwm{sfx}",
            f"delta_pwm_aligned{sfx}",
        ]].to_numpy(dtype=np.float64)
        X_iptm_delta = df_sub[["delta_ipTM"]].to_numpy(dtype=np.float64)
        X_iptm_full = X_iptm_delta
        X_foldx_raw = df_sub[["ddG_sym"]].to_numpy(dtype=np.float64)
        ddg_r = ddg_gc_resid if ddg_gc_resid is not None else df_sub["ddG_sym"].to_numpy(dtype=np.float64)
        X_foldx_full = np.column_stack([
            ddg_r,
            df_sub["delta_Interface"].to_numpy(dtype=np.float64),
        ])

    if model_name == "Step_B0_pwm_only":
        return X_pwm
    if model_name == "Step_B":
        return np.hstack([X_a, X_pwm])
    if model_name == "Step_C_iptm":
        return np.hstack([X_a, X_pwm, X_iptm_delta])
    if model_name == "Step_C_iptm_full":
        return np.hstack([X_a, X_pwm, X_iptm_full])
    if model_name == "Step_C_foldx_raw":
        return np.hstack([X_a, X_pwm, X_foldx_raw])
    if model_name == "Step_C_foldx_full":
        return np.hstack([X_a, X_pwm, X_foldx_full])
    if model_name == "Step_C_both":
        return np.hstack([X_a, X_pwm, X_iptm_full, X_foldx_full])
    # Also test incremental additions directly on top of Step_B0_pwm_only (no Step A variance)
    if model_name == "Step_B0_plus_iptm":
        return np.hstack([X_pwm, X_iptm_delta])
    if model_name == "Step_B0_plus_iptm_full":
        return np.hstack([X_pwm, X_iptm_full])
    if model_name == "Step_B0_plus_foldx":
        return np.hstack([X_pwm, X_foldx_full])
    if model_name == "Step_B0_plus_both":
        return np.hstack([X_pwm, X_iptm_full, X_foldx_full])

    raise ValueError(f"Unknown model_name: {model_name}")


def fit_oof_predictions(
    df_sub: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    kmer_npz: dict[str, np.ndarray],
    orig_idx: np.ndarray,
    model_names: list[str],
    signed: bool,
    use_alt_motif: bool = False,
    n_splits: int = 5,
    is_pooled: bool = False,
) -> dict[str, np.ndarray]:
    """Strictly leak-free OOF probabilities using Stratified(Group)KFold."""
    if is_pooled:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        folds = list(splitter.split(df_sub, y, groups=groups))
    else:
        # Within a single TF every row has a unique global_snp_id
        assert len(np.unique(groups)) == len(groups), "Duplicate SNP inside single-TF cohort!"
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        folds = list(splitter.split(df_sub, y))

    # Precompute 12-way substitution class for fold-internal GC-residualization of ddG_sym
    sub_class = (df_sub["ref"] + "->" + df_sub["alt"]).to_numpy()
    raw_ddg = df_sub["ddG_sym"].to_numpy(dtype=np.float64)

    oof: dict[str, np.ndarray] = {m: np.zeros(len(df_sub), dtype=np.float64) for m in model_names}

    for tr_idx, va_idx in folds:
        # Fit substitution-class mean ddG_sym strictly on training fold
        class_means: dict[str, float] = {}
        global_mean = float(raw_ddg[tr_idx].mean())
        for sc in np.unique(sub_class[tr_idx]):
            class_means[sc] = float(raw_ddg[tr_idx][sub_class[tr_idx] == sc].mean())
        ddg_resid_all = np.array(
            [raw_ddg[i] - class_means.get(sub_class[i], global_mean) for i in range(len(df_sub))],
            dtype=np.float64,
        )

        # Optional TF one-hot indicators when pooled across all 6 TFs
        if is_pooled:
            tf_dummies = pd.get_dummies(df_sub["TF"], drop_first=True, dtype=np.float64).to_numpy()
        else:
            tf_dummies = None

        for m in model_names:
            X_all = build_feature_matrix(
                df_sub=df_sub,
                kmer_npz=kmer_npz,
                orig_idx=orig_idx,
                model_name=m,
                signed=signed,
                use_alt_motif=use_alt_motif,
                ddg_gc_resid=ddg_resid_all,
            )
            if tf_dummies is not None:
                X_all = np.hstack([X_all, tf_dummies])

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_all[tr_idx])
            X_va = scaler.transform(X_all[va_idx])

            clf = LogisticRegressionCV(
                alphas=ALPHAS_GRID,
                cv=5,
                scoring="roc_auc",
                l1_ratios=(0.0,),
                solver="lbfgs",
                max_iter=2000,
                n_jobs=-1,
                random_state=SEED,
            )
            clf.fit(X_tr, y[tr_idx])
            oof[m][va_idx] = clf.predict_proba(X_va)[:, 1]

    return oof


def clustered_bootstrap_eval(
    y: np.ndarray,
    groups: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    baseline_pairs: list[tuple[str, str]],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """
    Paired SNP-disjoint clustered bootstrap over unique global_snp_id clusters.
    Returns exact point estimates + 95% percentile CIs for AUROC/AUPRC of each model
    and paired delta AUROC/AUPRC + two-sided bootstrap p-value for each (cand, base) pair.
    """
    rng = np.random.default_rng(seed)
    uniq_clusters, inv = np.unique(groups, return_inverse=True)
    # Map each cluster index to row indices
    cluster_to_rows: list[np.ndarray] = [np.where(inv == c)[0] for c in range(len(uniq_clusters))]
    n_clusters = len(uniq_clusters)

    models = list(preds_dict.keys())
    pt_auroc = {m: float(roc_auc_score(y, preds_dict[m])) for m in models}
    pt_auprc = {m: float(average_precision_score(y, preds_dict[m])) for m in models}

    boot_auroc = {m: np.empty(n_boot, dtype=np.float64) for m in models}
    boot_auprc = {m: np.empty(n_boot, dtype=np.float64) for m in models}

    # Fast index path when 1 row per cluster (single-TF case)
    one_to_one = (n_clusters == len(y))

    b = 0
    attempts = 0
    while b < n_boot:
        attempts += 1
        sampled_c = rng.integers(0, n_clusters, size=n_clusters)
        if one_to_one:
            idx = sampled_c
        else:
            idx = np.concatenate([cluster_to_rows[c] for c in sampled_c])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for m in models:
            pb = preds_dict[m][idx]
            boot_auroc[m][b] = roc_auc_score(yb, pb)
            boot_auprc[m][b] = average_precision_score(yb, pb)
        b += 1

    model_stats = {}
    for m in models:
        model_stats[m] = {
            "auroc": round(pt_auroc[m], 4),
            "auroc_ci95": [
                round(float(np.percentile(boot_auroc[m], 2.5)), 4),
                round(float(np.percentile(boot_auroc[m], 97.5)), 4),
            ],
            "auprc": round(pt_auprc[m], 4),
            "auprc_ci95": [
                round(float(np.percentile(boot_auprc[m], 2.5)), 4),
                round(float(np.percentile(boot_auprc[m], 97.5)), 4),
            ],
        }

    deltas = {}
    for cand, base in baseline_pairs:
        d_auc_pt = pt_auroc[cand] - pt_auroc[base]
        d_prc_pt = pt_auprc[cand] - pt_auprc[base]
        d_auc_b = boot_auroc[cand] - boot_auroc[base]
        d_prc_b = boot_auprc[cand] - boot_auprc[base]

        # Two-sided bootstrap p-value testing H0: delta = 0
        p_auc = float(2.0 * min(np.mean(d_auc_b <= 0), np.mean(d_auc_b >= 0)))
        p_auc = max(p_auc, 1.0 / (n_boot + 1))
        p_prc = float(2.0 * min(np.mean(d_prc_b <= 0), np.mean(d_prc_b >= 0)))
        p_prc = max(p_prc, 1.0 / (n_boot + 1))

        key = f"{cand}__minus__{base}"
        deltas[key] = {
            "delta_auroc": round(d_auc_pt, 4),
            "delta_auroc_ci95": [
                round(float(np.percentile(d_auc_b, 2.5)), 4),
                round(float(np.percentile(d_auc_b, 97.5)), 4),
            ],
            "p_auroc": round(p_auc, 4),
            "delta_auprc": round(d_prc_pt, 4),
            "delta_auprc_ci95": [
                round(float(np.percentile(d_prc_b, 2.5)), 4),
                round(float(np.percentile(d_prc_b, 97.5)), 4),
            ],
            "p_auprc": round(p_prc, 4),
        }

    return {
        "n_rows": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "n_unique_snp_clusters": int(n_clusters),
        "n_boot": n_boot,
        "models": model_stats,
        "paired_deltas": deltas,
    }


def run_task(
    df: pd.DataFrame,
    kmer_npz: dict[str, np.ndarray],
    task: str,
    concordant_only: bool = False,
    use_alt_motif: bool = False,
    tfs_subset: list[str] | None = None,
    include_pooled: bool = True,
    include_kmer: bool = True,
) -> tuple[dict, list[dict], list[pd.DataFrame]]:
    signed = (task == "pref_direction")
    if not signed:
        models = [
            "Step_A_compact",
        ] + (["Step_A_kmer"] if include_kmer else []) + [
            "Step_B0_pwm_only",
            "Step_B",
            "Step_C_iptm",
            "Step_C_iptm_full",
            "Step_C_foldx_raw",
            "Step_C_foldx_full",
            "Step_C_both",
            "Step_B0_plus_iptm",
            "Step_B0_plus_iptm_full",
            "Step_B0_plus_foldx",
            "Step_B0_plus_both",
        ]
        delta_pairs = [
            ("Step_B", "Step_A_compact"),
            ("Step_C_iptm", "Step_B"),
            ("Step_C_iptm_full", "Step_B"),
            ("Step_C_foldx_raw", "Step_B"),
            ("Step_C_foldx_full", "Step_B"),
            ("Step_C_both", "Step_B"),
            ("Step_B0_plus_iptm", "Step_B0_pwm_only"),
            ("Step_B0_plus_iptm_full", "Step_B0_pwm_only"),
            ("Step_B0_plus_foldx", "Step_B0_pwm_only"),
            ("Step_B0_plus_both", "Step_B0_pwm_only"),
        ]
        base_mask = df["clean_type"].isin(["pbSNPs", "Non-pbSNPs"])
    else:
        models = [
            "Step_A_compact",
        ] + (["Step_A_kmer"] if include_kmer else []) + [
            "Step_B0_pwm_only",
            "Step_B",
            "Step_C_iptm",
            "Step_C_foldx_raw",
            "Step_C_foldx_full",
            "Step_C_both",
            "Step_B0_plus_iptm",
            "Step_B0_plus_foldx",
            "Step_B0_plus_both",
        ]
        delta_pairs = [
            ("Step_B", "Step_A_compact"),
            ("Step_C_iptm", "Step_B"),
            ("Step_C_foldx_raw", "Step_B"),
            ("Step_C_foldx_full", "Step_B"),
            ("Step_C_both", "Step_B"),
            ("Step_B0_plus_iptm", "Step_B0_pwm_only"),
            ("Step_B0_plus_foldx", "Step_B0_pwm_only"),
            ("Step_B0_plus_both", "Step_B0_pwm_only"),
        ]
        base_mask = df["clean_pref"].isin(["Ref preference", "Alt preference"])

    if concordant_only:
        base_mask = base_mask & df["is_concordant"]

    results = {}
    flat_rows = []
    oof_dfs = []

    tfs = tfs_subset if tfs_subset is not None else sorted(df["TF"].unique().tolist())
    cohorts = [(tf, False) for tf in tfs] + ([("POOLED_ALL_6_TFS", True)] if include_pooled else [])

    for cohort_name, is_pooled in cohorts:
        if is_pooled:
            m_cohort = base_mask
        else:
            m_cohort = base_mask & (df["TF"] == cohort_name)
        orig_idx = np.where(m_cohort.to_numpy())[0]
        sub = df.iloc[orig_idx].reset_index(drop=True)
        if not signed:
            y = (sub["clean_type"] == "pbSNPs").astype(int).to_numpy()
        else:
            y = (sub["clean_pref"] == "Ref preference").astype(int).to_numpy()
        groups = sub["global_snp_id"].to_numpy()

        oof = fit_oof_predictions(
            df_sub=sub,
            y=y,
            groups=groups,
            kmer_npz=kmer_npz,
            orig_idx=orig_idx,
            model_names=models,
            signed=signed,
            use_alt_motif=use_alt_motif,
            n_splits=5,
            is_pooled=is_pooled,
        )
        ev = clustered_bootstrap_eval(
            y=y,
            groups=groups,
            preds_dict=oof,
            baseline_pairs=delta_pairs,
            n_boot=N_BOOT,
            seed=SEED,
        )
        results[cohort_name] = ev

        for m, st in ev["models"].items():
            flat_rows.append({
                "task": task,
                "cohort": cohort_name,
                "concordant_only": concordant_only,
                "alt_motif": use_alt_motif,
                "n_rows": ev["n_rows"],
                "n_pos": ev["n_pos"],
                "n_clusters": ev["n_unique_snp_clusters"],
                "model": m,
                "auroc": st["auroc"],
                "auroc_lo": st["auroc_ci95"][0],
                "auroc_hi": st["auroc_ci95"][1],
                "auprc": st["auprc"],
                "auprc_lo": st["auprc_ci95"][0],
                "auprc_hi": st["auprc_ci95"][1],
            })

        if not is_pooled and not concordant_only and not use_alt_motif:
            odf = sub[["TF", "global_snp_id", "clean_type", "clean_pref", "PBS_best", "pval_min"]].copy()
            odf["task"] = task
            odf["y"] = y
            for m in models:
                odf[f"pred_{m}"] = oof[m]
            oof_dfs.append(odf)

    return results, flat_rows, oof_dfs


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "features_table.csv")
    kmer_npz = dict(np.load(PROCESSED_DIR / "kmer_1to4_win21.npz"))

    all_results: dict = {}
    all_rows: list[dict] = []
    all_oofs: list[pd.DataFrame] = []

    print("Running Primary Task 1: pbSNP vs Non-pbSNP...")
    r1, rows1, oofs1 = run_task(df, kmer_npz, task="pb_vs_nonpb", concordant_only=False, use_alt_motif=False)
    all_results["primary_pb_vs_nonpb"] = r1
    all_rows.extend(rows1)
    all_oofs.extend(oofs1)

    print("Running Primary Task 2: Ref vs Alt preference on pbSNPs...")
    r2, rows2, oofs2 = run_task(df, kmer_npz, task="pref_direction", concordant_only=False, use_alt_motif=False)
    all_results["primary_pref_direction"] = r2
    all_rows.extend(rows2)
    all_oofs.extend(oofs2)

    print("Running Sensitivity 1: Replicate-concordant pbSNP vs Non-pbSNP...")
    r1c, rows1c, _ = run_task(
        df, kmer_npz, task="pb_vs_nonpb", concordant_only=True, use_alt_motif=False, include_kmer=False
    )
    all_results["sensitivity_concordant_pb_vs_nonpb"] = r1c
    all_rows.extend(rows1c)

    print("Running Sensitivity 2: Alt JASPAR versions (SF-1 MA1540.2, PAX5 MA0014.3, MEIS2 MA1640.2)...")
    r1a, rows1a, _ = run_task(
        df,
        kmer_npz,
        task="pb_vs_nonpb",
        concordant_only=False,
        use_alt_motif=True,
        tfs_subset=["SF-1", "PAX5_DBD", "MEIS2"],
        include_pooled=False,
        include_kmer=False,
    )
    all_results["sensitivity_alt_motif_pb_vs_nonpb"] = r1a
    all_rows.extend(rows1a)

    (RESULTS_DIR / "03_baseline_ladder_results.json").write_text(json.dumps(all_results, indent=2))
    pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "03_baseline_ladder_table.csv", index=False)
    pd.concat(all_oofs, ignore_index=True).to_csv(RESULTS_DIR / "03_oof_predictions.csv", index=False)

    # Print crisp executive summary to stdout
    print("\n=== PRIMARY TASK 1: pbSNP vs Non-pbSNP (AUROC [95% clustered boot CI]) ===")
    for cohort, ev in r1.items():
        ms = ev["models"]
        ds = ev["paired_deltas"]
        print(
            f"{cohort:16s} (n={ev['n_rows']:5d}, pos={ev['n_pos']:4d}) | "
            f"A={ms['Step_A_compact']['auroc']:.3f} | B0(PWM)={ms['Step_B0_pwm_only']['auroc']:.3f} | "
            f"B(A+PWM)={ms['Step_B']['auroc']:.3f} | "
            f"+dIPTM={ds['Step_C_iptm__minus__Step_B']['delta_auroc']:+.3f} {ds['Step_C_iptm__minus__Step_B']['delta_auroc_ci95']} | "
            f"+IPTMfull={ds['Step_C_iptm_full__minus__Step_B']['delta_auroc']:+.3f} {ds['Step_C_iptm_full__minus__Step_B']['delta_auroc_ci95']} | "
            f"+FoldX={ds['Step_C_foldx_full__minus__Step_B']['delta_auroc']:+.3f} {ds['Step_C_foldx_full__minus__Step_B']['delta_auroc_ci95']} | "
            f"+Both={ds['Step_C_both__minus__Step_B']['delta_auroc']:+.3f} {ds['Step_C_both__minus__Step_B']['delta_auroc_ci95']}"
        )

    print("\n=== PRIMARY TASK 1: INCREMENT OVER PWM-ONLY (Step B0) (AUROC / AUPRC) ===")
    for cohort, ev in r1.items():
        ms = ev["models"]
        ds = ev["paired_deltas"]
        print(
            f"{cohort:16s} | B0={ms['Step_B0_pwm_only']['auroc']:.3f}/{ms['Step_B0_pwm_only']['auprc']:.3f} | "
            f"+dIPTM: dAUC={ds['Step_B0_plus_iptm__minus__Step_B0_pwm_only']['delta_auroc']:+.3f} {ds['Step_B0_plus_iptm__minus__Step_B0_pwm_only']['delta_auroc_ci95']} "
            f"dPRC={ds['Step_B0_plus_iptm__minus__Step_B0_pwm_only']['delta_auprc']:+.3f} | "
            f"+FoldX: dAUC={ds['Step_B0_plus_foldx__minus__Step_B0_pwm_only']['delta_auroc']:+.3f} {ds['Step_B0_plus_foldx__minus__Step_B0_pwm_only']['delta_auroc_ci95']} "
            f"dPRC={ds['Step_B0_plus_foldx__minus__Step_B0_pwm_only']['delta_auprc']:+.3f} | "
            f"+Both: dAUC={ds['Step_B0_plus_both__minus__Step_B0_pwm_only']['delta_auroc']:+.3f} {ds['Step_B0_plus_both__minus__Step_B0_pwm_only']['delta_auroc_ci95']} "
            f"dPRC={ds['Step_B0_plus_both__minus__Step_B0_pwm_only']['delta_auprc']:+.3f}"
        )

    print("\n=== PRIMARY TASK 2: Ref vs Alt Preference on pbSNPs (AUROC [95% CI]) ===")
    for cohort, ev in r2.items():
        ms = ev["models"]
        ds = ev["paired_deltas"]
        print(
            f"{cohort:16s} (n={ev['n_rows']:4d}) | "
            f"A={ms['Step_A_compact']['auroc']:.3f} | B0(PWM)={ms['Step_B0_pwm_only']['auroc']:.3f} | "
            f"B(A+PWM)={ms['Step_B']['auroc']:.3f} | "
            f"+dIPTM(vs B0)={ds['Step_B0_plus_iptm__minus__Step_B0_pwm_only']['delta_auroc']:+.3f} {ds['Step_B0_plus_iptm__minus__Step_B0_pwm_only']['delta_auroc_ci95']} | "
            f"+FoldX(vs B0)={ds['Step_B0_plus_foldx__minus__Step_B0_pwm_only']['delta_auroc']:+.3f} {ds['Step_B0_plus_foldx__minus__Step_B0_pwm_only']['delta_auroc_ci95']} | "
            f"+Both(vs B0)={ds['Step_B0_plus_both__minus__Step_B0_pwm_only']['delta_auroc']:+.3f} {ds['Step_B0_plus_both__minus__Step_B0_pwm_only']['delta_auroc_ci95']}"
        )


if __name__ == "__main__":
    main()

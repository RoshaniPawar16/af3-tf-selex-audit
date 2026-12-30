#!/usr/bin/env python3
"""
Compute local sequence composition (GC, CpG, substitution class, 1-4-mers)
and strand-aware JASPAR log-odds PWM scores overlapping the SNP at index 20.

Writes:
  - data/processed/features_table.csv
  - data/processed/kmer_1to4_win21.npz
  - results/02_pwm_sanity_summary.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

BASES = ("A", "C", "G", "T")
BASE_TO_IDX = {b: i for i, b in enumerate(BASES)}
COMP_IDX = np.array([3, 2, 1, 0], dtype=np.int8)  # A<->T, C<->G

DINUCS = ["".join(p) for p in itertools.product(BASES, repeat=2)]

SUBS_12 = [f"{a}->{b}" for a in BASES for b in BASES if a != b]
SUBS_6 = sorted({"".join(sorted((a, b))) for a in BASES for b in BASES if a != b})


def pfm_to_log_odds(pfm: dict[str, list[float]], pseudocount: float = 0.8) -> np.ndarray:
    """Convert JASPAR PFM dict to (4, L) log2-odds matrix (uniform bg=0.25)."""
    mat = np.array([pfm[b] for b in BASES], dtype=np.float64)  # (4, L)
    col_sums = mat.sum(axis=0, keepdims=True)
    probs = (mat + pseudocount / 4.0) / (col_sums + pseudocount)
    return np.log2(probs / 0.25)


def revcomp_pwm(w: np.ndarray) -> np.ndarray:
    """Reverse complement of a (4, L) PWM matrix."""
    return w[COMP_IDX, ::-1]


def seqs_to_int(seqs: list[str]) -> np.ndarray:
    """Encode N equal-length ACGT strings into (N, L) int8 array."""
    arr = np.empty((len(seqs), len(seqs[0])), dtype=np.int8)
    for i, s in enumerate(seqs):
        arr[i] = [BASE_TO_IDX[ch] for ch in s]
    return arr


def score_pwm_overlapping_snp(
    ref_int: np.ndarray,
    alt_int: np.ndarray,
    w_fwd: np.ndarray,
    snp_pos: int = 20,
) -> dict[str, np.ndarray]:
    """
    Scan both strands across all motif-length-L windows overlapping snp_pos.
    Returns pwm_ref_max, pwm_alt_max, delta_pwm, abs_delta_pwm, top_pwm,
    and same-window delta_pwm_aligned (at the argmax window/strand of top_pwm).
    """
    n, seq_len = ref_int.shape
    L = w_fwd.shape[1]
    w_rev = revcomp_pwm(w_fwd)

    start_min = max(0, snp_pos - L + 1)
    start_max = min(seq_len - L, snp_pos)
    starts = list(range(start_min, start_max + 1))
    n_pos = len(starts)
    pos_idx = np.arange(L)

    # Shape: (N, 2 * n_pos)
    ref_scores = np.empty((n, 2 * n_pos), dtype=np.float64)
    alt_scores = np.empty((n, 2 * n_pos), dtype=np.float64)

    for k, st in enumerate(starts):
        r_win = ref_int[:, st : st + L]
        a_win = alt_int[:, st : st + L]
        ref_scores[:, k] = w_fwd[r_win, pos_idx].sum(axis=1)
        alt_scores[:, k] = w_fwd[a_win, pos_idx].sum(axis=1)
        ref_scores[:, n_pos + k] = w_rev[r_win, pos_idx].sum(axis=1)
        alt_scores[:, n_pos + k] = w_rev[a_win, pos_idx].sum(axis=1)

    pwm_ref_max = ref_scores.max(axis=1)
    pwm_alt_max = alt_scores.max(axis=1)
    delta_pwm = pwm_ref_max - pwm_alt_max
    abs_delta_pwm = np.abs(delta_pwm)
    top_pwm = np.maximum(pwm_ref_max, pwm_alt_max)

    # Same-window aligned delta at the single best (window, strand) across ref/alt
    best_both = np.maximum(ref_scores, alt_scores)
    best_idx = best_both.argmax(axis=1)
    rows = np.arange(n)
    delta_pwm_aligned = ref_scores[rows, best_idx] - alt_scores[rows, best_idx]

    return {
        "pwm_ref_max": pwm_ref_max,
        "pwm_alt_max": pwm_alt_max,
        "delta_pwm": delta_pwm,
        "abs_delta_pwm": abs_delta_pwm,
        "top_pwm": top_pwm,
        "delta_pwm_aligned": delta_pwm_aligned,
        "abs_delta_pwm_aligned": np.abs(delta_pwm_aligned),
    }


def kmer_counts_matrix(seq_int: np.ndarray, k: int) -> np.ndarray:
    """Fast vectorized k-mer frequency matrix of shape (N, 4^k) for int8 ACGT array."""
    n, L = seq_int.shape
    n_win = L - k + 1
    powers = (4 ** np.arange(k - 1, -1, -1, dtype=np.int32))
    # Build (N, n_win) base-4 codes
    codes = np.zeros((n, n_win), dtype=np.int32)
    for j in range(k):
        codes += seq_int[:, j : j + n_win].astype(np.int32) * powers[j]
    out = np.zeros((n, 4**k), dtype=np.float32)
    row_idx = np.repeat(np.arange(n), n_win)
    np.add.at(out, (row_idx, codes.ravel()), 1.0 / n_win)
    return out


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "clean_tf_snp_pairs.csv")
    jaspar = json.loads((PROCESSED_DIR / "jaspar_pfms.json").read_text())

    ref_int = seqs_to_int(df["ref_seq"].tolist())
    alt_int = seqs_to_int(df["alt_seq"].tolist())

    # 1. Step A: Local sequence composition & substitution features
    # Full 40 bp and local 21 bp window centered at SNP index 20: [10:31]
    ref_win21 = ref_int[:, 10:31]
    alt_win21 = alt_int[:, 10:31]

    def gc_frac(arr: np.ndarray) -> np.ndarray:
        return ((arr == 1) | (arr == 2)).mean(axis=1)

    def cpg_count(arr: np.ndarray) -> np.ndarray:
        return ((arr[:, :-1] == 1) & (arr[:, 1:] == 2)).sum(axis=1).astype(np.float64)

    ref_is_gc = df["ref"].isin(["G", "C"]).astype(int).to_numpy()
    alt_is_gc = df["alt"].isin(["G", "C"]).astype(int).to_numpy()

    feat = pd.DataFrame(index=df.index)
    feat["gc_full_mean"] = 0.5 * (gc_frac(ref_int) + gc_frac(alt_int))
    feat["gc_win21_mean"] = 0.5 * (gc_frac(ref_win21) + gc_frac(alt_win21))
    feat["cpg_full_mean"] = 0.5 * (cpg_count(ref_int) + cpg_count(alt_int))
    feat["cpg_win21_mean"] = 0.5 * (cpg_count(ref_win21) + cpg_count(alt_win21))
    feat["delta_cpg"] = cpg_count(ref_win21) - cpg_count(alt_win21)
    feat["abs_delta_cpg"] = np.abs(feat["delta_cpg"])
    feat["is_gc_to_at_signed"] = ref_is_gc - alt_is_gc  # +1: GC->AT, -1: AT->GC, 0: neutral
    feat["is_gc_change_abs"] = np.abs(feat["is_gc_to_at_signed"])

    sub_str = df["ref"] + "->" + df["alt"]
    feat["is_transition"] = sub_str.isin(["A->G", "G->A", "C->T", "T->C"]).astype(int)

    for s12 in SUBS_12:
        feat[f"sub12_{s12}"] = (sub_str == s12).astype(np.float32)

    sub6_str = ["".join(sorted((r, a))) for r, a in zip(df["ref"], df["alt"])]
    sub6_series = pd.Series(sub6_str, index=df.index)
    for s6 in SUBS_6:
        feat[f"sub6_{s6}"] = (sub6_series == s6).astype(np.float32)

    # 1-4-mer frequencies on local 21-bp window (symmetric mean & signed delta)
    k1_ref, k1_alt = kmer_counts_matrix(ref_win21, 1), kmer_counts_matrix(alt_win21, 1)
    k2_ref, k2_alt = kmer_counts_matrix(ref_win21, 2), kmer_counts_matrix(alt_win21, 2)
    k3_ref, k3_alt = kmer_counts_matrix(ref_win21, 3), kmer_counts_matrix(alt_win21, 3)
    k4_ref, k4_alt = kmer_counts_matrix(ref_win21, 4), kmer_counts_matrix(alt_win21, 4)

    k2_mean = 0.5 * (k2_ref + k2_alt)
    k2_diff = k2_ref - k2_alt
    for i, dn in enumerate(DINUCS):
        feat[f"dinuc_mean_{dn}"] = k2_mean[:, i]
        feat[f"dinuc_diff_{dn}"] = k2_diff[:, i]

    # Save higher-order k-mers in compact npz so CSV stays crisp & fast
    np.savez_compressed(
        PROCESSED_DIR / "kmer_1to4_win21.npz",
        k1_mean=0.5 * (k1_ref + k1_alt),
        k1_diff=k1_ref - k1_alt,
        k2_mean=k2_mean,
        k2_diff=k2_diff,
        k3_mean=0.5 * (k3_ref + k3_alt),
        k3_diff=k3_ref - k3_alt,
        k4_mean=0.5 * (k4_ref + k4_alt),
        k4_diff=k4_ref - k4_alt,
    )

    # 2. Step B: Official JASPAR PWM scores (primary + alt sensitivity matrices)
    pwm_cols = [
        "pwm_ref_max",
        "pwm_alt_max",
        "delta_pwm",
        "abs_delta_pwm",
        "top_pwm",
        "delta_pwm_aligned",
        "abs_delta_pwm_aligned",
    ]
    for c in pwm_cols:
        feat[c] = np.nan
        feat[f"{c}_alt_motif"] = np.nan

    sanity = {}
    for tf, cfg in jaspar["by_tf"].items():
        idx = df.index[df["TF"] == tf].to_numpy()
        mid_pri = cfg["primary"]
        w_pri = pfm_to_log_odds(jaspar["matrices"][mid_pri]["pfm"])
        res_pri = score_pwm_overlapping_snp(ref_int[idx], alt_int[idx], w_pri, snp_pos=20)
        for c, vals in res_pri.items():
            feat.loc[idx, c] = vals

        # Optional alternative JASPAR version/motif for sensitivity check
        alt_info = {}
        if cfg["alt"]:
            mid_alt = cfg["alt"][0]
            w_alt = pfm_to_log_odds(jaspar["matrices"][mid_alt]["pfm"])
            res_alt = score_pwm_overlapping_snp(ref_int[idx], alt_int[idx], w_alt, snp_pos=20)
            for c, vals in res_alt.items():
                feat.loc[idx, f"{c}_alt_motif"] = vals
        else:
            mid_alt = None
            for c, vals in res_pri.items():
                feat.loc[idx, f"{c}_alt_motif"] = vals

        # Quick univariate sanity AUROCs on pbSNP vs Non-pbSNP & Ref vs Alt
        sub_df = df.loc[idx]
        m_bin = sub_df["clean_type"].isin(["pbSNPs", "Non-pbSNPs"]).to_numpy()
        y_bin = (sub_df.loc[m_bin, "clean_type"] == "pbSNPs").astype(int).to_numpy()

        m_dir = sub_df["clean_pref"].isin(["Ref preference", "Alt preference"]).to_numpy()
        y_dir = (sub_df.loc[m_dir, "clean_pref"] == "Ref preference").astype(int).to_numpy()

        def uni_stats(scores_bin: np.ndarray, scores_dir: np.ndarray) -> dict:
            return {
                "pb_vs_nonpb_auroc": round(float(roc_auc_score(y_bin, scores_bin)), 4),
                "pb_vs_nonpb_auprc": round(float(average_precision_score(y_bin, scores_bin)), 4),
                "ref_vs_alt_auroc": round(float(roc_auc_score(y_dir, scores_dir)), 4),
            }

        entry = {
            "primary_motif": mid_pri,
            "alt_motif": mid_alt,
            "univariate_primary_pwm_delta": uni_stats(
                feat.loc[idx, "abs_delta_pwm"].to_numpy()[m_bin],
                feat.loc[idx, "delta_pwm"].to_numpy()[m_dir],
            ),
            "univariate_primary_pwm_top": {
                "pb_vs_nonpb_auroc": round(
                    float(roc_auc_score(y_bin, feat.loc[idx, "top_pwm"].to_numpy()[m_bin])), 4
                ),
            },
            "univariate_delta_ipTM": uni_stats(
                np.abs(sub_df["delta_ipTM"].to_numpy()[m_bin]),
                sub_df["delta_ipTM"].to_numpy()[m_dir],
            ),
            "univariate_top_ipTM": {
                "pb_vs_nonpb_auroc": round(
                    float(roc_auc_score(y_bin, sub_df["top_ipTM"].to_numpy()[m_bin])), 4
                ),
            },
            "univariate_ddG_sym": uni_stats(
                np.abs(sub_df["ddG_sym"].to_numpy()[m_bin]),
                sub_df["ddG_sym"].to_numpy()[m_dir],
            ),
            "univariate_ddG_maxipTM": {
                "pb_vs_nonpb_auroc": round(
                    float(roc_auc_score(y_bin, sub_df["ddG_maxipTM"].to_numpy()[m_bin])), 4
                ),
                "pb_vs_nonpb_auprc": round(
                    float(average_precision_score(y_bin, sub_df["ddG_maxipTM"].to_numpy()[m_bin])), 4
                ),
            },
            "univariate_delta_Interface": uni_stats(
                np.abs(sub_df["delta_Interface"].to_numpy()[m_bin]),
                sub_df["delta_Interface"].to_numpy()[m_dir],
            ),
        }
        if mid_alt is not None:
            entry["univariate_alt_pwm_delta"] = uni_stats(
                feat.loc[idx, "abs_delta_pwm_alt_motif"].to_numpy()[m_bin],
                feat.loc[idx, "delta_pwm_alt_motif"].to_numpy()[m_dir],
            )
        sanity[tf] = entry

    merged = pd.concat([df, feat], axis=1)
    merged.to_csv(PROCESSED_DIR / "features_table.csv", index=False)
    (RESULTS_DIR / "02_pwm_sanity_summary.json").write_text(json.dumps(sanity, indent=2))
    print(json.dumps(sanity, indent=2))


if __name__ == "__main__":
    main()

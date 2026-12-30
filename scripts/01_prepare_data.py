#!/usr/bin/env python3
"""
Clean Sequences_scores_metrics.csv, deduplicate SELEX replicates per
(TF, ref_seq, alt_seq), assign global SNP cluster IDs across all 6 TFs,
and cache official JASPAR CORE vertebrate PFMs.

Writes:
  - data/processed/clean_tf_snp_pairs.csv
  - data/processed/jaspar_pfms.json
  - results/01_data_audit_summary.json
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Sequences_scores_metrics.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

# Official JASPAR CORE vertebrate motifs for the 6 TFs in NAR 2026.
# Note: SF-1 is HGNC gene NR5A1; PAX5_DBD is PAX5; MEIS2 has two CORE entries
# (MA0774.1 and MA1640.2), so we fetch both and evaluate sensitivity in Step 2/3.
JASPAR_MAP = {
    "SPIB": {"primary": "MA0081.3", "alt": []},
    "ELK3": {"primary": "MA0759.3", "alt": []},
    "ETV4": {"primary": "MA0764.4", "alt": []},
    "SF-1": {"primary": "MA1540.3", "alt": ["MA1540.2"]},
    "PAX5_DBD": {"primary": "MA0014.4", "alt": ["MA0014.3"]},
    "MEIS2": {"primary": "MA0774.1", "alt": ["MA1640.2"]},
}

METRIC_COLS = [
    "Ref_ipTM",
    "Alt_ipTM",
    "ddG_sym",
    "delta_Interface",
    "delta_ipTM",
    "ddG_maxipTM",
    "DNA_SASA_cor",
    "top_ipTM",
    "Mean_ipSAE_alt_10",
    "Mean_ipSAE_alt_15",
    "Mean_ipSAE_ref_10",
    "Mean_ipSAE_ref_15",
    "TFDNA_ipSAE_alt_10",
    "TFDNA_ipSAE_alt_15",
    "TFDNA_ipSAE_ref_10",
    "TFDNA_ipSAE_ref_15",
    "max_TFDNA_ipSAE_10",
    "max_TFDNA_ipSAE_15",
    "max_Mean_ipSAE_10",
    "max_Mean_ipSAE_15",
]


def revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_jaspar_matrix(matrix_id: str) -> dict:
    url = f"https://jaspar.elixir.no/api/v1/matrix/{matrix_id}/?format=json"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "af3-tf-selex-audit/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pfm = data["pfm"]
    # Validate A, C, G, T arrays have equal length
    lengths = {len(pfm[b]) for b in ("A", "C", "G", "T")}
    assert len(lengths) == 1, f"Inconsistent PFM length for {matrix_id}: {lengths}"
    return {
        "matrix_id": data["matrix_id"],
        "name": data["name"],
        "collection": data.get("collection"),
        "tax_group": data.get("tax_group"),
        "species": [s.get("name") for s in data.get("species", [])],
        "type": data.get("type"),
        "uniprot_ids": data.get("uniprot_ids", []),
        "length": lengths.pop(),
        "pfm": {b: pfm[b] for b in ("A", "C", "G", "T")},
        "source_url": url,
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_CSV)
    raw_n = len(df)
    assert df.isna().sum().sum() == 0, "Unexpected missing values in raw CSV"

    # Drop degenerate identical ref/alt rows
    same_mask = df["ref_seq"] == df["alt_seq"]
    dropped_rows = df.loc[same_mask, ["TF", "experiment", "SNP_ID", "ref", "alt", "pval", "Type"]].to_dict("records")
    df = df.loc[~same_mask].copy()

    # Verify every remaining row has length 40 and exactly 1 difference at index 20
    diff_pos = [
        [i for i, (a, b) in enumerate(zip(r, a_seq)) if a != b]
        for r, a_seq in zip(df["ref_seq"], df["alt_seq"])
    ]
    assert all(len(d) == 1 and d[0] == 20 for d in diff_pos), "Expected single SNP at 0-based index 20"
    assert (df["ref_seq"].str.len() == 40).all() and (df["alt_seq"].str.len() == 40).all()
    assert (df["ref_seq"].str[20] == df["ref"]).all() and (df["alt_seq"].str[20] == df["alt"]).all()

    # Verify delta_ipTM == Ref_ipTM - Alt_ipTM
    max_iptm_err = float(np.max(np.abs(df["delta_ipTM"] - (df["Ref_ipTM"] - df["Alt_ipTM"]))))
    assert max_iptm_err < 1e-12, f"delta_ipTM mismatch: {max_iptm_err}"

    # Assign deterministic global SNP cluster ID (exact & RC-canonicalized checked identical)
    exact_pairs = list(zip(df["ref_seq"], df["alt_seq"]))
    rc_pairs = [min(p, (revcomp(p[0]), revcomp(p[1]))) for p in exact_pairs]
    assert len(set(exact_pairs)) == len(set(rc_pairs)), "RC canonicalization changed unique SNP count!"

    unique_pairs_sorted = sorted(set(exact_pairs))
    pair_to_gid = {p: f"SNP_{i+1:05d}" for i, p in enumerate(unique_pairs_sorted)}
    df["global_snp_id"] = [pair_to_gid[p] for p in exact_pairs]

    # Verify structural metrics are invariant (up to float formatting noise < 1e-6)
    # across replicate experiments per (TF, global_snp_id)
    grp = df.groupby(["TF", "global_snp_id"], sort=False)
    for col in METRIC_COLS:
        max_diff = float((grp[col].max() - grp[col].min()).max())
        assert max_diff < 1e-6, f"Metric {col} varies across replicates by {max_diff}!"

    # Aggregate replicates cleanly per (TF, global_snp_id)
    records = []
    for (tf, gid), g in grp:
        types = set(g["Type"].tolist())
        prefs = set(g["Preference"].tolist())
        assert not ("Ref preference" in prefs and "Alt preference" in prefs), (
            f"Ref vs Alt conflict in {tf} {gid}"
        )
        # Representative row = replicate with smallest pval (deterministic tie-break by experiment)
        g_sorted = g.sort_values(["pval", "experiment"], ascending=[True, True])
        rep = g_sorted.iloc[0]

        if "pbSNPs" in types:
            clean_type = "pbSNPs"
        elif types == {"Non-pbSNPs"}:
            clean_type = "Non-pbSNPs"
        else:
            clean_type = "Intermed"

        if "Ref preference" in prefs:
            clean_pref = "Ref preference"
        elif "Alt preference" in prefs:
            clean_pref = "Alt preference"
        else:
            clean_pref = "Non-differential"

        is_concordant = len(types) == 1
        is_pure_intermed = types == {"Intermed"}

        rec = {
            "TF": tf,
            "global_snp_id": gid,
            "SNP_ID_tf": int(rep["SNP_ID"]),
            "ref_seq": rep["ref_seq"],
            "alt_seq": rep["alt_seq"],
            "ref": rep["ref"],
            "alt": rep["alt"],
            "n_reps": int(len(g)),
            "experiments": "|".join(sorted(g["experiment"].tolist())),
            "best_experiment": rep["experiment"],
            "PBS_best": float(rep["PBS"]),
            "PBS_mean": float(g["PBS"].mean()),
            "pval_min": float(g["pval"].min()),
            "pval_max": float(g["pval"].max()),
            "clean_type": clean_type,
            "clean_pref": clean_pref,
            "is_concordant": bool(is_concordant),
            "is_pure_intermed": bool(is_pure_intermed),
            "raw_types": "|".join(sorted(types)),
        }
        for col in METRIC_COLS:
            rec[col] = float(rep[col])
        records.append(rec)

    clean_df = pd.DataFrame(records).sort_values(["TF", "global_snp_id"]).reset_index(drop=True)
    out_csv = PROCESSED_DIR / "clean_tf_snp_pairs.csv"
    clean_df.to_csv(out_csv, index=False)

    # Fetch and cache JASPAR PFMs
    jaspar_cache: dict[str, dict] = {"by_tf": JASPAR_MAP, "matrices": {}}
    all_ids = sorted(
        {m for cfg in JASPAR_MAP.values() for m in ([cfg["primary"]] + cfg["alt"])}
    )
    for mid in all_ids:
        jaspar_cache["matrices"][mid] = fetch_jaspar_matrix(mid)

    pfm_path = PROCESSED_DIR / "jaspar_pfms.json"
    pfm_path.write_text(json.dumps(jaspar_cache, indent=2))

    # Compute audit summary
    tf_summary = {}
    for tf, g in clean_df.groupby("TF"):
        tf_summary[tf] = {
            "unique_pairs": int(len(g)),
            "pbSNPs_any": int((g["clean_type"] == "pbSNPs").sum()),
            "pbSNPs_concordant": int(((g["clean_type"] == "pbSNPs") & g["is_concordant"]).sum()),
            "Non_pbSNPs_all": int((g["clean_type"] == "Non-pbSNPs").sum()),
            "Intermed_total": int((g["clean_type"] == "Intermed").sum()),
            "Intermed_pure": int(g["is_pure_intermed"].sum()),
            "Ref_pref": int((g["clean_pref"] == "Ref preference").sum()),
            "Alt_pref": int((g["clean_pref"] == "Alt preference").sum()),
            "discordant_type_pairs": int((~g["is_concordant"]).sum()),
        }

    ets_sets = {
        tf: set(clean_df.loc[clean_df["TF"] == tf, "global_snp_id"])
        for tf in ("SPIB", "ELK3", "ETV4")
    }
    summary = {
        "raw_csv_sha256": sha256_file(RAW_CSV),
        "raw_rows": raw_n,
        "dropped_degenerate_rows": dropped_rows,
        "clean_tf_snp_pairs": int(len(clean_df)),
        "globally_unique_snps": int(clean_df["global_snp_id"].nunique()),
        "max_delta_iptm_consistency_error": max_iptm_err,
        "per_tf": tf_summary,
        "ets_overlap_unique_snps": {
            "ELK3_ETV4": len(ets_sets["ELK3"] & ets_sets["ETV4"]),
            "SPIB_ETV4": len(ets_sets["SPIB"] & ets_sets["ETV4"]),
            "SPIB_ELK3": len(ets_sets["SPIB"] & ets_sets["ELK3"]),
            "ALL_3_ETS": len(ets_sets["SPIB"] & ets_sets["ELK3"] & ets_sets["ETV4"]),
            "UNION_3_ETS": len(ets_sets["SPIB"] | ets_sets["ELK3"] | ets_sets["ETV4"]),
        },
        "jaspar_matrices": {
            mid: {
                "name": m["name"],
                "species": m["species"],
                "type": m["type"],
                "length": m["length"],
            }
            for mid, m in jaspar_cache["matrices"].items()
        },
    }
    (RESULTS_DIR / "01_data_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

# Testing AlphaFold 3 and FoldX on DNA-Binding Variants

A short, reproducible check of the public dataset from Gerasimavicius, Biddie & Marsh (*Nucleic Acids Research* 2026, `doi:10.1093/nar/gkaf1417`, OSF [uzkg5](https://osf.io/uzkg5/)).

## Why this exists

Most disease-associated genetic variants sit outside protein-coding genes, where they can alter how transcription factor (TF) proteins bind to DNA. The *NAR* 2026 study tested whether 3D structure modeling with AlphaFold 3 (`delta_ipTM`, a binding-confidence change) and physics-based energy scoring with FoldX (`ddG`) can predict which single-letter DNA variants change binding across 6 human TFs (`ELK3`, `ETV4`, `SPIB`, `SF-1`, `MEIS2`, `PAX5`).

Because AlphaFold 3 was trained on known protein-DNA structures and DNA binding motifs, I wanted to answer three practical questions directly on the authors' public data before building anything on top of these scores:

1. **How much does 3D modeling add over a simple DNA sequence motif?**
2. **Are there hidden chemical or dataset biases in the scores?**
3. **When AlphaFold 3 and FoldX disagree, can we use that as a reliable "I don't know" flag?**

Everything here runs on a normal laptop from the single public OSF CSV and official JASPAR DNA motifs (no GPU or AlphaFold 3 reruns).

## Three things to notice in the dataset first

Before running any comparisons, checking the raw table (`Sequences_scores_metrics.csv`, 54,385 rows) turned up three practical issues:

- **Repeated lab assays per variant:** Five of the six TFs were tested in 2-3 replicate SNP-SELEX experiments. The 3D structural scores are identical across replicates, and preferred allele direction (`Ref` vs `Alt`) never flips, but whether a variant is called binding-altering (`pbSNP`), borderline (`Intermed`), or neutral (`Non-pbSNP`) disagrees across replicates for 5,520 of 37,566 unique TF-variant pairs. One row (`MEIS2`, `SNP_ID=4850`) has identical reference and alternative DNA (`G->G`) and was removed.
- **Shared variants across related TFs:** Variant IDs restart at 1 inside each TF. Matching by DNA sequence shows 27,709 unique variants overall; the three related ETS proteins (`ELK3`, `ETV4`, `SPIB`) share 1,312 variants across all three (28% overlap across the trio). Any combined evaluation or cross-TF test therefore has to keep shared variants strictly separated between training and testing.
- **Borderline variants are included:** 16,677 unique TF-variant pairs have intermediate experimental p-values (`0.01 <= p <= 0.5`), which lets us check whether scores behave smoothly between clear hits and neutral variants.

## What I found

### 1. Simple DNA motifs already explain most of the signal

Using standard JASPAR binding motifs alone already separates binding-altering from neutral variants with high accuracy on three of the six TFs (`ELK3` 0.990, `SF-1` 0.969, `SPIB` 0.917 AUROC, where 0.50 is chance and 1.00 is perfect). Adding AlphaFold 3 `delta_ipTM` on top of local DNA composition and the motif yields only tiny, protein-specific gains (-0.0003 to +0.0081 AUROC; -0.0016 pooled across all 6 TFs). Adding chemistry-corrected FoldX scores produces the largest single structural gain on `ETV4` (+0.0279) and `SPIB` (+0.0093).

On harder proteins where simple motifs struggle (`PAX5`, `MEIS2`), current structural scores still add little. One subtle lesson on `MEIS2`: using the direct single-protein HT-SELEX motif (`MA0774.1`) gives a much stronger baseline (0.772) than the in-vivo ChIP-seq motif (`MA1640.2`, 0.631), which reflects a multi-protein complex rather than monomeric binding.

![Comparison of sequence motifs, AlphaFold 3, and FoldX across the 6 TFs](results/figures/fig1_baseline_ladder.png)
*Left: held-out accuracy (AUROC, with 95% confidence intervals) as features are added step by step. Right: exact gain from adding AlphaFold 3 or FoldX on top of DNA sequence + JASPAR motif.*

### 2. FoldX carries a G-C vs A-T base-pairing bias that distorts direction

On neutral variants (`p > 0.5`) where the TF does not care which DNA letter is present, raw FoldX `ddG_sym` still averages `+1.39 kcal/mol` whenever a `G` or `C` changes to `A` or `T`, and `-1.41 kcal/mol` in the opposite direction (`+0.05` for GC-neutral changes). This reflects the basic chemistry of DNA itself: a G-C base pair forms three hydrogen bonds while an A-T pair forms two.

Because human variants mutate `G/C -> A/T` about 1.65x more often than `A/T -> G/C`, raw FoldX appears systematically biased toward the reference allele. Across all 6 TFs, it is 12 to 29 percentage points more accurate on reference-preferring variants than on alternative-preferring ones, dropping below 50% (worse than a coin flip) on alternative-preferring variants for `ETV4` and `SPIB`. AlphaFold 3 `delta_ipTM` does not show this bias. Subtracting the average shift for each base-change type (estimated strictly on training data) removes most of the asymmetry, lifting `ETV4` alternative-allele accuracy from 43% to 80% and `SPIB` from 43% to 77%, and allows FoldX to generalize better than AlphaFold 3 to unseen TFs (0.840 vs 0.751 AUROC on predicting binding direction).

### 3. Model disagreement flags harder variants, but naive abstention rules fail

When predicting binding direction (`Ref` vs `Alt`) on an unseen TF (with shared variants excluded), AlphaFold 3 and FoldX agree in direction on 71% of variants with a 17.3% error rate, versus a 40.0% error rate when they disagree (over twice as many mistakes).

However, turning disagreement directly into an abstention rule ("only keep predictions where the two models output similar probabilities") performs *worse* than simply trusting a combined model's own confidence (risk-coverage AURC 0.261 vs 0.132, lower is better). The reason is intuitive: if both models are completely unsure (both predicting ~50/50), their outputs look identical, so a naive agreement rule treats mutual guesswork as high confidence. Combining confidence with agreement ties plain confidence (0.130 vs 0.132). On the imbalanced hit-vs-neutral task, raw agreement only looks better because it mostly keeps easy neutral variants.

On the 16,677 borderline (`Intermed`) variants, predicted risk sits cleanly between neutral variants and clear hits for every TF, with modest rank correlation against experimental binding shift magnitude (`rho = 0.159` for the combined structural model, `0.181` for the motif delta).

![FoldX reference-allele bias before and after correction, plus selective abstention risk curves](results/figures/fig2_bias_and_abstention.png)
*Left: difference in directional accuracy between reference-preferring and alternative-preferring variants (0 = unbiased). Right: error rate when keeping only the most confident predictions on unseen TFs.*

## Summary numbers (binding-altering vs neutral variants)

| TF (`n` total / `pbSNPs`) | DNA comp | JASPAR motif | DNA + motif | Change with `\|delta_ipTM\|` | Change with FoldX (GC-corrected) |
|---|---:|---:|---:|---:|---:|
| ELK3 (2,509 / 278) | 0.687 | 0.990 | 0.993 | -0.0003 `[-0.002, +0.001]` | -0.0006 `[-0.002, +0.001]` |
| SF-1 (3,080 / 231) | 0.633 | 0.969 | 0.965 | +0.0020 `[+0.000, +0.004]` | +0.0084 `[+0.002, +0.015]` |
| SPIB (3,757 / 348) | 0.718 | 0.917 | 0.927 | +0.0050 `[+0.002, +0.009]` | +0.0093 `[+0.004, +0.015]` |
| ETV4 (6,548 / 223) | 0.668 | 0.780 | 0.838 | +0.0081 `[+0.003, +0.014]` | +0.0279 `[+0.017, +0.039]` |
| MEIS2 (3,754 / 303) | 0.632 | 0.686 | 0.772 | -0.0003 `[-0.005, +0.004]` | -0.0045 `[-0.008, -0.001]` |
| PAX5_DBD (1,241 / 236) | 0.632 | 0.625 | 0.659 | +0.0042 `[-0.006, +0.015]` | -0.0006 `[-0.011, +0.010]` |
| All 6 TFs combined (20,889 / 1,619) | 0.671 | 0.866 | 0.876 | -0.0016 `[-0.004, +0.001]` | +0.0013 `[-0.001, +0.004]` |

## Technical notes & how to reproduce

- Models use 5-fold cross-validation (grouped by unique DNA variant when pooling across TFs) with L2-regularized logistic regression, scaling and GC-offset subtraction fit strictly inside each training fold, and 1,000 paired variant-clustered bootstrap resamples for all 95% confidence intervals.
- Scripts run sequentially under `scripts/`: `01_prepare_data.py` (cleaning, deduplication, JASPAR fetch), `02_features_and_pwm.py` (sequence features and motif scoring), `03_baseline_ladder.py` (model comparisons and sensitivity checks), and `04_secondary_checks.py` (bias audit, cross-TF abstention, borderline variants, and figures).
- Requires [`uv`](https://docs.astral.sh/uv/):

```bash
mkdir -p data/raw
curl -L -o data/raw/Sequences_scores_metrics.csv "https://osf.io/download/9qm8w/"

uv sync
uv run python scripts/01_prepare_data.py
uv run python scripts/02_features_and_pwm.py
uv run python scripts/03_baseline_ladder.py
uv run python scripts/04_secondary_checks.py
```

Full numeric tables and sensitivity checks (replicate-concordant subsets, alternate JASPAR versions, and AUPRC) are saved under `results/`.

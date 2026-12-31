# Testing AlphaFold 3 and FoldX on DNA-Binding Variants

A short, reproducible check of the public dataset from Gerasimavicius, Biddie & Marsh (*Nucleic Acids Research* 2026, `doi:10.1093/nar/gkaf1417`, OSF [uzkg5](https://osf.io/uzkg5/)).

Most disease-associated variants sit in non-coding DNA, where they can change how transcription factor (TF) proteins bind. The *NAR* 2026 study scored single-letter variants across 6 human TFs (`ELK3`, `ETV4`, `SPIB`, `SF-1`, `MEIS2`, `PAX5`) using AlphaFold 3 (`delta_ipTM`) and FoldX (`ddG`).

Before proposing further work on these scores, I ran a laptop-only check on the authors' public CSV and official JASPAR DNA motifs (no GPU, no AF3 reruns) to answer three simple questions:

1. How much does 3D modelling add over a basic DNA motif?
2. Are there hidden chemical or dataset biases in the scores?
3. When AlphaFold 3 and FoldX disagree, can that act as a reliable "no call" flag?

## Dataset checks first

Checking `Sequences_scores_metrics.csv` (54,385 rows, collapsing to 37,566 unique TF-variant pairs across 27,709 unique variants) turned up three things to handle carefully:

- **Replicate disagreement:** 5 of 6 TFs have 2 to 3 lab replicates with identical 3D scores and zero direction flips, but 5,520 pairs disagree on `pbSNP` vs `Intermed` vs `Non-pbSNP`. One `G->G` row (`MEIS2`, `SNP_ID=4850`) was removed.
- **Shared variants across related TFs:** Variant IDs restart inside each TF. Matching by DNA sequence shows 28% overlap across the three ETS proteins (`ELK3`, `ETV4`, `SPIB`; 1,312 shared by all three), so cross-TF tests must exclude shared variants from training.
- **Borderline variants included:** 16,677 pairs have intermediate p-values (`0.01 <= p <= 0.5`), letting us check score behaviour between clear hits and neutral variants.

## What I found

### 1. Basic DNA motifs already do most of the work

Official JASPAR motifs alone reach 0.92 to 0.99 AUROC on `ELK3`, `SF-1`, and `SPIB`. Adding AlphaFold 3 `delta_ipTM` on top of DNA composition and motif gives small gains (`-0.0003` to `+0.0081` AUROC; `-0.0016` pooled across all 6 TFs). Adding chemistry-corrected FoldX gives the largest structural lift on `ETV4` (`+0.0279`) and `SPIB` (`+0.0093`).

On harder proteins (`PAX5`, `MEIS2`), current structural scores still add little. On `MEIS2`, motif choice also matters: the monomer HT-SELEX motif (`MA0774.1`) scores 0.772 vs 0.631 for the in-vivo ChIP-seq motif (`MA1640.2`).

![Comparison of sequence motifs, AlphaFold 3, and FoldX across the 6 TFs](results/figures/fig1_baseline_ladder.png)

### 2. FoldX has a G-C vs A-T base-pairing bias

On neutral variants (`p > 0.5`), raw FoldX `ddG_sym` still averages `+1.39 kcal/mol` for `G/C -> A/T` changes and `-1.41 kcal/mol` for `A/T -> G/C` (`+0.05` for GC-neutral). That is basic DNA chemistry: a G-C pair has three hydrogen bonds and an A-T pair has two.

Because human variants mutate `G/C -> A/T` about 1.65x more often, raw FoldX is 12 to 29 percentage points more accurate on reference-preferring variants than alternative-preferring ones (dropping to 43% on Alt-preferring variants for `ETV4` and `SPIB`). AlphaFold 3 does not show this bias.

Subtracting the mean shift per substitution type inside each training fold lifts Alt accuracy to 80% (`ETV4`) and 77% (`SPIB`), and lets FoldX beat AlphaFold 3 on unseen TFs (`0.840` vs `0.751` AUROC on direction).

### 3. Disagreement flags harder variants, but naive abstention fails

On unseen TFs (shared variants excluded), AlphaFold 3 and FoldX agree in direction on 71% of variants with a 17.3% error rate, vs 40.0% when they disagree.

Turning disagreement directly into a continuous abstention score (`1 - |p_AF3 - p_FoldX|`) still loses to a combined model's own confidence (`AURC 0.261` vs `0.132`, lower is better). When both models guess around 50/50, their outputs look identical, so naive agreement treats mutual uncertainty as high confidence. Combining confidence with agreement ties plain confidence (`0.130` vs `0.132`).

On the 16,677 borderline (`Intermed`) variants, mean predicted risk sits cleanly between neutral variants and clear hits for every TF (`rho = 0.159` against `|PBS|` for the combined structural model; `0.181` for the motif delta).

![FoldX reference-allele bias before and after correction, plus selective abstention risk curves](results/figures/fig2_bias_and_abstention.png)

## Summary table (`pbSNP` vs `Non-pbSNP`, 5-fold CV AUROC)

| TF (`n` total / `pbSNPs`) | DNA comp | JASPAR motif | DNA + motif | + `\|delta_ipTM\|` | + FoldX (GC-adj) |
|---|---:|---:|---:|---:|---:|
| ELK3 (2,509 / 278) | 0.687 | 0.990 | 0.993 | -0.0003 `[-0.002, +0.001]` | -0.0006 `[-0.002, +0.001]` |
| SF-1 (3,080 / 231) | 0.633 | 0.969 | 0.965 | +0.0020 `[+0.000, +0.004]` | +0.0084 `[+0.002, +0.015]` |
| SPIB (3,757 / 348) | 0.718 | 0.917 | 0.927 | +0.0050 `[+0.002, +0.009]` | +0.0093 `[+0.004, +0.015]` |
| ETV4 (6,548 / 223) | 0.668 | 0.780 | 0.838 | +0.0081 `[+0.003, +0.014]` | +0.0279 `[+0.017, +0.039]` |
| MEIS2 (3,754 / 303) | 0.632 | 0.686 | 0.772 | -0.0003 `[-0.005, +0.004]` | -0.0045 `[-0.008, -0.001]` |
| PAX5_DBD (1,241 / 236) | 0.632 | 0.625 | 0.659 | +0.0042 `[-0.006, +0.015]` | -0.0006 `[-0.011, +0.010]` |
| Pooled 6 TFs (20,889 / 1,619) | 0.671 | 0.866 | 0.876 | -0.0016 `[-0.004, +0.001]` | +0.0013 `[-0.001, +0.004]` |

*All 95% confidence intervals use 1,000 paired variant-clustered bootstrap resamples. Scaling and GC-offset subtraction are fit strictly inside each training fold.*

## Reproduce

Requires [`uv`](https://docs.astral.sh/uv/):

```bash
mkdir -p data/raw
curl -L -o data/raw/Sequences_scores_metrics.csv "https://osf.io/download/9qm8w/"

uv sync
uv run python scripts/01_prepare_data.py
uv run python scripts/02_features_and_pwm.py
uv run python scripts/03_baseline_ladder.py
uv run python scripts/04_secondary_checks.py
```

Full tables and sensitivity checks (replicate-concordant subsets, alternate JASPAR versions, AUPRC) are in `results/`.

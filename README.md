# Does AlphaFold 3 add much over a simple DNA motif for non-coding variants?

Most disease-linked genetic variants sit outside protein-coding genes. Some of them act by changing how a transcription factor (a protein that switches genes on or off) binds to DNA.

A recent study tested whether 3D structure modelling with AlphaFold 3 (`delta_ipTM`) and physics-based energy scoring with FoldX (`ddG`) can predict which single-letter DNA changes alter binding across six human transcription factors (`ELK3`, `ETV4`, `SPIB`, `SF-1`, `MEIS2`, `PAX5`). I chose this dataset because the authors shared their full score table publicly, and because AlphaFold 3 was trained on known protein-DNA structures and DNA binding motifs. Before building further work on these scores, I wanted to check what 3D modelling actually adds over a simple DNA motif, whether there are hidden biases in the scores, and whether disagreement between the two tools can tell us when not to make a call.

Paper: [Gerasimavicius, Biddie & Marsh, *Nucleic Acids Research* 2026](https://doi.org/10.1093/nar/gkaf1417). Data: [OSF uzkg5](https://osf.io/uzkg5/).

## Step 1: Check the table before fitting anything

The shared file (`Sequences_scores_metrics.csv`) has 54,385 rows. Checking it first turned up three things that affect how any benchmark has to be run.

Five of the six proteins were tested in 2 or 3 lab replicates. Across replicates, the 3D structural scores are identical and the preferred DNA allele (`Ref` vs `Alt`) never flips, but the call (`pbSNP` vs `Intermed` vs `Non-pbSNP`) disagrees for 5,520 pairs. Collapsing replicates and removing one `G->G` row (`MEIS2`, `SNP_ID=4850`) leaves **37,566 unique protein-variant pairs**.

Variant IDs also restart at 1 inside each protein. Matching by DNA sequence gives **27,709 unique variants** overall. The three related ETS proteins (`ELK3`, `ETV4`, `SPIB`) share 1,312 variants across all three (28% overlap across the trio). Any combined or cross-protein test has to hold out shared variants from training so the model never sees the same DNA sequence twice.

Finally, the table keeps **16,677 borderline pairs** with intermediate p-values (`0.01 <= p <= 0.5`), which are dropped from the binary hit-vs-neutral comparison.

## Step 2: Does 3D modelling beat a simple DNA motif?

A basic position weight matrix (PWM) from JASPAR scores how well a DNA letter fits a protein's known binding motif. If 3D modelling is worth the compute, it should improve on local DNA composition plus that simple motif.

I tested this with 5-fold cross-validation (grouped by unique DNA variant when pooling across proteins) and 1,000 variant-clustered bootstrap resamples. (AUC is the chance a score ranks a binding-altering variant above a neutral one: 0.5 is guessing, 1.0 is perfect.)

![Comparison of sequence motifs, AlphaFold 3, and FoldX across the 6 TFs](results/figures/fig1_baseline_ladder.png)

| Protein (`n` total / hits) | DNA comp | JASPAR motif | DNA + motif | Change with `\|delta_ipTM\|` | Change with FoldX (GC-adj) |
|---|---:|---:|---:|---:|---:|
| ELK3 (2,509 / 278) | 0.687 | 0.990 | 0.993 | -0.0003 (-0.002 to +0.001) | -0.0006 (-0.002 to +0.001) |
| SF-1 (3,080 / 231) | 0.633 | 0.969 | 0.965 | +0.0020 (+0.000 to +0.004) | +0.0084 (+0.002 to +0.015) |
| SPIB (3,757 / 348) | 0.718 | 0.917 | 0.927 | +0.0050 (+0.002 to +0.009) | +0.0093 (+0.004 to +0.015) |
| ETV4 (6,548 / 223) | 0.668 | 0.780 | 0.838 | +0.0081 (+0.003 to +0.014) | +0.0279 (+0.017 to +0.039) |
| MEIS2 (3,754 / 303) | 0.632 | 0.686 | 0.772 | -0.0003 (-0.005 to +0.004) | -0.0045 (-0.008 to -0.001) |
| PAX5_DBD (1,241 / 236) | 0.632 | 0.625 | 0.659 | +0.0042 (-0.006 to +0.015) | -0.0006 (-0.011 to +0.010) |
| All 6 combined (20,889 / 1,619) | 0.671 | 0.866 | 0.876 | -0.0016 (-0.004 to +0.001) | +0.0013 (-0.001 to +0.004) |

**On the three well-studied proteins (`ELK3`, `SF-1`, `SPIB`), a simple motif already gets 0.92 to 0.99 AUC, and adding AlphaFold 3 adds at most +0.008.** Chemistry-adjusted FoldX gave the clearest gain on `ETV4` (+0.028) and `SPIB` (+0.009). On `PAX5` and `MEIS2`, where motifs struggle, current structural scores still added little. On `MEIS2`, motif choice also mattered: the single-protein HT-SELEX motif (`MA0774.1`) reached 0.772 vs 0.631 for the in-vivo ChIP-seq motif (`MA1640.2`), which reflects a multi-protein complex.

## Step 3: Why did raw FoldX lean toward the reference allele?

On neutral variants (`p > 0.5`), where the protein does not care which DNA letter is present, raw FoldX (`ddG_sym`) still averages **+1.39 kcal/mol** when `G` or `C` changes to `A` or `T`, and **-1.41 kcal/mol** the other way (+0.05 when GC content does not change). That is basic DNA chemistry: a G-C base pair has three hydrogen bonds and an A-T pair has two, so FoldX picks up the stability of the DNA duplex itself.

Human variants mutate `G/C -> A/T` about 1.65 times more often than `A/T -> G/C`. Combined with that duplex shift, raw FoldX is **12 to 29 percentage points** more accurate on reference-preferring variants than on alternative-preferring ones, dropping to **43%** (worse than a coin flip) on alternative-preferring variants in `ETV4` and `SPIB`. AlphaFold 3 does not show this bias.

Subtracting the mean shift per base-change type (fitted strictly inside each training fold) removes most of the gap. Alternative-allele accuracy jumps from **43% to 80%** on `ETV4` and **43% to 77%** on `SPIB`, and FoldX then beats AlphaFold 3 when predicting binding direction on an unseen protein (**0.84 vs 0.75 AUC**).

## Step 4: Can disagreement tell us when to say "no call"?

I tested predicting binding direction (`Ref` vs `Alt`) on each protein held out in turn, excluding any variant shared with the training proteins. When AlphaFold 3 and FoldX agreed in direction (71% of variants), the error rate was **17.3%**. When they disagreed, it rose to **40.0%**.

![FoldX reference-allele bias before and after correction, plus selective abstention risk curves](results/figures/fig2_bias_and_abstention.png)

**Still, turning disagreement directly into a continuous abstention score lost to trusting a combined model's own confidence (risk-coverage AURC 0.261 vs 0.132, lower is better).** The reason is simple: when both tools are unsure (both predicting around 50/50), their outputs match, so naive agreement mistakes mutual guesswork for certainty. Multiplying confidence by agreement tied plain confidence (0.130 vs 0.132).

On the 16,677 borderline (`Intermed`) variants, mean predicted risk sat cleanly between neutral variants and clear hits for every protein, with a modest rank correlation against experimental binding shift (`rho = 0.159` for the combined structural model, `0.181` for the motif alone).

## What this does not show

- That AlphaFold 3 or FoldX have no use on non-coding variants. They still show a 3D picture of the binding site, and this check only covers six mostly monomeric proteins.
- Anything about chromatin, DNA methylation, or gene expression in real cells. SNP-SELEX tests 40-bp naked DNA in a tube.
- Whether multi-seed AlphaFold 3 runs fix weak proteins like `PAX5` and `MEIS2`. The OSF table has one seed per complex, and I ran no new AlphaFold 3 jobs.
- Clinical pathogenicity. A binding change in a lab assay is only one piece of evidence toward a clinical classification.

## What I would do next

Test chemistry-adjusted FoldX and sequence models outside SNP-SELEX on *in vivo* ChIP-seq allele-specific binding (ADASTRA), check whether multi-seed AlphaFold 3 spread helps on uncertain variants, and test how to map calibrated scores onto clinical evidence tiers rather than raw binary calls.

## Run it

Everything runs on a laptop using [`uv`](https://docs.astral.sh/uv/) (no GPU required):

```bash
mkdir -p data/raw
curl -L -o data/raw/Sequences_scores_metrics.csv "https://osf.io/download/9qm8w/"

uv sync
uv run python scripts/01_prepare_data.py
uv run python scripts/02_features_and_pwm.py
uv run python scripts/03_baseline_ladder.py
uv run python scripts/04_secondary_checks.py
```

Full result tables and sensitivity checks (replicate-concordant subsets, alternate JASPAR versions, AUPRC) are saved under `results/`.

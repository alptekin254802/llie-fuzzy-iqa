# Reproduction results and post-acceptance checks

The article cites v2.0.2, which archives the reported results. This update documents the reproduction steps, corrects the metric and fold-assignment scripts, and adds separate sensitivity analyses.

Base commit `2f1fed45dd53c6240a75c32d18a6cbe250165136`.
See [commands](../docs/STUDIES.md#reproduction-checks) and the
[software versions](versions.csv). Numerical comparisons below use full
precision before display rounding. All SRCCs use average ranks at evaluation.

## LOL folds

[The split map](lol/folds.csv) pairs each filename with the SHA-256 of its
decoded native normal-light RGB image. We used the LOL485 entries in
[`prior_references.csv`](../results/studies/parameter_selection/confirmation/prior_references.csv).
We sorted the unique filenames or hexadecimal pixel hashes, shuffled each list
with NumPy `default_rng(42)`, and split it into five chunks with `array_split`.
All five enhanced outputs for a given input stay together. Every input retains
its original weight. The original split matches the archived test assignments.

Of 399 distinct references, 66 occur for 152 inputs. The original split put
58 of these references (136 inputs) in more than one fold. The new split has
[zero shared references across training and test](lol/overlap.csv) in each
fold. Identical pixels establish a repeated reference. Different pixels alone
cannot establish different physical scenes.

Both columns below refit the models on archived measurements. Each entry is
the arithmetic mean of five test SRCCs against negative LPIPS-Alex. The
intervals for the change condition on the fitted predictions.

| Model | Input folds | Reference folds | Change | 95% interval |
|---|---:|---:|---:|---:|
| NR-free | 0.753396 | 0.754110 | +0.000714 | [−0.011096, 0.011422] |
| NR-free, training-only preprocessing | 0.754104 | 0.755571 | +0.001467 | [−0.009783, 0.012593] |
| NR-mono | 0.751223 | 0.749306 | −0.001918 | [−0.011370, 0.006693] |
| RBF-SVR | 0.815380 | 0.809396 | −0.005984 | [−0.022986, 0.006905] |
| Random forest | 0.843394 | 0.803439 | −0.039955 | [−0.069306, −0.020281] |

The fuzzy-model means change little. Random forest falls below SVR on the new
split. Changing the groups changes both the training sets and the composition
of the test folds. This one comparison cannot isolate a causal effect of
reference reuse.

NR-free uses pooled feature directions and membership breakpoints and fits
consequents on each training fold. `NR-train` estimates both preprocessing
steps on training rows only. Both use minimum firing, 27 consequents in
[0, 100], zero penalty, population multiplier 8, at most 40 generations,
tolerance 0.001, deferred updates, no polishing and seed 42. NR-mono uses
fixed LOL signs, fold-specific breakpoints, product firing and constrained
least squares. Training signs agree with the fixed ones in both splits.
Linear and RBF-SVR use training-only standardization. SVR uses C = 10 and
gamma = scale. Random forest uses 300 trees and seed 42.

- [Fold means and changes](lol/comparison.csv), [individual folds, population SD and pooled scores](lol/coefficients.csv), [within-input rankings](lol/within.csv).
- [Changes and intervals](lol/changes.csv), [eight Holm-adjusted contrasts](lol/holm.csv), [descriptive contrasts](lol/contrasts.csv), [within-input intervals](lol/within_intervals.csv).
- [Composition check](lol/composition.csv). The two crossed columns regroup
  fixed predictions. Only the two columns with matching fit and evaluation
  splits estimate performance under those protocols.

For each of 2,000 paired draws (seed 20261018), we sampled 399 whole reference
groups with replacement, retaining every input and method and recomputing
midranks. The same draw applies to both splits. Fold means preserve test
membership. The intervals use percentiles 2.5 and 97.5 and exclude refitting
uncertainty. The two-sided, null-centered tests add one to both the exceedance
count and draw count. Holm adjustment covers eight NR-free differences per
split, target and statistic.

### Table 3 and regenerated measurements

[Stored versus refitted predictions](lol/prediction_check.csv) distinguish
Table 3 within-input SRCC from the fold mean. For random forest,
`validation_predictions.csv` yields 0.726804 within input and 0.843369 across
folds. Refitting yields 0.728041 and 0.843394. The latter fold mean agrees
with `reviewer_experiments.csv`. The maximum prediction difference is 0.005629
and 1,829 pooled ranks change. Repeating the recorded two-worker fit preserves
the refit ranks. The source of the stored-prediction discrepancy remains open.
NR-free and NR-mono reproduce the recorded held-out scores exactly. Linear
and SVR retain all ranks.

All 485 native high-image file and pixel hashes matched the recorded values.
Bilinear resizing reproduced 970 preprocessed PNG pixel arrays. The six
regenerated features match the archive. All [filename–method keys](lol/keys.csv)
are unique, with no omissions or additions. The comparisons use 2,425 rows.

| Enhanced input | PSNR max absolute error (dB) | SSIM max absolute error | PSNR fold mean | SSIM fold mean |
|---|---:|---:|---:|---:|
| Clipped RGB × 255, truncated to uint8 | 0 | 0 | 0.573951 | 0.542555 |
| Fractional RGB | 0.329032 | 0.018016 | 0.578833 | 0.550450 |

Errors compare parsed CSV values with `enhancement_metrics.csv`. Both rows
use the same reference and archived negative LPIPS. The older
`perceptual_metrics.csv` check columns match the fractional calculation.
The separate `fuzzy_enhancement_results.csv` PSNR values differ from
`enhancement_metrics.csv` by at most 0.000001420 dB, without a rank change.
The archived FR calibration keeps its original inputs.

[The full image check](lol/metrics.csv) also verifies both new perceptual
check columns against the classical table. On CPU, the maximum absolute
differences from stored raw scores are 2.3842 × 10⁻⁷ for LPIPS-Alex,
0.043925 for NIQE and 0.103210 for BRISQUE. No LPIPS ranks change, while 304
NIQE ranks and 589 BRISQUE ranks change. A separate, earlier full GPU image
run gave maxima of 2.6822 × 10⁻⁷, 0.044371 and 0.118164, respectively, with
unchanged LPIPS ranks. These are observations across runs. They do not
identify the cause of each score difference.

[Refits on regenerated measurements](lol/refits.csv) preserve row order and
show changes from the archived-input refits. On the original folds, CPU
measurements give 0.753396 for NR-free and 0.754104 with training-only
preprocessing. Both predictions match the archived-input refits exactly.
NR-mono gives 0.751456, SVR 0.815404 and random forest 0.843389. Unlike a
rank objective, least squares, SVR and tree fitting can respond to changes
in the target values even if their ranks do not change. Fixed external
comparators and the hand-tuned fusion still use archived values.

## S20 calibration inputs

Recalculate the original random ranges from the archived CSVs with
`python -m analysis.studies.targeted_overlap`. To fit all 43 models again, use
`python -m analysis.s20_references --out ../checks/s20`. Start with a new output
directory. This uses the archived LOL feature rows, raw LPIPS-Alex distances and
`results/studies/targeted_overlap/squarelol_features.csv`. The scorer re-estimates
the orientation, membership functions and consequents after each removal. Test
labels never enter calibration. Both tests always use the same 2,900 SQUARE-LOL
outputs and the same 590-output subset. Scores are relative within each scene,
so pooled SRCC has limited interpretability.

The 231 rows marked `shared_source` identify one best-matching LOL input per
SQUARE-LOL scene. Panel B removed those 231 filenames, leaving 254 calibration
inputs. Sixty target reference hashes still occur in that set. The new check
also removes the 73 other inputs with the same decoded
normal-light pixels. No target reference remains among the 181 inputs
(905 outputs). We keep all inputs with unrelated reference hashes, including
those whose references occur more than once.

The original controls sample 231 sorted filenames without replacement. The
new controls sample whole reference groups. For sizes 1 through 6, in ascending
order, draw 171/333, 52/55, 5/6, 2/2, 0/2 and 1/1 groups. Within each size,
sort the hexadecimal pixel hashes and use one NumPy `default_rng` per run,
calling `choice` without replacement even for forced draws. The size-4 and
size-6 groups must be removed. Target groups remain eligible. Each run removes
231 groups and 304 inputs. Subset seeds are 1–20 and the optimizer seed is 42
throughout. `scores.csv` gives the retained target count and SHA-256 of the
sorted retained filenames (UTF-8, one LF per name). `removed.csv` identifies
every excluded input. The ranges describe 20 draws and are not confidence
intervals or tests of equivalence.

| Training set or control | 290 within | 290 pooled | 59 within | 59 pooled |
|---|---:|---:|---:|---:|
| Full 485 | 0.380726 | 0.303680 | 0.390968 | 0.346491 |
| 254 after removing best matches | 0.355570 | 0.262118 | 0.347282 | 0.259493 |
| 254 after random input removals, mean | 0.365083 | 0.284558 | 0.366081 | 0.325284 |
| 254 random range | 0.312777–0.415620 | 0.230917–0.315212 | 0.263554–0.445342 | 0.237743–0.406176 |
| 181 after removing target references | 0.342605 | 0.249631 | 0.309448 | 0.241436 |
| 181 after matched random removals, mean | 0.385384 | 0.290711 | 0.383975 | 0.317127 |
| 181 matched random range | 0.353846–0.414312 | 0.261838–0.325166 | 0.320744–0.492050 | 0.240092–0.430068 |

The original 231-input result lies within all four original ranges. When
all matching references are excluded, both within-scene results and the
290-scene pooled result fall below every matched random run. Only the
59-scene pooled result remains inside its range. Random runs retain 81–97
target references. See [all 43 fits](s20/scores.csv), [size strata](s20/strata.csv)
and [full-precision comparisons](s20/comparison.csv). The maximum difference
from the archived S20 SRCCs across the original 22 fits is 1.11 × 10⁻¹⁶.

## RLIE

Read the three-digit prefix as an integer, convert to unpadded text, sort
unique IDs lexicographically, shuffle with `default_rng(42)` and split into
five chunks. For example, “10” precedes “2”. The default checks this
reconstruction against [the archived assignments](../results/studies/records/human_scene_folds.csv)
and uses the stored folds. The [154-scene map](rlie/folds.csv) assigns
ten outputs per scene to exactly one test fold. Sorting integer IDs instead
changes 124 assignments. The same 256 × 256 area-resized features and
training settings give these pooled test SRCCs.

| Model | Features | Text order | Numeric order |
|---|---:|---:|---:|
| Linear | 3 | 0.289503 | 0.285835 |
| RBF-SVR | 3 | 0.258688 | 0.280566 |
| Random forest | 3 | 0.193430 | 0.210600 |
| Linear | 6 | 0.275173 | 0.276751 |
| RBF-SVR | 6 | 0.352653 | 0.327420 |
| Random forest | 6 | 0.319620 | 0.330939 |

Raw image processing and reuse of its cache give identical folds and
predictions. Reading a separate historical six-feature CSV gives the same
folds. Its entropy values differ by more than 1e-9 on 23 images, with maximum
gap 9.54 × 10⁻⁷. Historical pooled SVR is 0.258652 for three features and
0.352659 for six. The cause of the feature differences is unresolved.
[All scores](rlie/scores.csv) also give Kendall correlation, mapped Pearson
correlation and the fold-mean SRCC.

### Section S14 and Table S22

The within-scene differential-evolution training objective uses two
`argsort` operations and assigns distinct ordinal ranks to ties. Evaluation
uses midranks and gives constant predictions zero correlation. This
distinction concerns Section S14, separate from the population study in Table S14.

For S22, the global BRISQUE-SVR fits undemeaned labels. Its mean within-scene
SRCC is 0.285399 from stored predictions. Reusing the historical matrix and
the study's score CSV reproduces every prediction. Regenerating the matrix
from RLIE gives 0.300354 (difference +0.014955) on the same folds. The
within-scene training variant changes from 0.479969 to 0.488627.
Of 1,540 rows, 384 differ above 1e-9 in at least one of 36 features (maximum
0.038561). The matrix change explains the score shift in this controlled
refit. Its upstream cause is unknown. The historical feature matrix is
optional and separate from the distributed prediction archive.

Reading MOS directly instead of through the study feature CSV changes six
values by at most 8.89 × 10⁻¹⁶. This affects some predictions and pooled
scores but leaves the within-scene discrepancy above. See the [controlled
refits](rlie/s22.csv) and [matrix checks](rlie/features.csv).

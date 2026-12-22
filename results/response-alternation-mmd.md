# Whole-response alternation test (MMD): results

Script: `studies/prioritization/response_alternation_mmd.py`. Per-model raw results (pair-level values, null distributions): `results/mmd-<model>.json`.

## Setup

- Each accepted response is a 22-dimensional binary vector with exactly five ones.
- Null for ordered pair ij: group responses are whole observed solo responses drawn from `Q0 = w Q_i + (1 - w) Q_j`, with `Q_i`, `Q_j` the empirical solo response distributions and `w` the paper's arithmetic-projection weight (from smoothed marginals).
- Statistic: unbiased (U-statistic) squared MMD between a pair's 50 group responses and `Q0`. Global statistic: mean over the 448 ordered pairs.
- Monte Carlo null: each replicate redraws every learner's 50-response solo sample (shared across that learner's pairs) and each pair's 50 group responses from the observed solo responses at the observed `w`, refits `w` from the replicate's smoothed marginals, and recomputes the statistic. 500 replicates per model.
- p-value: `(1 + #{T* >= T}) / (R + 1)`, so 1/501 = 0.0020 is the minimum attainable (Phipson & Smyth 2010).
- Primary kernel: Gaussian, bandwidth set by the median heuristic (median squared Hamming distance = 2.0 for all three models). Gretton et al. (2012) for MMD.

## Global test (primary kernel, projection weight)

| Model | Observed | Null mean (sd) | Largest null value | Monte Carlo p |
|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 0.0410 | -0.0019 (0.0005) | -0.0002 | 0.0020 |
| GPT-6 Luna | 0.0278 | -0.0019 (0.0005) | -0.00003 | 0.0020 |
| Claude Haiku 5.5 | 0.0251 | -0.0014 (0.0004) | -0.0001 | 0.0020 |

No replicate reached the observed value for any model. Mean fitted weight `w` (sd across pairs): Gemini 0.61 (0.27), Luna 0.53 (0.32), Haiku 0.51 (0.30).

## Kernel and weight sensitivity

Observed global statistic. All 15 kernel/weight combinations per model have Monte Carlo p = 0.0020 (null refit within each variant).

| Setting | Gemini | Luna | Haiku |
|---|---|---|---|
| Gaussian, median bandwidth (primary) | 0.0410 | 0.0278 | 0.0251 |
| Gaussian, half bandwidth | 0.0605 | 0.0425 | 0.0353 |
| Gaussian, double bandwidth | 0.0242 | 0.0162 | 0.0154 |
| Linear (strategy marginals only) | 0.1146 | 0.0759 | 0.0764 |
| Quadratic (pairwise co-occurrence) | 1.2229 | 0.8095 | 0.7784 |
| Primary kernel, MMD-optimal `w` per pair | 0.0386 | 0.0254 | 0.0231 |
| Primary kernel, `w` = 0.5 | 0.0671 | 0.0532 | 0.0432 |

Null means for the primary kernel with `w` = 0.5 are 0.0297, 0.0304 and 0.0210 (Gemini, Luna, Haiku), because that variant's null is not refit to the alternation structure. A standardized global statistic (mean of pair z-scores) also gives p = 0.0020 for every model and kernel.

## Pair-level diagnostics (primary kernel, projection weight)

| | Gemini | Luna | Haiku |
|---|---|---|---|
| Pair MMD², median | 0.0286 | 0.0165 | 0.0110 |
| Pair MMD², 5th / 95th percentile | -0.0031 / 0.1367 | -0.0060 / 0.0945 | -0.0031 / 0.0915 |
| Pair MMD², maximum | 0.272 | 0.234 | 0.307 |
| Pairs with negative MMD² | 11.2% | 18.3% | 18.5% |
| Pairs with observed above their null mean | 92.2% | 86.2% | 85.3% |
| Median pair z (vs. that pair's null) | 4.77 | 3.27 | 2.42 |
| Pairs with z > 2 | 70.1% | 62.1% | 55.4% |
| Pairs with descriptive p <= 0.05 | 70.5% | 61.8% | 55.8% |
| Share of positive excess from top 10% of pairs | 33.4% | 36.4% | 42.6% |
| Share of positive excess from top 25% of pairs | 61.8% | 65.3% | 71.6% |
| Global statistic, top 10% of pairs (by excess) dropped | 0.0299 | 0.0190 | 0.0154 |
| Global statistic, top 25% of pairs dropped | 0.0200 | 0.0115 | 0.0086 |
| Monte Carlo p after dropping top 10% / 25% | 0.0020 / 0.0020 | 0.0020 / 0.0020 | 0.0020 / 0.0020 |

Pair-level p-values are descriptive only (minimum 1/501).

## Calibration check (scratch script, not in the repo)

Synthetic datasets with Gemini-derived marginals, 112 sampled pairs, 99 replicates, gaussian median kernel, projection weight:

| True generating process | Datasets | Rejections at 0.05 | Rejections at 0.10 |
|---|---|---|---|
| Whole-response alternation (null true) | 100 | 5% | 14% |
| Whole-response alternation (null true), earlier run | 60 | 10% | 20% |
| Within-response blend of the two marginals | 20 | 100% | 100% |

The test is mildly anti-conservative under a true null in these runs. The observed statistics are more than 20 null standard deviations above the null mean.

## Notes

- Nothing from this analysis is in the manuscript, generated tables, or the `paper_analysis.py` pipeline.
- The marker-based analysis was removed from the manuscript and pipeline before this analysis; a backup is at `/tmp/marker_backup/pre-marker-purge.tgz`, and `lcv/` is a git repo.

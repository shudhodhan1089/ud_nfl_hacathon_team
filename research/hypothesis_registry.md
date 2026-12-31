# T2-03 approved configuration • 2026-12-28

The requester confirmed team approval of G1–G3 in this session before analysis.
This supersedes the T2-02 pending status for this WR question only.

- G1 includes Combine WRs in REG_ROOKIE_SEASON 2023–25 with at least 50 routes,
  complete core and valid forty sensor data (expected 57). Equal player weight.
- G2 uses targets_per_route first and separation_at_throw second (observed
  throws only). Retain position mismatches and all extremes in primary fits.
- G3 tests whether adding FORTY_YARD_DASH p90_speed_yd_s_median to combine_height,
  combine_weight, forty and ten_yd_split lowers pooled leave-one-player-out MAE.
  M0 training mean, M1 core, M2 sensor, M3 both. Fold-standardized Ridge alpha 1.
  Also report RMSE, R² and Spearman. Paired fixed-prediction percentile bootstrap
  (2,000 players-with-replacement draws of cohort size, seed 2027, 95% intervals).
  Vary one factor at a time for both outcomes using 20/100 routes, matched WR,
  peak_speed_yd_s_median, removal of the EDA upper separation flag, alpha 0.1/10.

Implementation choices frozen before fitting include two-sided Pearson and
Spearman tests with paired percentile intervals and BH across 24 exploratory
tests including cross-fitted speed residuals. Match within 0.02 s forty and
0.01 s split, take up to three disjoint pairs by largest P90 gap, ties by ID.

## Historical draft
# Candidate hypotheses · draft, unranked

For each candidate, the question is whether measured movement adds information
beyond complete conventional tests for rookies of the same position. Compare
the forty and short shuttle separately. Straight-line speed may relate to
downfield movement, while shuttle speed includes braking and reacceleration.
Peak speed alone does not isolate change of direction.

- WR and TE separately — receiving yards per route and targets per route may
  reflect getting open and earning usage. Deployment and passing environment
  affect both. Separation at the throw is conditional on observation. Check
  for target selection. YAC above expected requires verified receptions.
- DB — coverage exposure describes assignment only. Defer individual performance
  hypotheses until a defender-specific measurement is verified.
- DL — median get-off on verified rushes may reflect burst but also snap
  anticipation. Defer pressure outcomes pending a denominator and null rules.

Pending team review, propose WR targets per route as primary and WR separation
at the throw as fallback with core tests, forty and ≥50 routes. G1, G2 and G3 remain open.
No models, associations or performance-based feature choices.


## T2-04 exploratory extension registered 2026-12-31 before outcome analysis

Keep T2-03 unchanged. Raw label inventory found 12 labels plus missing.
Vertical GO POST CORNER WHEEL, breaking CROSS IN OUT ANGLE, short HITCH
SLANT FLAT SCREEN. These are tactical proxies. Use the same 57 and matches.
Median snap-through-forward route P90 per player vs forty and Combine P90.
Require five valid routes overall or five with observed separation per family
and at least 20 players for inference. Within families compare Combine P90,
game P90 and mean separation pairwise. Compare Combine-game correlations
between families on shared players via paired bootstrap. Pearson and Spearman,
T2-03 bootstrap, BH jointly across correlation tests and family differences.
Repeat M0–M3 on game P90 only. Describe median game P90 / Combine P90.
No specification search or revision to earlier conclusions.

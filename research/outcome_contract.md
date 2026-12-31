# NFL outcome contract 0.2.0-draft

Proposed for team review only. This revision supersedes the historical proposal
below for T2-01. Only REG_ROOKIE_SEASON is implemented. Source definitions still
require organizer verification. No career aggregation or modeling.

## Inputs and grain

The v1 player index uses nfl_id as player_id. Check sorted Arrow rows against
player_index_audit.json and data_run_manifest.json using the producer's
json.dumps(sort_keys=True) SHA-256. Use Combine position and retain mismatches.
DB includes CB, SS and FS. DL includes DE, DT, NT and OLB per producer mapping.
Keep other prospects as unsupported. Require unique keys and preserve rows on
game and player joins. Linkage means any REG play in draft year before penalty
filtering. Only N survives. Report Y and unknown separately.

nfl_outcomes.parquet follows contracts/outcomes.schema.json, keyed by player_id,
endpoint_id and window_id. season is draft year. n_reg_games counts linked games.
n_reg_clean_plays counts remaining plays before side selection. Endpoint eligibility
requires a measurable value at one or more opportunities. A partial sum cannot
stand in for complete production. n_observed counts known contributions including
structural zeros. Missing attribution is opportunities minus observations.

## Provisional denominators

Require both teams known. Equal teams identify offense. On TE and WR offense use
CROSS IN OUT FLAT GO HITCH POST CORNER SLANT SCREEN WHEEL ANGLE COMEBACK DIG FADE SEAM.
Require pass_result in C I IN S R COMPLETE INCOMPLETE INTERCEPTION SACK SCRAMBLE,
including labeled sack and scramble routes. Audit excluded and missing labels
before freezing this set. True/false, Y/N and 1/0 encode flags. Other values
remain unknown (t = -1 in separation summaries).

- yards_per_route sums signed rec_yards over all routes. A verified untargeted
  route with blank yards contributes zero by definition. Other blanks block the
  value. targets_per_route sums true flags over all routes and requires all flags.
- separation_at_throw averages observed separation_at_pass_forward in yards.
  Exposure counts routes. Report target and route fractions and targeted-only
  selection. This is separation when the pass leaves the hand.
- yac_above_expected uses targeted routes with an explicit true reception flag.
  Count receptions and divide summed actual minus expected YAC by complete pairs.
- On defense, coverage_exposure counts DB snap assignments except missing, UNKNOWN,
  NONE, RUSH, BLITZ and NOT_APPLICABLE. Cross-check assignment and team scheme.
  No defender outcome. get_off is median observed DL player_get_off (provisional
  seconds) on explicit pass_rusher flags. Median has no numerator. No pressure
  rate. Neither reception nor pass_rusher appears in the producer inventory.
  Treat those comparisons as unavailable pending verification.

## Joint eligibility

player_eligibility.parquet has one row per player_id, endpoint_id, drill,
baseline and threshold. Includes position, season, opportunity and observation
counts, available, eligible and first exclusion reason. Apply inclusive 20/50/100
opportunity cutoffs separately from observed denominators. Require positive finite
combine_height, combine_weight, forty and ten_yd_split for core. Extended adds
vertical, broad_jump, three_cone and short_shuttle. No imputation.

For FORTY_YARD_DASH and SHORT_SHUTTLE separately require PASS or PARTIAL_REJECTED,
at least one valid attempt and positive finite peak_speed_yd_s_median (yd/s).
Summaries pool years as ALL and also report each class. linked, exposed, measurable,
complete and sensor are cumulative player counts. lost_ columns give differences.
available=false means downstream zeros cannot establish a sample size.

---

## Historical 0.1 draft retained for reference only

# NFL Outcome Contract (DRAFT — Proposed for G2 Review)

- **Contract Version:** `0.1.0-draft`
- **Status:** `PROPOSED` (pending team G1 scope approval, G2 contract sign-off, and raw `player_play.csv` / `games.csv` verification)
- **Owner:** Teammate 2 (NFL Outcomes, Statistics, and ML)
- **Companion Schema:** `contracts/outcomes.schema.json`
- **Upstream Producer Inputs (v1.0.0):**
  - `data/processed/player_index.parquet` (logical SHA-256 expected: `546dfdc3b9258cb6353457cecf825bd0cefcc66da60ed9531e52b8caa4d2368a`)
  - `data/processed/combine_features.parquet` (logical SHA-256 expected: `ab0a24367e0f313dce7b97afa396d5b73a9e164eed672adb5d315ed1464c85a4`)
  - Authorized raw tables: `nfl-big-data-bowl-2027/games.csv`, `nfl-big-data-bowl-2027/player_play.csv` *(currently UNAVAILABLE in this checkout)*

> **Evidence boundary:** This contract is drafted strictly from the producer handoff (`TEAMMATE_2_AGENT_HANDOFF.md`), schemas (`v1.0.0`), and summary audits (`artifacts/summaries/*.json`). No raw `player_play.csv` rows have been inspected in this environment. Field names for receiving yards, targets, receptions, and route eligibility **must** be verified against the authenticated Kaggle data dictionary and actual `player_play.csv` headers before freezing `v1.0.0`.

---

## 1. Primary Proposed Endpoint (Option A — Tight Ends)

| Attribute | Specification |
|---|---|
| **Endpoint ID** | `te_yards_per_route_run_reg` |
| **Football Question** | Among Combine tight ends (`combine_position == 'TE'`), do pre-draft movement characteristics improve prediction of later NFL regular-season receiving efficiency beyond conventional Combine athletic tests? |
| **Permitted Cohort (Primary)** | `combine_results.combine_position == 'TE'` (42 prospects reported by producer; 33 `REG`-linked). |
| **Position Mismatch Policy** | Primary analysis uses `combine_position`. Sensitivity analysis excludes rows where `position_mismatch_flag == True` (1 TE → FB mismatch; 1 WR → TE mismatch). |
| **Aggregation Key** | `["player_id"]` for player-level cross-sectional outcome (and optional secondary `["player_id", "season"]` table with player-grouped CV folds). |
| **Follow-up Window** | Regular-season games only (`games.season_type == 'REG'`). Draft classes 2023, 2024, and 2025 have unequal post-draft seasons (up to 3, 2, and 1 seasons, respectively); report **career-to-date REG** and **rookie-season REG** sensitivity separately. |
| **Source Tables & Keys** | `player_play.csv` joined many-to-one to `games.csv` on `game_id` (verify zero missing games and unique `(game_id, play_id, nfl_id)`). |
| **Outcome Unit** | Yards per eligible route run (`yd / route`). |
| **Numerator** | Sum of attributed receiving yards across all clean, eligible `REG` routes in the window *(exact column name in `player_play.csv` to be confirmed against local data dictionary)*. |
| **Opportunity Denominator** | Count of clean, eligible `REG` route plays (`play_nullified_by_penalty == 'N'` and non-null `route_ran`, excluding duplicate `(game_id, play_id, nfl_id)` rows). **Untargeted eligible routes remain in the denominator.** |
| **Zero-Yard Assignment Rule** | Assign `0` receiving yards only to documented no-gain outcomes or confirmed non-receptions (incompletions / untargeted eligible routes) under the verified play definition. |
| **Missingness & Exclusions** | Distinguish: (a) unknown/null yardage on a targeted play, (b) nullified penalties (`play_nullified_by_penalty != 'N'`), (c) non-`REG` games (`PRE`/`POST`), (d) duplicate play keys, (e) missing/unlinked `game_id`, and (f) zero eligible routes (outcome is `null` / undefined, **never** `0.0`). |
| **Minimum Exposure Threshold (Proposed)** | Primary exploratory threshold: `>= 20` clean eligible `REG` routes (producer reports 29 TE players before joint feature/baseline intersection). Sensitivity thresholds: `>= 50` (23 TEs) and `>= 100` (21 TEs). |
| **Alignment Context (Secondary Only)** | `lined_up_position` (reported TE `REG` counts: `TE`: 3,647; `SLOT_WR`: 2,984; `WR`: 957; `FB`: 107; `RB`: 40). Alignment describes deployment only and **cannot** be used to claim run-blocking performance. |
| **Blocking Claim Status** | **EXCLUDED / UNSUPPORTED.** Available TE rows (`reg_clean_non_route_snaps_in_player_play: 0`) cannot establish NFL run-blocking performance. |

---

## 2. Fallback Scope (Option B — Defensive Backs, Conditional on G1)

| Attribute | Specification |
|---|---|
| **Trigger Condition** | If the joint intersection of TE outcome-eligible players, conventional baseline tests, and candidate Combine features falls below defensible exploratory support (or team G1 decision pivots to DB). |
| **Permitted Cohort** | `combine_results.combine_position == 'DB'` (122 prospects reported; 96 `REG`-linked; 89 / 78 / 71 with ≥20 / ≥50 / ≥100 clean `REG` plays). |
| **Key Requirement Before Adoption** | Clean defensive plays alone cannot establish individual coverage opportunities. A documented individual coverage endpoint and opportunity denominator (e.g., targets/coverage snaps from `player_play.csv` or approved derivation) must be verified before pivoting. |
| **Known Producer Caveat** | Exclude pooled 2024 DB `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` turn measures (early cutoff: median 5.9 s vs. 11.5 s / 10.0 s in adjacent years; 4/50 turns detected vs. 35/35 and 37/37). |

---

## 3. Eligibility Reason Codes

Every row in `data/processed/nfl_outcomes.parquet` (and the eligibility mapping returned to Sidhu for `player_index.parquet`) must carry exactly one primary `eligibility_reason_code`:

| Code | `endpoint_eligible` | Meaning |
|---|---|---|
| `ELIGIBLE` | `true` | Meets cohort rule, `REG` window, clean play QC, and minimum opportunity threshold with valid non-null numerator/denominator. |
| `NOT_IN_COHORT` | `false` | Player's `combine_position` is outside the approved target cohort. |
| `NO_REG_GAMES` | `false` | Player has zero linked `REG` rows (`NON_REG_ONLY` or `UNLINKED`). |
| `ZERO_OPPORTUNITIES` | `false` | Player has `REG` rows but zero clean eligible opportunities (e.g., 0 eligible routes). |
| `BELOW_MIN_EXPOSURE` | `false` | Eligible opportunities `> 0` but `< min_exposure_threshold`. |
| `MISSING_OUTCOME_ATTRIBUTION` | `false` | Required numerator/yardage field is null/unknown on eligible plays beyond allowed tolerance. |
| `DATA_QC_EXCLUDED` | `false` | Quarantined due to duplicate keys, missing `game_id`, or unresolvable schema error. |
| `PENDING_SOURCE_DATA` | `null` | Source `player_play.csv` / `games.csv` unavailable or contract not yet approved. |

---

## 4. Producer Integration Interface (Returned to Sidhu)

Once `execution/prepare_outcomes.py` runs on authorized local CSVs and G2 is approved, Teammate 2 will deliver:
1. A versioned eligibility mapping keyed on `["player_id"]`:
   - `player_id` (int)
   - `outcome_contract_version` (str)
   - `endpoint_id` (str)
   - `endpoint_eligible` (bool or null)
   - `eligibility_reason_code` (enum)
   - `n_reg_clean_opportunities` (int)
2. Distinct eligible counts by cohort (`TE`, `DB`, `DL`) and position-mismatch flag.
3. Teammate 2 will **not** modify `data/processed/player_index.parquet` or `execution/build_player_index.py`.

---

## 5. Pre-Modeling & Leakage Guards

- Exclude all NFL linkage, outcome, draft-outcome, and eligibility columns from predictors.
- When joining `combine_features.parquet` (long table), filter to one `canonical_drill_name` at a time, rename metric columns with the drill prefix, and merge `validate="one_to_one"` on `["player_id"]`.
- For player-season tables, group all seasons of each `player_id` inside the same CV fold.
- Fit all imputation, scaling, and hyperparameter tuning strictly inside training folds.
- Verify: zero-denominator handling, duplicate-play rejection, `REG`-only filtering, deterministic reproducibility, and shuffled-outcome sanity checks.

---
title: NFL Big Data Bowl 2027 | Teammate 2 research handoff
date: 2026-12-18
from: Sidhu — data engineering and movement physics
to: Teammate 2 — NFL outcomes, statistics and ML
status: Ready for consumer review
---

# The Versatility Paradox | Start here

**Your first deliverable is a defensible outcome definition and a count of players who can actually be studied.** Sidhu has built the Combine pipeline. Reuse it. Verify the interface, define regular-season outcomes and prepare the team’s scope decision before fitting models.

**Research question.** Among tight ends (TEs), do movement characteristics measured at the pre-draft Combine improve prediction of later NFL receiving efficiency beyond conventional athletic tests? The original broader idea covered receiving and blocking. The available TE rows cannot establish blocking performance. A narrower receiving study with alignment context is provisional. Defensive backs (DBs) are the fallback. Defensive linemen (DLs) are a feasibility comparison. No position change, endpoint, feature set or predictive finding has been approved.

**Evidence boundary.** This briefing consolidates Sidhu’s verification run `verify-20261218T061724Z` and its 06:32 UTC correction on 18 December 2026. The correction supersedes older rebuild instructions, counts and code fingerprints. All project results below are reported by the producer. Check them against your checkout. This single briefing contains no competition data, implementation or private vault. If it is all you received, draft the contract, list precisely which inputs are unavailable and mark integration pending. Never synthesize real results from summary counts.

## 1. First session checklist

1. Read applicable repository rules and existing Teammate 2 plan, outcome draft, hypothesis registry and relevant directives. Check for equivalent scripts before writing anything. Respect ownership. Do not edit Sidhu’s pipeline, change contracts unilaterally, access credentials, commit, publish or upload restricted data.
2. If authorized Obsidian access exists, read the project current state, handoff ledger and relevant decision notes. Sidhu’s private `.obsidian-memory/` had 27 notes and zero broken links reported. It need not be shared. Use your own approved research notes for decisions, test results, blockers and next action. Search before adding notes. Do not copy raw rows or secrets. Continue with repository evidence if memory is unavailable.
3. Locate the files below. Run the synthetic smoke test first. Compare real output keys, versions and fingerprints if available. Mark the consumer review separately from approval of the research question.
4. Inspect the actual play dictionary and aggregate coverage. Draft `research/outcome_contract.md` using section 5. Agree the inclusion rules before testing associations. Send Sidhu the proposed eligibility interface and return the decision table in section 6.
5. While waiting for approval, work on synthetic tests, the prior-art review with Teammate 3 and the analysis specification. Defer real predictive modeling until G1 scope, G2 contracts and G3 features are approved.

## 2. What Sidhu completed

| Workstream | Reported state and evidence |
|---|---|
| MEM-00 and DATA-00 | Vault initialized. Python 3.11.9 isolated environment, 23 compatible packages. Ignore rules passed 13/13 paths in a scratch Git repository. Actual workspace had no Git repository. Human verification of authenticated Kaggle rules, track and data definitions remains open. |
| DATA-01 | Nine source CSVs inventoried. Final SHA-256 recomputation found zero mismatches. |
| DATA-02 | 510 unique players, no missing or duplicate keys. Six position mismatches flagged. All 510 endpoint eligibility values remain null pending your contract. |
| DATA-03 | TE, DB and DL exposure counts generated. Feasibility schema 1.1.0 separates raw from post-QC coverage. Team decision and endpoint counts remain unset. |
| DATA-04/05 | Motion processing, contracts, feature dictionary, sensitivity checks and 47 QA plots generated. Selected plots reviewed, including one DB transition example per year. Primary features await team approval. |
| DATA-06 | Final run reported 19 tests passed, zero skipped or failed. Scratch rebuild matched both logical hashes and position summaries. Producer smoke test passed. Your independent consumer acknowledgement remains open. |
| DATA-07 | Sidhu supports later corrections, eligibility integration and clean submission reproduction. Teammate 3 owns visuals, notebook and submission. |

### Pipeline scale and decisions

- 463,189 Combine frames comprise 431,094 PLAYER and 32,095 BALL rows. Ball rows share 54 player IDs. Filter entity before grouping. Attempt key uses draft year, event ID, NFL ID, drill type, drill name and attempt. Time identifies the frame within the attempt.
- 6,310 attempts yielded 6,307 valid and three stationary/no-start rejections. Of 4,986 observed player–drill pairs across 53 canonical drills, 4,983 passed and three were entirely invalid. A valid attempt can still lack a measurable turn or recovery.
- Post-QC feasibility now distinguishes 39 raw TE block-explosion participants from 38 valid. Canonical shoulder-adjust coverage is 42 TEs and line-drill coverage is 118 DBs. A Combine blocking drill alone cannot supply an NFL blocking outcome.
- Use Combine position for the reported cohorts. Position changes include one TE to FB, one WR to TE and four DBs to other groups. Document the primary policy and rerun a sensitivity analysis excluding mismatches.
- Of 314,197 player-play rows, 249,269 were regular season, 51,759 preseason and 13,169 postseason. Use the documented game key and `games.season_type == 'REG'`. Check many-to-one cardinality, missing games and unique player–game–play keys. Preserve quoted multiline descriptions and field-specific null handling for NA/null literals.
- Motion measurements use actual timestamps. Nominal 10 Hz means ten frames span 0.9 seconds. Gaps over 0.15 seconds split segments. Five-sample quadratic Savitzky–Golay smoothing precedes signed speed derivatives. Heading changes wrap around 360°. The reported sensor acceleration is unsigned and distance field disagrees with coordinate increments. Neither is used as a direct braking measure. Yard-based units remain subject to authenticated dictionary confirmation.

## 3. Inputs and integration

| Location relative to repository | Use |
|---|---|
| `data/processed/player_index.parquet` | Player spine, cohort and QA. Keep NFL linkage and eligibility columns out of predictors. |
| `data/processed/combine_features.parquet` | Combine-only long table. Apply QC and feature-specific missingness checks before joining. |
| `contracts/player_index.schema.json`, `contracts/features.schema.json` | Producer contracts v1.0.0. Inspect exact names, types, null rules and keys. |
| `research/schema_audit.md`, `research/feature_dictionary.md` | Source mappings, measurement definitions, units, exclusions and aliases. |
| `artifacts/summaries/` | Read `data_inventory.json`, `player_index_audit.json`, `data_feasibility.json`, `combine_features_qc.json`, `physics_sensitivity_audit.json` and `data_run_manifest.json` selectively. |
| `nfl-big-data-bowl-2027/` | Authorized local CSVs. Use players and Combine results for mappings and baseline, games and player_play for outcomes. Combine tracking feeds Sidhu’s pipeline. Career successes and three seasonal game-tracking files are unnecessary for the initial analysis. |
| `DATA_HANDOFF.md`, `REPRODUCIBILITY.md`, `DATA_VALIDATION_REPORT.md`, `TEAM_PENDING_DECISIONS.md` | Team instructions and pending approvals. Resolve conflicts against current code and the final correction. |

### Expected logical fingerprints

| Output | Schema Version | Primary Key | Rows | Distinct Keys | Null Keys | Dup Keys | Logical Hash (SHA-256) | Hashing Method |
|---|---|---|---:|---:|---:|---:|---|---|
| `data/processed/player_index.parquet` | `1.0.0` | `["player_id"]` | 510 | 510 | 0 | 0 | `546dfdc3b9258cb6353457cecf825bd0cefcc66da60ed9531e52b8caa4d2368a` | `sha256(json.dumps(rows, sort_keys=True))` on sorted rows |
| `data/processed/combine_features.parquet` | `1.0.0` | `["player_id", "canonical_drill_name"]` | 4,986 | 4,986 | 0 | 0 | `ab0a24367e0f313dce7b97afa396d5b73a9e164eed672adb5d315ed1464c85a4` | `sha256(json.dumps(rows, sort_keys=True))` on sorted rows |

Use the existing logical hash routine. A byte hash of the Parquet file is a different measurement. If versions diverge, investigate with Sidhu before joining.

### Consumer check

Use the project interpreter and pinned dependencies. Run from the repository root when available.

```bash
.venv/bin/python -m pytest -q tests/test_consumer_smoke.py
```

The synthetic fixture has four players, two TEs and seven feature rows. A naive join produces five TE rows. Selecting GAUNTLET_DRILL first preserves two. For several drills, select each approved drill and feature, rename columns with the drill name, then merge one-to-one. Do not average unlike drills or discard duplicate keys silently.

```python
import pandas as pd

players = pd.read_parquet("data/processed/player_index.parquet")
features = pd.read_parquet("data/processed/combine_features.parquet")
key = ["player_id", "canonical_drill_name"]
assert players.player_id.notna().all() and players.player_id.is_unique
assert features[key].notna().all().all() and not features.duplicated(key).any()
assert features.player_id.isin(players.player_id).all()
metric = "peak_speed_yd_s_median"
mask = features.canonical_drill_name.eq("GAUNTLET_DRILL") & features.n_valid_attempts.gt(0)
one = features.loc[mask, ["player_id", metric]].rename(columns={metric: "gauntlet_peak"})
wide = players[["player_id"]].merge(one, on="player_id", how="left", validate="one_to_one")
assert len(wide) == len(players)
print({"players": len(wide), "available": int(wide.gauntlet_peak.notna().sum())})
```

This is a schema check. Verify column names against the local dictionary. Keep missing values visible. Build targets separately and audit attrition before restricting the cohort. For player-season outcomes, use a many-to-one join to the unique player features and group all seasons of each player in one validation fold.

Only rebuild if artifacts are missing, incompatible or stale. Follow current `REPRODUCIBILITY.md` with private scratch outputs. Correct order is inventory → build_player_index → extract_combine_features → assess_feasibility → audit_physics_sensitivity → tests. The original verification report’s section 5.2 predates this correction.

## 4. Feasibility and candidate measurements

| Stage (Distinct Players) | Denominator / Rule | TE | DB | DL |
|---|---|---:|---:|---:|
| 1. Combine prospects | `players.csv` 1:1 `combine_results.csv` | 42 | 122 | 118 |
| 2. Valid Combine tracking features | `>= 1` row in `combine_features.parquet` with `n_valid_attempts >= 1` | 42 | 122 | 118 |
| 3. Repeated valid attempts | `>= 1` canonical drill with `n_valid_attempts >= 2` | 42 | 122 | 118 |
| 4. Regular-season (`REG`) linked | `>= 1` row in `REG` `player_play.csv` (`games.season_type == 'REG'`) | 33 | 96 | 98 |
| 5. `REG` linked AND valid features | Intersection of stages 2 and 4 | 33 | 96 | 98 |
| 6. Clean `REG` plays (`>=20` / `>=50` / `>=100`) | `play_nullified_by_penalty == 'N'` in `REG` | 29 / 23 / 21 | 89 / 78 / 71 | 95 / 88 / 76 |
| 7. Clean `REG` routes (`>=20` / `>=50` / `>=100`) | Non-null `route_ran` on clean `REG` plays | 29 / 23 / 21 | 0 / 0 / 0 | 0 / 0 / 0 |
| 8. Endpoint-eligible players | Teammate 2 `research/outcome_contract.md` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |

All 7,735 regular-season TE records have a route label. Alignment totals were 3,647 TE, 2,984 slot, 957 WR, 107 FB and 40 RB. Alignment describes deployment. It cannot demonstrate run blocking. Check how many distinct players have enough routes in each proposed alignment. A row count is not an independent sample size.

### Candidate features from the producer

Option A covers TEs and Option B covers DBs. Coverage uses all prospects in that position. Recalculate the joint intersection with eligible outcomes and conventional tests. Repeatability compares attempts, while sensitivity compares processing choices. High smoothing agreement cannot establish repeatability.

| Cohort | Drill & Feature | Formula / Units / Source | Valid / Cohort (Missing %) | Repeatability (`rho`, `N`) | Sensitivity (`sg5` vs `raw` / `sg7` / thresh) |
|---|---|---|---|---|---|
| TE (Opt A) | `FORTY_YARD_DASH`: `peak_speed_yd_s_median` | `max(s_smooth)` (`yd/s`, from `combine_tracking.s`) | `34/42` (`19.0%`) | `rho=0.879` (`N=32`) | `sg5` vs `raw` `rho=0.99999`, `sg7` `0.99999` |
| TE (Opt A) | `GAUNTLET_DRILL`: `peak_speed_yd_s_median` | `max(s_smooth)` (`yd/s`, from `s`) | `41/42` (`2.4%`) | `rho=0.661` (`N=40`) | `sg5` vs `raw` `rho=0.99999`, `sg7` `0.99999` |
| TE (Opt A) | `GAUNTLET_DRILL`: `decel_mag_median_yd_s2_median` | `median(-grad(s_smooth,t))` where `a_smooth<=-0.5` (`yd/s²`, `s,t`) | `41/42` (`2.4%`) | `rho=0.499` (`N=37`) | `sg5` vs `raw` `rho=0.997`, `sg7` `0.995`, `brake -0.3` `0.956` |
| TE (Opt A) | `IN_ROUTE_LEFT`: `decel_mag_median_yd_s2_median` | `median(-grad(s_smooth,t))` where `a_smooth<=-0.5` (`yd/s²`, `s,t`) | `40/42` (`4.8%`) | `N/A` (`3` have `>=2` att) | `sg5` vs `raw` `rho=0.997`, `100%` complete 2023–25 |
| TE (Opt A) | `IN_ROUTE_LEFT`: `speed_retention_ratio_median` | `turn_min_speed / pre_turn_speed` (ratio, `s,dir,t`) | `40/42` (`4.8%`) | `N/A` (`3` have `>=2` att) | `sg5` vs `raw` `rho=0.991`, `rate 20/45` `rho=0.923–0.938` |
| DB (Opt B) | `FORTY_YARD_DASH`: `peak_speed_yd_s_median` | `max(s_smooth)` (`yd/s`, `s`) | `102/122` (`16.4%`) | `rho=0.911` (`N=93`) | `sg5` vs `raw` `rho=0.99999` |
| DB (Opt B) | `BOX_DRILL`: `decel_mag_median_yd_s2_median` | `median(-grad(s_smooth,t))` (`yd/s²`, `s,t`) | `122/122` (`0.0%`) | `N/A` (`3` have `>=2` att) | `sg5` vs `raw` `rho=0.997`, `100%` complete 2023–25 |
| DB (Opt B) | `BOX_DRILL`: `speed_retention_ratio_median` | `turn_min_speed / pre_turn_speed` (ratio, `s,dir,t`) | `122/122` (`0.0%`) | `N/A` (`3` have `>=2` att) | `rate 20/45` `rho=0.923–0.938`, `100%` complete 2023–25 |
| DB (Opt B) | `BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL`: `speed_retention_ratio_median` | `turn_min_speed / pre_turn_speed` (ratio, `s,dir,t`) | `122/122` (`0.0%`) | `N/A` (`2` have `>=2` att) | `rate 20/45` `rho=0.923–0.938`, `100%` complete 2023–25 |
| DB (Opt B) | `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION`: `peak_speed_yd_s_median` | `max(s_smooth)` (`yd/s`, `s`) *(2024 window caveat below)* | `122/122` (`0.0%`) | `rho=0.532` (`N=119`) | `sg5` vs `raw` `rho=0.99999` |

- Treat the 2024 DB 45° transition drill separately. Turns detected for only 4/50 players versus 35/35 and 37/37 in adjacent cohorts. Median recording duration was 5.9 seconds versus 11.5 and 10.0 seconds. Median heading change was 39.5° versus 173.5° and 172°. Evidence suggests early cutoff. Exclude pooled turn measures and check window comparability even for peak speed.
- Avoid primary use of turn duration and 80% recovery time. The former varies with detection thresholds. Of 3,803 recovered turns, 1,304 already met the threshold at time zero. Censored attempts are missing, distinct from genuine zero.
- The TE sprint metric covers 34/42 overall. Do not infer its overlap with 33 regular-season players. The original planning benchmarks of 30 independent players for exploratory modeling and 15 for description are heuristics. With ≥20 clean routes only 29 TEs remain before additional exclusions. Do not relax criteria to reach a preferred result.

## 5. Your research implementation

**Draft the contract before exploring associations.** For each proposed endpoint record the football question, source fields and definitions, outcome unit, numerator, opportunity denominator, exclusions, missingness, window, permitted cohorts, minimum exposure rationale, aggregation key, eligibility reason codes and contract version.

1. For TE, consider receiving yards per eligible route only after confirming complete route coverage and yardage attribution. Count untargeted eligible routes in the denominator. Assign zero receiving yards only to documented no-gain outcomes or confirmed non-receptions under the chosen definition. Distinguish unknown yardage, penalties, duplicates and missing opportunities. No eligible routes means undefined efficiency. Use comparable follow-up across draft classes.
2. Treat alignment as secondary context. If TE support is insufficient, propose a DB question with a documented individual coverage outcome and denominator. Clean defensive plays alone cannot establish coverage opportunities. Record the team’s G1 choice in the agreed decision file. Do not pivot silently.
3. Own `research/outcome_contract.md`, `contracts/outcomes.schema.json` and `execution/prepare_outcomes.py`. Produce private `data/processed/nfl_outcomes.parquet` with IDs, window, numerator, denominator, endpoint, eligibility and exclusions. Give Sidhu the versioned eligibility mapping and distinct counts for integration. Leave his player index unchanged.
4. At G2 approve table keys and definitions. At G3 freeze the endpoint, conventional baseline, proposed 3–5 physical features subject to sample support, selection rules, split strategy, loss and meaningful improvement threshold in `research/hypothesis_registry.md`. Record any approved reduction in complexity. Keep future snaps, draft outcomes and NFL results out of pre-draft inputs.
5. After approval, compare conventional-only, sensor-only and combined models on identical players and folds. Prefer simple regularized models. Fit preprocessing and tuning inside training folds. For continuous efficiency consider player-level MAE and report baseline MAE minus combined MAE, paired player-level uncertainty and influential-player sensitivity. Preserve out-of-fold predictions privately. Test leakage guards, zero denominators, duplicate plays, season filtering, reproducibility and shuffled outcomes. Report null findings honestly.
6. Own `execution/fit_baselines.py`, `execution/validate_models.py`, `contracts/evaluation.schema.json`, `artifacts/summaries/model_results.json` and `research/limitations.md`. Give Teammate 3 approved aggregates, sample counts, exclusions, uncertainty and traceable claims. Coordinate prior-art review before asserting novelty.

## 6. Return this checkpoint after session one

| Decision or check | Evidence to return |
|---|---|
| Consumer review | Versions, commands, observed test results, actual join counts and mismatches |
| Proposed outcome | Contract path, exact definition, window, missingness and threshold rationale |
| G1 feasibility | By cohort, unique players with outcome, each feature, baseline and their joint intersection. Include exclusions and alignment support. |
| G2/G3 | Contracts reviewed, nominated features, measurement risks and outstanding approvers |
| Next action | Owner, blocker, next command and memory update status |

Use VERIFIED, PROPOSED, BLOCKED or UNAVAILABLE per item. Keep the current outcome, scope and feature approval fields pending until real decisions exist. Check the [competition data dictionary](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) and [rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules) through authorized access before sharing artifacts.

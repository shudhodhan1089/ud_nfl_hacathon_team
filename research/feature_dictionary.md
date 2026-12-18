---
title: Combine Feature Dictionary (v1.0.0)
version: 1.0.0
owner: Teammate 1 (Data Engineering and Movement Physics)
status: READY_FOR_G3_FREEZE
updated_utc: 2026-12-18T03:18:00Z
---

# Feature Dictionary — `combine_features.parquet` (`v1.0.0`)

## 1. Grain, Keys, and Pipeline Invariants
- **Output artifact:** `data/processed/combine_features.parquet` (`4,986` observed `(player_id, canonical_drill_name)` rows across `510` players and `53` canonical drills; **not** a Cartesian product).
- **Schema contract:** `contracts/features.schema.json` (`v1.0.0`, validated via `jsonschema` Draft 2020-12).
- **Primary key:** `(player_id, canonical_drill_name)` — unlike drills are **never** combined.
- **Entity & input scope:** Filtered strictly to `entity_type == 'PLAYER'` (`32,095` `BALL` rows excluded). Computed solely from `players.csv`, `combine_results.csv`, and `combine_tracking.csv` (`outcome_data_accessed: false`).
- **Drill aliases (`DRILL_ALIASES`):** `OVER_THE_SHOULDER_ADJUST -> OVER_SHOULDER_ADJUST`, `LINE -> LINE_DRILL`, `PASS_PRO-MIRROR_DRILL -> PASS_PRO_MIRROR_DRILL` (`0` intra-player collisions verified).
- **Aggregation across valid attempts:** Median (`*_median`) across `valid_attempt == True` attempts, plus interquartile range (`*_iqr = q75 - q25`) when `n_valid_attempts >= 2` (`NULL` when `< 2`).
- **Units, smoothing, and gap policy:**
  - Coordinates `(x, y)` in yards (`yd`); `dis` excluded (`median 0.221` vs `hypot(dx, dy) 0.501 yd`); sensor `a` excluded (`0%` negative — unsigned magnitude).
  - Actual elapsed `dt` from sorted ISO timestamps (`10 Hz` nominal `0.1 s`; `0` gaps observed in real data, `> 0.15 s` splits into contiguous segments without bridging; `DUPLICATE_CONFLICT` quarantines attempt).
  - Speed `s_smooth` uses offline zero-phase Savitzky-Golay (`window=5` / `0.5 s`, `polyorder=2`, `mode='interp'`) on segments `>= 10` frames (`>= 0.9 s` elapsed across 9 intervals at `10 Hz`). Signed tangential acceleration `a_smooth = np.gradient(s_smooth, t)`.

---

## 2. Complete Per-Feature Specification (`12` Required Attributes)

Common across all attempt-derived numeric features:
- **Source columns:** `combine_tracking.csv` (`time`, `x`, `y`, `s`, `dir`, `entity_type`, `drill_name`, `attempt`, `event_id`, `draft_year`, `nfl_id`).
- **Aggregation method:** Median across valid attempts (`*_median`), plus IQR (`*_iqr`) for `peak_speed_yd_s`, `burst_accel_p80_yd_s2`, `decel_mag_median_yd_s2`, and `speed_retention_ratio` when `n_valid_attempts >= 2`.
- **Quality flags:** Row-level `quality_flag` in `{PASS, PARTIAL_REJECTED, ALL_INVALID}`; attempt-level `rejection_reasons` (`STATIONARY_OR_NO_START`, `TOO_SHORT`, `DUPLICATE_CONFLICT`, `NON_FINITE_FRAMES`).

### 2.1 `duration_s_median`
- **Mathematical definition:** $t_{N-1} - t_0$ on the longest contiguous valid segment.
- **Physical interpretation:** Total active/recorded time window of the Combine drill attempt.
- **Unit:** Seconds (`s`).
- **Applicable drills:** All `53` canonical drills.
- **Validity conditions:** Segment has `>= 10` finite frames and `max(s_smooth) >= 1.0 yd/s`.
- **Missingness policy:** `NULL` if all attempts quarantined/rejected.
- **Reliability evidence (`LOCAL_VERIFIED`):** `6,307 / 6,310` attempts valid; exposes 2024 DB `BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` truncation (`5.9 s` vs `11.5 s`/`10.1 s`).
- **Known limitations:** Includes pre-start staging or post-finish coast-down depending on NFL Combine clip boundaries.

### 2.2 `path_length_yd_median`
- **Mathematical definition:** $\sum_{i=1}^{N-1} \sqrt{(x_i - x_{i-1})^2 + (y_i - y_{i-1})^2}$ over contiguous frames.
- **Physical interpretation:** Total horizontal ground distance covered during the valid segment.
- **Unit:** Yards (`yd`).
- **Applicable drills:** All `53` canonical drills.
- **Validity conditions:** Valid contiguous segment (`>= 10` frames, `peak_speed >= 1.0 yd/s`).
- **Missingness policy:** `NULL` if all attempts invalid.
- **Reliability evidence:** `hypot(dx, dy)` closely matches `s * dt` (`0.5011` vs `0.5063 yd` median step).
- **Known limitations:** Varies with clip start/end boundary; compare only within identical drill.

### 2.3 `net_displacement_yd_median`
- **Mathematical definition:** $\sqrt{(x_{N-1} - x_0)^2 + (y_{N-1} - y_0)^2}$.
- **Physical interpretation:** Straight-line Euclidean distance between segment start and end points.
- **Unit:** Yards (`yd`).
- **Applicable drills:** All `53` canonical drills.
- **Validity conditions:** Valid contiguous segment.
- **Missingness policy:** `NULL` if all attempts invalid.
- **Reliability evidence:** `100%` populated on valid attempts (`6,307 / 6,307`).
- **Known limitations:** Near zero on out-and-back drills (`SHORT_SHUTTLE`, `THREE_CONE_DRILL`).

### 2.4 `path_efficiency_median`
- **Mathematical definition:** $\text{net\_displacement\_yd} / \text{path\_length\_yd}$.
- **Physical interpretation:** Directness of trajectory (`1.0` = straight line; near `0` = out-and-back).
- **Unit:** Dimensionless ratio in `[0, 1]`.
- **Applicable drills:** Within homogeneous linear or single-cut drills only (`FORTY_YARD_DASH`, `LINE_DRILL`, `IN_ROUTE_LEFT`); **do not compare across unlike drill geometries**.
- **Validity conditions:** `path_length_yd > 1e-6`.
- **Missingness policy:** `NULL` if `path_length_yd <= 1e-6` (`ZERO_DENOMINATOR`) or invalid attempt.
- **Reliability evidence:** Median `1.00` on `FORTY_YARD_DASH` / `LINE_DRILL`, `0.04–0.06` on shuttle/3-cone.
- **Known limitations:** Sensitive to clip start/end truncation; never a universal quality score across drills.

### 2.5 `peak_speed_yd_s_median` & `raw_peak_speed_yd_s_median` (`+ peak_speed_yd_s_iqr`)
- **Mathematical definition:** $\max_i s_{\text{smooth}}(t_i)$ (and unsmoothed $\max_i s(t_i)$).
- **Physical interpretation:** Maximum horizontal running speed achieved during the drill attempt.
- **Unit:** Yards per second (`yd/s`).
- **Applicable drills:** All `53` canonical drills.
- **Validity conditions:** `>= 10` frames and `peak_speed >= 1.0 yd/s`.
- **Missingness policy:** `NULL` if `ALL_INVALID`; `*_iqr` is `NULL` when `n_valid_attempts < 2`.
- **Reliability evidence (`LOCAL_VERIFIED`):** `sg5` vs `raw` `rho = 0.99999` (median diff `0.002 yd/s`); `sg5` vs `sg7` `rho = 0.99999`. Highest within-player repeatability: `DL|FORTY` `rho=0.972`, `DB|FORTY` `rho=0.911`, `TE|FORTY` `rho=0.879`, `TE|GAUNTLET` `rho=0.661`, `TE|CORNER_ROUTE` `rho=0.619`.
- **Known limitations:** `DL|SHORT_ZONE_BREAKS` (`rho=0.209`) pools unlike break directions across attempts.

### 2.6 `p90_speed_yd_s_median`
- **Mathematical definition:** 90th percentile of `s_smooth` across segment frames.
- **Physical interpretation:** Sustained high-end speed level across the drill, less sensitive to a single frame peak.
- **Unit:** Yards per second (`yd/s`).
- **Applicable drills:** All `53` canonical drills.
- **Validity conditions:** Valid attempt (`>= 10` frames, `peak_speed >= 1.0 yd/s`).
- **Missingness policy:** `NULL` if `ALL_INVALID`.
- **Reliability evidence:** `100%` populated on valid attempts (`6,307 / 6,307`).
- **Known limitations:** Influenced by proportion of low-speed staging frames in the clip.

### 2.7 `burst_accel_p80_yd_s2_median` & `raw_burst_accel_p80_yd_s2_median` (`+ burst_accel_p80_yd_s2_iqr`)
- **Mathematical definition:** $Q_{0.80}(\{a_{\text{smooth}}(t_i) : t_{\text{start}} \le t_i \le \min(t_{\text{start}} + 1.5\,\text{s}, t_{\text{peak}}),\; a_{\text{smooth}}(t_i) > 0.1\})$, where $t_{\text{start}}$ is the first frame with $s_{\text{smooth}} \ge 1.0\,\text{yd/s}$.
- **Physical interpretation:** Early-phase positive acceleration burst without single-frame derivative spikes.
- **Unit:** Yards per second squared (`yd/s^2`).
- **Applicable drills:** Sprint, release, and transition drills (`FORTY_YARD_DASH`, `GAUNTLET_DRILL`, `IN_ROUTE_LEFT`, `FLAT_ROUTE_LEFT`, `BOX_DRILL`, `BACK_PEDAL_*`).
- **Validity conditions:** `>= 3` qualifying positive-acceleration frames inside the early burst window.
- **Missingness policy:** `NULL` + `burst_reason` (`INSUFFICIENT_PHASE` or `STATIONARY_OR_NO_START`).
- **Reliability evidence (`LOCAL_VERIFIED`):** `6,292 / 6,307` attempts populated; `sg5` vs `raw` `rho=0.997` (median diff `0.024 yd/s^2`), `sg5` vs `sg7` `rho=0.996`. Moderate within-player repeatability on straight/structured starts (`DL|FORTY` `rho=0.682`, `DB|FORTY` `rho=0.349`, `TE|FORTY` `rho=0.328`), **unreliable on `TE|CORNER_ROUTE` (`rho=-0.014`) and `TE|GAUNTLET_DRILL` (`rho=0.137`)**.
- **Known limitations:** Sensitive to clip start speed (`1.0 yd/s` gate) and 10 Hz temporal discretization over the initial `1.5 s`.

### 2.8 `decel_mag_median_yd_s2_median` (`+ decel_mag_median_yd_s2_iqr`)
- **Mathematical definition:** $\operatorname{median}(\{-a_{\text{smooth}}(t_i) : i \ge i_{\text{start}},\; a_{\text{smooth}}(t_i) \le -0.5,\; s_{\text{smooth}}(t_i) \ge 0.5\})$.
- **Physical interpretation:** Typical signed braking magnitude during active deceleration phases.
- **Unit:** Yards per second squared (`yd/s^2`, nonnegative magnitude of negative signed tangential acceleration).
- **Applicable drills:** Route-break, agility, and reaction drills (`IN_ROUTE_LEFT`, `HOOK_ROUTE_RIGHT`, `GAUNTLET_DRILL`, `BOX_DRILL`, `BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL`, `THREE_CONE_DRILL`, `SHORT_SHUTTLE`). Not informative on straight sprints (`FORTY_YARD_DASH` rarely decelerates).
- **Validity conditions:** `>= 3` braking frames (`a_smooth <= -0.5 yd/s^2`) and `peak_speed >= 2.0 yd/s`.
- **Missingness policy:** `NULL` + `decel_reason` (`INSUFFICIENT_PHASE`).
- **Reliability evidence (`LOCAL_VERIFIED`):** `4,868 / 6,307` attempts; `sg5` vs `raw` `rho=0.997` (median diff `0.021 yd/s^2`), `sg5` vs `sg7` `rho=0.995`, brake threshold `-0.5 vs -0.3` `rho=0.956` (`-0.5 vs -1.0` `rho=0.845`). Within-player repeatability: `TE|SHORT_SHUTTLE` `rho=0.745`, `TE|GAUNTLET_DRILL` `rho=0.499` (`N=37`), `DB|LINE_DRILL` `rho=0.536`, `DB|BACK_PEDAL_45` `rho=0.311`; **near-zero in `TE|CORNER_ROUTE` (`rho=-0.078`)**.
- **Known limitations:** Pools all active braking phases in a rep; does not distinguish intentional cut braking from post-drill slowdowns if present before clip end.

### 2.9 `total_active_turn_deg_median`
- **Mathematical definition:** $\sum_{i : \min(s_{\text{smooth},i}, s_{\text{smooth},i-1}) \ge 0.5} |\Delta \theta_i|$, where $\Delta\theta_i = ((\theta_i - \theta_{i-1} + 180) \bmod 360) - 180$.
- **Physical interpretation:** Cumulative absolute heading change while moving above the `0.5 yd/s` noise floor.
- **Unit:** Degrees (`deg`).
- **Applicable drills:** All `53` canonical drills.
- **Validity conditions:** Valid active segment.
- **Missingness policy:** `0.0` if stationary; `NULL` if `ALL_INVALID`.
- **Reliability evidence:** Cleanly separates linear sprints (`~16–18°`) from 90° routes (`~209°`), hook routes (`~309°`), and box/3-cone (`~423–693°`).
- **Known limitations:** Accumulates small lateral path weave on longer drills; depends on clip duration.

### 2.10 `turn_duration_s_median` *(EXPLORATORY ONLY — EXCLUDED FROM PRIMARY)*
- **Mathematical definition:** $t_{c_e} - t_{c_s}$ for the primary contiguous turning cluster (`|dtheta/dt| >= 30 deg/s`, bridged gaps `<= 3` frames, net cluster `|sum(dtheta)| >= 30 deg`, `pre_speed >= 2.0 yd/s`, excluding trailing coast-down past `85%` duration when `post_speed < 2.0`).
- **Physical interpretation:** Elapsed time across the primary detected direction change.
- **Unit:** Seconds (`s`).
- **Applicable drills:** Cutting/reaction drills (`IN_ROUTE_LEFT`, `FLAT_ROUTE_LEFT`, `HOOK_ROUTE_RIGHT`, `GAUNTLET_DRILL`, `BOX_DRILL`, `BACK_PEDAL_90`).
- **Validity conditions:** Primary turn event `>= 30 deg` detected.
- **Missingness policy:** `NULL` + `turn_reason` (`NO_TURN_EVENT`).
- **Reliability evidence (`LOCAL_VERIFIED`):** `3,962 / 6,307` attempts. **Threshold-sensitive:** `turn_rate 30 vs 20 deg/s` gives `rho=0.801` (`p95 diff = 1.70 s`); `30 vs 45 deg/s` gives `rho=0.761` (`p95 diff = 1.20 s`), with outliers up to `10.6 s`.
- **Known limitations:** **Excluded from primary recommended candidates** because cluster duration boundaries shift substantially with angular-rate threshold.

### 2.11 `speed_retention_ratio_median` (`+ speed_retention_ratio_iqr`)
- **Mathematical definition:** $\min_{i \in [c_s, \min(N-1, c_e+3)]} s_{\text{smooth}}(t_i) / \max_{j \in [\max(0, c_s-10), c_s]} s_{\text{smooth}}(t_j)$ at the primary turn cluster.
- **Physical interpretation:** Fraction of pre-turn running speed preserved through the apex of the cut (`1.0` = no speed loss; near `0` = full stop/plant).
- **Unit:** Dimensionless ratio in `(0, 1]`.
- **Applicable drills:** Cutting/route/reaction drills (`IN_ROUTE_LEFT`, `FLAT_ROUTE_LEFT`, `HOOK_ROUTE_RIGHT`, `GAUNTLET_DRILL`, `BOX_DRILL`, `BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL`, `W_DRILL`).
- **Validity conditions:** Primary turn detected with `pre_turn_speed >= 2.0 yd/s`.
- **Missingness policy:** `NULL` + `turn_reason` (`NO_TURN_EVENT`, `ZERO_DENOMINATOR`).
- **Reliability evidence (`LOCAL_VERIFIED`):** `sg5` vs `raw` `rho=0.991` (median diff `0.002`), `sg5` vs `sg7` `rho=0.954`, `turn_rate 30 vs 20` `rho=0.923`, `30 vs 45` `rho=0.938` (median diff `0.0`). `100%` complete in `TE|IN_ROUTE_LEFT` (`40/40`), `TE|GAUNTLET` (`41/41`), `DB|BOX_DRILL` (`122/122`), `DB|BACK_PEDAL_90` (`122/122`). Within-player `TE|GAUNTLET` `rho=0.319`.
- **Known limitations:** **`2024` `DB|BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` is truncated (`5.9 s` vs `10.1–11.5 s`, only `4/50` turns detected vs `35/35` in 2023 and `37/37` in 2025)** — do not pool `2024` DB turns on that drill. `DL|SHORT_ZONE_BREAKS` mixes different break directions across attempts (`rho=-0.259`).

### 2.12 `reaccel_1s_delta_yd_s_median`
- **Mathematical definition:** $s_{\text{smooth}}(t_{\text{turn\_min}} + 1.0\,\text{s}) - s_{\text{smooth}}(t_{\text{turn\_min}})$.
- **Physical interpretation:** Net speed gained during the first `1.0 s` exiting the turn apex.
- **Unit:** Yards per second (`yd/s`).
- **Applicable drills:** Post-turn sprint drills (`IN_ROUTE_LEFT`, `FLAT_ROUTE_LEFT`, `BOX_DRILL`, `BACK_PEDAL_90`). Not suited for `HOOK_ROUTE_RIGHT` (players stop after catch).
- **Validity conditions:** Primary turn detected and at least `1.0 s` of valid frames remain after `t_turn_min`.
- **Missingness policy:** `NULL` + `reaccel_reason` (`NO_TURN_EVENT` or `CENSORED`/`PARTIAL_CENSORED_1S`).
- **Reliability evidence:** `3,820 / 6,307` attempts; `sg5` vs `raw` `rho=0.991` (median diff `0.013 yd/s`), `turn_rate` `rho=0.894`.
- **Known limitations:** Can be negative (`p01 = -1.19 yd/s`) when a drill ends in deceleration (e.g., `HOOK_ROUTE_RIGHT` / post-catch stop).

### 2.13 `time_to_recover_80pct_s_median` *(EXPLORATORY ONLY — EXCLUDED FROM PRIMARY)*
- **Mathematical definition:** Earliest $t - t_{\text{turn\_min}} \ge 0$ where $s_{\text{smooth}}(t) \ge 0.80 \cdot v_{\text{pre\_turn}}$.
- **Physical interpretation:** Time required to regain 80% of pre-turn speed after the turn minimum.
- **Unit:** Seconds (`s`).
- **Applicable drills:** Deep-cut drills where `speed_retention_ratio < 0.80` (`BOX_DRILL`, `IN_ROUTE_LEFT` in 2024–25).
- **Validity conditions:** Primary turn detected and `0.80 * v_pre_turn` reached before segment end.
- **Missingness policy:** `NULL` + `reaccel_reason` (`CENSORED`, never `0.0` when unreached!).
- **Reliability evidence (`LOCAL_VERIFIED`):** **`1,304 / 3,803` (`34.3%`) recovered attempts equal `0.0 s`** because `speed_retention_ratio >= 0.80` (player never dropped below 80%!).
- **Known limitations:** **Excluded from primary linear candidates** due to severe zero-inflation spike whenever turns are shallow (`speed_retention_ratio >= 0.80`).

---

## 3. Recommended 3–5 Primary Movement Candidates for Teammate 2 G3 Freeze
Ranked strictly by Phase 4 measurement reliability, threshold stability, cross-cohort consistency, and sample completeness (**zero NFL outcome inspection**):

### Option A — If G1 Signs Narrowed TE Receiving + Alignment
1. **`FORTY_YARD_DASH` -> `peak_speed_yd_s_median`** (`34/42` TEs, `32 >= 2` att, `rho=0.879`, baseline linear ceiling).
2. **`GAUNTLET_DRILL` -> `peak_speed_yd_s_median`** (`41/42` TEs, `40 >= 2` att, `rho=0.661`, consistent 2023–2025).
3. **`GAUNTLET_DRILL` -> `decel_mag_median_yd_s2_median`** (`41/42` TEs, `37 >= 2` att, `rho=0.499`, smooth-stable `rho=0.997`).
4. **`IN_ROUTE_LEFT` -> `decel_mag_median_yd_s2_median`** (`40/42` TEs, `100%` complete 2023–2025, captures 90° route braking).
5. **`IN_ROUTE_LEFT` -> `speed_retention_ratio_median`** (`40/42` TEs, `100%` complete 2023–2025, threshold-stable `rho=0.923–0.938`).

### Option B — If G1 Signs Pivot to DB Fallback
1. **`FORTY_YARD_DASH` -> `peak_speed_yd_s_median`** (`102/122` DBs, `93 >= 2` att, `rho=0.911`).
2. **`BOX_DRILL` -> `decel_mag_median_yd_s2_median`** (`122/122` DBs, `100%` consistent `7.1–7.6 s` across 2023–2025).
3. **`BOX_DRILL` -> `speed_retention_ratio_median`** (`122/122` DBs, `100%` complete across 2023–2025).
4. **`BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL` -> `speed_retention_ratio_median`** (`122/122` DBs, `100%` complete across 2023–2025).
5. **`BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION` -> `peak_speed_yd_s_median`** (`122/122` DBs, `119 >= 2` att, `rho=0.532`; **avoid turn/retention on this drill due to 2024 truncation**).

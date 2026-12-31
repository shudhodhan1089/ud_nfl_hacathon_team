# Beyond the Stopwatch: When Does Combine Speed Translate to NFL Performance?

**NFL Big Data Bowl 2027** · Wide receivers · 2023–2025

[Open the executed notebook](submission/final_analysis.ipynb) · [Kaggle submission](#kaggle-submission) · [Research report](#executive-summary) · [Run locally](#run-locally)

**Scouting takeaway** · Combine speed translates most clearly on vertical routes. Adding sensor speed to conventional tests increased target-rate prediction error by 1.87%. The smaller gains for separation and game speed remain uncertain.

## Kaggle submission

> **Publication checklist** · The notebook was executed locally. No submission has been published from this workspace.

1. **Verify access.** Open the [competition](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027), check the live [rules](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules) and [submission requirements](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/overview/submission-requirements), and confirm the deadline and sharing permissions.
2. **Run the notebook.** Import [final_analysis.ipynb](submission/final_analysis.ipynb) into Kaggle and attach the official competition data. Run all cells in a fresh session. Check for 57 players, 12,712 valid windows and eight figures. Save the successful version.
3. **Create the writeup.** Use the title at the top of this page. Copy from **Executive summary** through **Reproduce the analysis** below. The report contains 1,319 words and eight figures, within the published limits of 2,000 words and fewer than ten tables or figures.
4. **Embed the visuals.** Upload the eight [PNG files](submission/figures/) in report order. Replace relative GitHub image links with Kaggle media and keep the captions.
5. **Publish and submit.** Attach the public notebook, preview the writeup, submit it and verify its status. Keep private inputs and intermediate tables out of public uploads.

---

<!-- BEGIN KAGGLE WRITEUP -->

## Executive summary

A fast forty carries onto the field most clearly when receivers have room to run. Among 57 rookie wide receivers, Combine sprint speed correlated with typical game speed on vertical routes (r = .435). The relationship was weaker on short routes (r = .133). Yet on vertical routes, the same Combine measurement had almost no association with separation at the throw (r = −.024).

That distinction matters on draft day. Adding sensor speed to height, weight, forty time and ten-yard split **increased target-rate prediction error by 1.87%**. Small reductions in separation and game-speed error were uncertain. Use the sensor to focus film review on how a receiver runs particular routes. This evidence gives little reason to raise a target projection on sprint speed alone.

## Why look beyond the forty?

The stopwatch tells us how quickly a prospect finishes a sprint. Tracking tells us how fast he runs near the top of that sprint. A receiver running a hitch may have to slow down before a faster teammate on a go route has finished accelerating. How much of that measured speed appears before the quarterback releases the ball? And does knowing it improve forecasts of who earns targets or creates space?

![Research design](submission/figures/workflow.png)

*Figure 1. Only Combine measurements enter the prediction models. Game movement and separation are compared retrospectively.*

## Who made the sample?

We linked NFL Big Data Bowl 2027 Combine and regular-season tracking to rookie player-play records for 2023–25. Of 107 Combine WRs, 27 lacked a linked rookie regular-season game, 17 more ran fewer than 50 eligible routes, five more lacked conventional tests and one lacked a valid sprint measurement. We retained one Combine WR listed at TE. The three classes contributed 21, 20 and 16 players.

![First-failure eligibility funnel](submission/figures/eligibility.png)

*Figure 2. Each exclusion counts once. The final cohort represents receivers who earned playing time.*

Eligible routes required a non-nullified offensive play, a recognized route and a qualifying pass result, including sacks and scrambles. We counted 2,572 targets on 14,579 routes. Each player's target rate used all his eligible routes. His mean separation used observed throws only, covering 12,724 routes across the cohort.

## Can we measure sprint speed reliably?

We smoothed contiguous tracking speeds with a five-frame quadratic filter and took the 90th percentile (P90) within each valid forty attempt. A player's Combine P90 was the median across attempts. This captures sustained high speed while limiting the influence of a single peak frame.

Across 82 receivers with two valid attempts, P90 showed strong absolute agreement (ICC .893, 95% interval .830 to .933). Initial burst acceleration was much less repeatable (ICC −.052). Repeatability answers a measurement question. Predictive value requires a separate test.

![Agreement within the Combine session](submission/figures/reliability.png)

*Figure 3. Paired attempts across the full WR pool. Bars show 95% bootstrap intervals. A negative ICC estimate indicates poor agreement.*

## What carries into a game?

We joined tracking by game, play and player, then measured movement from snap through forward pass. Every player remained. Of 14,579 routes, 1,824 lacked a forward event, 34 lacked tracking, four lacked a snap, three failed physical bounds, one had multiple forward events and one failed the coordinate-speed check.

For each of the **12,712 valid windows**, we calculated P90 using the same speed units and smoothing rule. Each receiver's median route P90 represented his typical game speed. It correlated positively with Combine P90 (Pearson r = .404, 95% interval .212 to .578, Spearman ρ = .440). Faster forty times also corresponded to faster routes (r = −.340, interval −.491 to −.159, ρ = −.344).

![Combine and game P90](submission/figures/scatter.png)

*Figure 4. Players with similar sprint speeds still ran at different typical speeds before the throw.*

## Which routes show the strongest translation?

All valid windows had a family label. **65 lacked separation** at release, leaving 12,647 for the exploratory family comparisons. We used each player's median speed and mean separation on the same observed throws. All 57 had at least five such routes in each family.

- **Vertical** included GO, POST, CORNER and WHEEL. Of 4,981 valid windows, 4,953 had separation.
- **Breaking** included CROSS, IN, OUT and ANGLE. Of 4,240 valid windows, 4,213 had separation.
- **Short** included HITCH, SLANT, FLAT and SCREEN. Of 3,491 valid windows, 3,481 had separation.

![Correlations by route family](submission/figures/forest.png)

*Figure 5. The same players appear in all three rows. We tested the differences by resampling players together across families.*

Vertical translation exceeded short by .301 in Pearson r (95% interval .070 to .583, adjusted p = .041). The rank difference agreed (Δρ = .406, adjusted p = .022). Breaking routes fell between them (r = .323). Neither difference involving breaking routes was clear.

The separation results tell a different story. On breaking routes, both Combine and game P90 correlated positively with separation (r = .362 and .337, adjusted p = .022 and .026). Vertical Combine speed showed little association with separation. On short routes the Combine association depended on the statistic (Pearson adjusted p = .038, Spearman adjusted p = .057). These comparisons cannot separate speed from scheme, coverage or timing.

## Would the sensor change a forecast?

Our prespecified primary comparison tested targets per route, with separation secondary. Game speed was an exploratory extension. We held out each player once, standardized inputs on the remaining players and fit Ridge regression with penalty 1. We also evaluated a training-mean baseline and a sensor-only model.

![Paired changes in prediction error](submission/figures/prediction.png)

*Figure 6. Positive values favor adding P90. Intervals resample paired player errors while holding fitted predictions fixed.*

- **Target rate** mean absolute error rose from 4.776 to 4.865 percentage points. Relative gain was −1.87% (95% interval −2.87% to −1.06%). The training mean performed best at 4.353 points.
- **Separation** error fell from .3234 to .3191 yd. The 1.33% gain ranged from −4.99% to 7.44%.
- **Game speed** error fell from .2410 to .2371 yd/s. The 1.62% gain ranged from −4.93% to 7.82%.

We weighted players equally and used 2,000 player bootstrap draws for pointwise 95% intervals. Benjamini–Hochberg adjustments covered the 24 original exploratory tests and, separately, all 28 extension tests.

## How should scouts use this?

The median receiver reached **62.7%** of his Combine P90 on a typical route. We calculated each player's ratio before taking the median. Game P90 ranged from 5.96 to 7.90 yd/s, Combine P90 from 10.43 to 11.66 yd/s. Ratios ranged from 54.7% to 69.5%. We imposed no ceiling.

![Distribution of player ratios](submission/figures/utilization.png)

*Figure 7. The middle half spans 61.2% to 64.5%. Route assignments, release timing and measurement noise all affect this ratio.*

For a fast prospect projected to stretch the field, review vertical tape for how much runway he gets and when the ball comes out. For a receiver projected into a short passing game, review the timing of stops and breaks before interpreting low utilization. A low ratio alone cannot diagnose inefficient movement.

![Three recorded pre-throw trajectories](submission/figures/paths.png)

*Figure 8. One actual route per label, selected closest to its label's median duration with ties resolved by game, play and player ID. The open circle marks the snap. Filled circles mark release. The throw can precede the named break.*

## Limitations and conclusion

These receivers survived testing and playing-time filters. The sample excludes many draft prospects. Overlapping training folds leave uncertainty about future classes, and the error intervals omit refitting variation. Route labels approximate intent. Observed throws can differ systematically from missing ones. No causal conclusion follows.

**Combine speed helps describe how rookies move, especially on vertical routes. It did not consistently improve projections of targets or separation.** Keep speed and receiving opportunity distinct on the scouting report.

## Reproduce the analysis

Attach the NFL Big Data Bowl 2027 competition files to the accompanying notebook and run all cells in order. It rebuilds the cohort, measurements, models, uncertainty estimates and eight figures from the original CSVs using seed 2027.

<!-- END KAGGLE WRITEUP -->

---

## Run locally

The [standalone notebook](submission/final_analysis.ipynb) contains the analysis code and rendered figures. For a single-file workflow, open it in Jupyter and run all cells with the authorized CSVs available. The GitHub project also includes the modular pipeline and tests.

Place the following files together in a local folder named `nfl-big-data-bowl-2027/` at the repository root.

- Combine data · `combine_results.csv` and `combine_tracking.csv`
- Games and participation · `games.csv` and `player_play.csv`
- Movement · `game_tracking_2023.csv`, `game_tracking_2024.csv` and `game_tracking_2025.csv`

From the repository root with Python 3.10, create and activate an environment.

~~~powershell
py -3.10 -m venv .venv
.venv/Scripts/Activate.ps1
~~~

On macOS or Linux use the following instead.

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
~~~

Then install dependencies, run the tests and execute the saved notebook.

~~~bash
python -m pip install -r requirements.txt
python -m pytest -q -rs
python -m execution.run_submission --run
~~~

The runner refreshes notebook outputs and the eight figures. The notebook uses seed 2027 and reads game data in chunks of 200,000 rows. Integration tests requiring private processed files may skip on a fresh clone.

<details>
<summary>Research audit and developer reference</summary>

The [registry](research/hypothesis_registry.md) distinguishes the original prediction question from the exploratory movement extension. See the [feature dictionary](research/feature_dictionary.md), [schema audit](research/schema_audit.md) and [outcome definitions](research/outcome_contract.md) for technical details.

**Denominator check.** All 12,712 valid windows had a route family. Missing separation removed 28 vertical, 27 breaking and 10 short routes. The same 12,647 paired observations follow from 12,724 observed separations minus 77 invalid or unavailable movement windows. The earlier listed-WR sensitivity also counted 12,647 observations but included only 56 players.

**Maintenance.** The modular implementation lives in execution/ and src/. Contracts and synthetic test fixtures support validation without sharing competition inputs. To rebuild the notebook from the source templates, run the runner without the --run flag. The optional archived-results audit requires the original local artifacts/eda, artifacts/predictions and artifacts/summaries directories.

~~~bash
python -m execution.run_submission
python -m execution.audit_submission
~~~

</details>

"""T2-02. Aggregate-only WR exploratory reporting, no predictor/outcome associations."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from execution.audit_feature_reliability import (
    inputs, options, reliability, MEDIANS, SPREADS, UNITS, DRILL)
from execution.consumer import CORE, FULL, unique

BASE = FULL + ["hand_size","arm_length","wing_span","bench_reps"]
SENSOR = MEDIANS + SPREADS
OUT = ["routes","targets","target_rate","separation","throws"]
UNITS = {**UNITS, **dict(zip(BASE,["in","lb","s","s","in","in","s","s","in","in","in","reps"])),
         **dict(zip(OUT,["routes","targets","fraction","yd","observed throws"]))}


def load(args):
    wr, f, detail, check = inputs(args)
    tests = pd.read_csv(args.raw_dir/"combine_results.csv",
                        usecols=BASE+["nfl_id","draft_year","combine_position"])
    unique(tests, ["nfl_id","draft_year"])
    base = tests[tests.combine_position.eq("WR")].set_index("nfl_id").sort_index()
    if not base.draft_year.equals(wr.draft_year):
        raise ValueError("WR raw baseline keys disagree")
    df = wr[["draft_year","position_mismatch_flag"]].join(base[BASE].astype(float))
    df[FULL] = df[FULL].where(df[FULL].gt(0))
    good = f.quality_flag.isin(["PASS","PARTIAL_REJECTED"]) & f.n_valid_attempts.ge(1)
    df = df.join(f.loc[good,SENSOR].astype(float))
    raw = pd.read_parquet(args.processed_dir/"nfl_outcomes.parquet")
    unique(raw,["player_id","endpoint_id","window_id"])
    for endpoint, fields in [
            ("targets_per_route", {"n_opportunities":"routes","numerator_value":"targets",
                                   "outcome_value":"target_rate","n_reg_games":"games"}),
            ("separation_at_throw", {"n_observed":"throws","outcome_value":"separation"})]:
        block = raw[(raw.endpoint_id == endpoint) & (raw.combine_position == "WR") &
                    (raw.window_id == "REG_ROOKIE_SEASON")].set_index("player_id").sort_index()
        np.testing.assert_array_equal(block.index, df.index)
        np.testing.assert_array_equal(block.season,df.draft_year)
        df = df.join(block[list(fields)].rename(columns=fields))
    if np.isinf(df[BASE+SENSOR+OUT].to_numpy(float)).any():
        raise ValueError("Non-finite measurements")
    np.testing.assert_allclose(df.targets / df.routes.replace(0,np.nan), df.target_rate, equal_nan=True)
    if (df.throws > df.routes).any() or not df.throws.gt(0).equals(df.separation.notna()):
        raise ValueError("Invalid separation coverage")
    joint = pd.read_csv(args.summary_dir/"joint_eligibility.csv")
    reference = joint[(joint.drill == DRILL) & (joint.baseline == "core") &
                      (joint.endpoint_id == "targets_per_route") &
                      (joint.combine_position == "WR") & (joint.run_type == "real")]
    for threshold in [20,50,100]:
        stage = detail[detail.threshold.eq(threshold)].set_index("player_id").loc[df.index]
        np.testing.assert_array_equal(stage.season, df.draft_year)
        np.testing.assert_array_equal(stage.n_opportunities, df.routes)
        expected = (df.games.gt(0) & df.routes.ge(threshold) & df.target_rate.notna() &
                    df[CORE].notna().all(axis=1) & df.peak_speed_yd_s_median.gt(0))
        np.testing.assert_array_equal(stage.eligible,expected)
        counts = df.loc[expected,"draft_year"].astype(str).value_counts()
        counts["ALL"] = int(expected.sum())
        prior = reference[reference.threshold.eq(threshold)].set_index("draft_year").sensor
        if set(prior.index) != {"ALL", *df.draft_year.astype(str)}:
            raise ValueError("Incomplete T2-01 cohort reference")
        np.testing.assert_array_equal(counts.reindex(prior.index,fill_value=0),prior)
        df[f"eligible_{threshold}"] = expected
        if threshold == 50:
            df["reason"] = stage.reason
    return df, f, detail, check


def describe(x):
    v = x.dropna()
    q = v.quantile([.05,.25,.5,.75,.95])
    iqr = q[.75]-q[.25]
    flagged = (v < q[.25]-1.5*iqr) | (v > q[.75]+1.5*iqr)
    return dict(count=len(v), missing=len(x)-len(v), mean=v.mean(), std=v.std(),
                min=v.min(), p5=q[.05], q1=q[.25], median=q[.5], q3=q[.75], p95=q[.95],
                max=v.max(), iqr=iqr, skewness=v.skew() if v.nunique()>1 else np.nan,
                kurtosis=v.kurt() if v.nunique()>1 else np.nan, outliers=int(flagged.sum()),
                lower_fence=q[.25]-1.5*iqr, upper_fence=q[.75]+1.5*iqr)


def weighted_mean(values, weights):
    use = values.notna() & weights.gt(0)
    return np.average(values[use],weights=weights[use]) if use.any() else np.nan


def smd(a,b):
    scale = np.sqrt((a.var()+b.var())/2)
    return (a.mean()-b.mean())/scale if scale > 0 else np.nan


def selection(df):
    rows = []
    a,b = df[df.eligible_50], df[~df.eligible_50]
    for col in BASE:
        row = {"feature":col,"unit":UNITS[col],"smd":smd(a[col],b[col])}
        for name, group in [("all",df),("eligible",a),("excluded",b)]:
            x = group[col]
            row.update({name+"_n":x.count(),name+"_mean":x.mean(),name+"_sd":x.std(),
                        name+"_missing_fraction":x.isna().mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def correlations(frame):
    # Explicit predictor allowlist. No outcome or exposure columns enter this matrix.
    x = frame[BASE+SENSOR]
    rows = []
    pearson, spearman = x.corr(min_periods=3), x.corr(method="spearman",min_periods=3)
    for i,left in enumerate(x):
        for right in x.columns[i+1:]:
            n = len(x[[left,right]].dropna())
            a,b = pearson.at[left,right],spearman.at[left,right]
            rows.append(dict(left=left,right=right,pairs=n,pearson=a,spearman=b,
                             redundant=n>=20 and (abs(a)>=.9 or abs(b)>=.9)))
    return pd.DataFrame(rows)


def populations(df):
    return {"all_wr":df, "excluded_50":df[~df.eligible_50],
            "matched_50":df[df.eligible_50 & ~df.position_mismatch_flag],
            **{f"eligible_{n}":df[df[f"eligible_{n}"]] for n in (20,50,100)}}


def summaries(df, dest):
    stats, miss, sensitivity = [], [], []
    for cohort,group in populations(df).items():
        for year, part in [("ALL", group), *group.groupby("draft_year")]:
            base = dict(cohort=cohort,year=year,players=len(part),
                        position_mismatches=int(part.position_mismatch_flag.sum()))
            for name in BASE+SENSOR+OUT:
                s = part[name]
                info = dict(base,feature=name,unit=UNITS[name])
                stats.append(dict(info,**describe(s)))
                miss.append(dict(info,missing=s.isna().sum(),missing_fraction=s.isna().mean(),
                                 distinct=s.nunique(),constant=s.nunique()==1,
                                 sparse=s.notna().mean()<.8))
            routes = part.routes.sum()
            sensitivity.append(dict(base,routes=routes,targets=part.targets.sum(min_count=1),
                observed_throws=part.throws.sum(),separation_coverage=part.throws.sum()/routes if routes else np.nan,
                player_target_rate=part.target_rate.mean(),
                route_weighted_target_rate=weighted_mean(part.target_rate,part.routes),
                player_separation=part.separation.mean(),
                observed_throw_weighted_separation=weighted_mean(part.separation,part.throws)))
    for name, rows in [("descriptive_statistics",stats),("missingness",miss),
                       ("population_sensitivity",sensitivity)]:
        pd.DataFrame(rows).to_csv(dest/(name+".csv"),index=False)


def main():
    from execution.eda_figures import figures
    args = options()
    df, f, d, check = load(args)
    dest = args.output_dir
    reliability_table = reliability(args,f,d)
    summaries(df,dest)
    selection(df).to_csv(dest/"selection_bias.csv",index=False)
    df.groupby(["draft_year","reason","position_mismatch_flag"]).size().rename(
        "players").reset_index().to_csv(dest/"exclusion_reasons.csv",index=False)
    pd.concat([correlations(g).assign(cohort=name) for name,g in populations(df).items()
               if name in ("all_wr","eligible_50")]).to_csv(dest/"predictor_correlations.csv",index=False)
    ref = df[df.eligible_50]
    totals = dict(players=len(ref),years=ref.draft_year.value_counts().sort_index().to_dict(),
                  routes=int(ref.routes.sum()),targets=int(ref.targets.sum()),throws=int(ref.throws.sum()))
    print(totals)
    figures(ref, reliability_table, args.figure_dir, BASE, SENSOR, OUT, UNITS)
    (dest/"verification.json").write_text(json.dumps(dict(producer=check,cohort=totals,
        drill=DRILL,baseline="core",threshold=50,attempt_counts_and_medians_verified=True),
        indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()

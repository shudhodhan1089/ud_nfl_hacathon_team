"""Run from project root with python -m execution.final_analysis."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from execution.analyze_distributions import CORE, load, populations, options

P = "p90_speed_yd_s_median"
PEAK = "peak_speed_yd_s_median"
Y = ["target_rate", "separation"]
ROOT = Path("artifacts")
SUMMARY = ROOT / "summaries"


def draws(n):
    return np.random.default_rng(2027).integers(n, size=(2000, n))


def interval(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def predict(x, y, alpha, folds):
    model = (DummyRegressor(strategy="mean") if x is None else
             make_pipeline(StandardScaler(), Ridge(alpha=alpha)))
    return cross_val_predict(model, np.ones((len(y), 1)) if x is None else x,
                             y, cv=folds)


def metrics(y, pred):
    err = pred - y
    return dict(mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err**2)),
                r2=1 - err @ err / np.sum((y-y.mean())**2),
                spearman=float(stats.spearmanr(y, pred).statistic))


def improvement(y, old, new):
    errors = np.abs(np.stack([old, new]) - y)
    a, b = errors.mean(axis=1)
    u, v = errors[:, draws(len(y))].mean(axis=2)
    lo, hi = interval(u-v)
    pl, ph = interval(100*(u-v)/u)
    return dict(gain=a-b, low=lo, high=hi, percent=100*(a-b)/a,
                percent_low=pl, percent_high=ph)


def associations(d):
    rows = []
    ix = draws(len(d))
    for name in CORE + [P, "residual"]:
        for outcome in Y:
            x, y = d[name].to_numpy(float), d[outcome].to_numpy(float)
            for method in ["pearson", "spearman"]:
                a, b = x[ix], y[ix]
                if method == "spearman":
                    r, p = stats.spearmanr(x, y)
                    a, b = stats.rankdata(a, axis=1), stats.rankdata(b, axis=1)
                else:
                    r, p = stats.pearsonr(x, y)
                lo, hi = interval(stats.pearsonr(a, b, axis=1).statistic)
                rows.append(dict(predictor=name, outcome=outcome, method=method,
                                 n=len(d), r=r, low=lo, high=hi, p=p))
    table = pd.DataFrame(rows)
    table["p_bh"] = stats.false_discovery_control(table.p)
    return table


def matches(features):
    candidates = []
    for i, j in combinations(features.index, 2):
        gap = (features.loc[i] - features.loc[j]).abs().round(10)
        if gap.forty <= .02 and gap.ten_yd_split <= .01 and gap[P] > 0:
            candidates.append((-gap[P], i, j))
    used, pairs = set(), []
    for _, i, j in sorted(candidates):
        if used.isdisjoint([i, j]):
            used.update([i, j])
            pairs.append(features.loc[[i, j]].assign(pair=len(pairs)+1))
            if len(pairs) == 3:
                break
    return pd.concat(pairs)


def evaluate(d, scenario, sensor=P, alpha=1.0):
    if not d.index.is_unique or not np.isfinite(d[CORE+[sensor]+Y].to_numpy(float)).all():
        raise ValueError("Duplicate player or incomplete cohort")
    folds = list(LeaveOneOut().split(d))
    y = d[Y].to_numpy(float)
    pred = {}
    for name, cols in zip(["M0","M1","M2","M3"], [[], CORE, [sensor], CORE+[sensor]]):
        pred[name] = predict(d[cols].to_numpy(float) if cols else None, y, alpha, folds)
        if not np.isfinite(pred[name]).all():
            raise ValueError(name)
    np.testing.assert_allclose(pred["M0"], (y.sum(axis=0)-y)/(len(y)-1))
    out = d[Y+["draft_year"]].copy().assign(scenario=scenario, alpha=alpha, sensor=sensor)
    results, rows = {}, []
    for j, key in enumerate(Y):
        scores = {}
        for name, values in pred.items():
            out[key+"_"+name] = values[:, j]
            scores[name] = metrics(y[:, j], values[:, j])
        row = dict(scenario=scenario, outcome=key, n=len(d), alpha=alpha, sensor=sensor,
                   M1=scores["M1"]["mae"], M3=scores["M3"]["mae"],
                   **improvement(y[:, j], pred["M1"][:, j], pred["M3"][:, j]))
        rows.append(row)
        results[key] = dict(models=scores, comparison=row)
    return out.rename_axis("player_id").reset_index(), results, rows


def main():
    args = options()
    df = load(args)[0].sort_index()
    groups = populations(df)
    d = groups["eligible_50"].copy()
    sep = pd.read_parquet(args.processed_dir/"player_eligibility.parquet")
    sep = sep.query("combine_position == 'WR' and baseline == 'core' and drill == 'FORTY_YARD_DASH' and endpoint_id == 'separation_at_throw' and eligible == True")
    for k, n in [(20,64),(50,57),(100,46)]:
        frame = groups[f"eligible_{k}"]
        ids = sorted(sep.loc[sep.threshold.eq(k),"player_id"])
        np.testing.assert_array_equal(ids, frame.index)
        if len(frame) != n or set(frame.draft_year) != {2023,2024,2025}:
            raise ValueError("Cohort drift")
    pairs = matches(d[["forty","ten_yd_split",P]])
    d["speed_oof"] = predict(d[CORE].to_numpy(float), d[P].to_numpy(float),
                             1, list(LeaveOneOut().split(d)))
    d["residual"] = d[P] - d.speed_oof
    q1, q3 = d.separation.quantile([.25,.75])
    trimmed = d[d.separation <= q3+1.5*(q3-q1)]
    if len(trimmed) != 56 or len(groups["matched_50"]) != 56:
        raise ValueError("Sensitivity membership changed")
    models, rows, predictions = {}, [], []
    for label, data, sensor, alpha in [
        ("primary", d, P, 1), ("routes20", groups["eligible_20"], P, 1),
        ("routes100", groups["eligible_100"], P, 1),
        ("matched", groups["matched_50"], P, 1), ("peak", d, PEAK, 1),
        ("trimmed", trimmed, P, 1), ("alpha0.1", d, P, .1), ("alpha10", d, P, 10)]:
        out, models[label], comparisons = evaluate(data, label, sensor, alpha)
        if label == "primary":
            out[["speed_oof","residual"]] = d[["speed_oof","residual"]].to_numpy()
        predictions.append(out)
        rows.extend(comparisons)
    stats_table = associations(d)
    comparisons = pd.DataFrame(rows)
    (ROOT/"predictions").mkdir(exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_parquet(ROOT/"predictions/oof_predictions.parquet", index=False)
    pairs.to_csv(SUMMARY/"matched_prospects.csv", index_label="player_id")
    stats_table.to_csv(SUMMARY/"statistical_results.csv", index=False)
    comparisons.to_csv(SUMMARY/"robustness_results.csv", index=False)
    (SUMMARY/"model_results.json").write_text(json.dumps(models, indent=2, allow_nan=False))
    from execution.final_figures import plot
    plot(d, stats_table, comparisons, predictions[0], models["primary"])


if __name__ == "__main__":
    main()

"""Recompute WR forty repeats with producer v1 kinematics, without writing frames."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from execution.consumer import unique, producer
from execution.inventory import sha256_file
from execution.extract_combine_features import (
    NUMERIC_FEATURE_KEYS, IQR_KEYS, _read_combine_table, extract_attempt_kinematics)

DRILL = "FORTY_YARD_DASH"
MEDIANS = [x + "_median" for x in NUMERIC_FEATURE_KEYS]
SPREADS = [x + "_iqr" for x in IQR_KEYS]
UNITS = dict(zip(MEDIANS, ["s","yd","yd","ratio","yd/s","yd/s","yd/s","yd/s²",
                           "yd/s²","yd/s²","degrees","s","ratio","yd/s","s"]))
UNITS.update({k: UNITS[k[:-4]+"_median"] for k in SPREADS})


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in [("raw","nfl-big-data-bowl-2027"), ("processed","data/processed"),
                         ("summary","artifacts/summaries"), ("output","artifacts/eda"),
                         ("figure","artifacts/figures/eda")]:
        parser.add_argument("--"+key+"-dir", type=Path, default=Path(default))
    return parser.parse_args()


def inputs(args):
    def report(name):
        return json.loads((args.summary_dir / (name+".json")).read_text(encoding="utf8"))

    manifest = report("data_run_manifest")
    check = {}
    for name in ["combine_results.csv","combine_tracking.csv"]:
        digest = sha256_file(args.raw_dir/name)
        if digest != manifest["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from producer run")
        check[name] = {"sha256": digest}
    idx = producer(args.processed_dir/"player_index.parquet", "player_index",
                   report("player_index_audit"), check)
    features = producer(args.processed_dir/"combine_features.parquet", "features",
                        manifest, check)
    qc = report("combine_features_qc")
    if qc["logical_hash"] != check["combine_features.parquet"]["logical_hash"]:
        raise ValueError("QC and features disagree")
    wr = idx[idx.combine_position.eq("WR")].set_index("player_id")
    f = features[features.canonical_drill_name.eq(DRILL) &
                 features.combine_position.eq("WR")].set_index("player_id")
    if not f.draft_year.equals(wr.loc[f.index, "draft_year"]):
        raise ValueError("Inconsistent forty cohort")
    detail = pd.read_parquet(args.processed_dir/"player_eligibility.parquet")
    d = detail[(detail.baseline == "core") & (detail.drill == DRILL) &
               (detail.combine_position == "WR") & (detail.endpoint_id == "targets_per_route")]
    unique(d, ["player_id","threshold"])
    for cutoff in [20,50,100]:
        if set(d.loc[d.threshold.eq(cutoff),"player_id"]) != set(wr.index):
            raise ValueError("Incomplete WR eligibility")
    return wr, f, d, check


def attempts(path, f):
    keys = ["draft_year","event_id","nfl_id","drill_type","drill_name","attempt"]
    table = _read_combine_table(path, keys+["entity_type","time","x","y","s","dir"])
    table = table.filter(pc.and_(pc.equal(table["entity_type"], "PLAYER"),
                                 pc.equal(table["drill_name"], DRILL)))
    table = table.filter(pc.is_in(table["nfl_id"], value_set=pa.array(
        f.index, type=table["nfl_id"].type)))
    frames = table.append_column("ns", pc.cast(table["time"], pa.timestamp("ns"))).to_pandas()
    if frames[keys].isna().any().any():
        raise ValueError("Missing attempt identity")
    records = []
    for key, g in frames.groupby(keys, sort=True):
        pid = key[2]
        if f.at[pid, "draft_year"] != key[0]:
            raise ValueError("Wrong attempt year")
        t = g.ns.to_numpy().view("int64").astype(float)/1e9
        a = extract_attempt_kinematics(t, *(g[k].to_numpy(float) for k in ["x","y","s","dir"]))
        records.append(dict(player_id=pid, start=t.min(), valid=a["valid_attempt"],
                            **{k+"_median": a.get(k) for k in NUMERIC_FEATURE_KEYS}))
    raw = pd.DataFrame(records).sort_values(["player_id","start"])
    valid = raw[raw.valid].copy()
    unique(valid, ["player_id","start"])
    for data, col in [(raw,"n_raw_attempts"), (valid,"n_valid_attempts")]:
        np.testing.assert_array_equal(data.groupby("player_id").size().reindex(f.index,fill_value=0), f[col])
    valid[MEDIANS] = valid[MEDIANS].astype(float)
    grouped = valid.groupby("player_id")[MEDIANS]
    np.testing.assert_allclose(grouped.median().reindex(f.index), f[MEDIANS].astype(float),
                               equal_nan=True, rtol=1e-7, atol=1e-9)
    valid["order"] = valid.groupby("player_id").cumcount()
    return valid


def icc(pair):
    """Two-way absolute agreement, single measurement ICC(A,1), two trials."""
    n = pair.shape[-2]
    diff = pair[...,1] - pair[...,0]
    subjects = 2 * pair.mean(axis=-1).var(axis=-1, ddof=1)
    trials = n * diff.mean(axis=-1)**2 / 2
    error = diff.var(axis=-1, ddof=1)/2
    denom = subjects + error + 2*(trials-error)/n
    return np.divide(subjects-error, denom, out=np.full_like(denom,np.nan), where=denom>0)


def agreement(pair):
    pair = np.asarray(pair, float)
    pair = pair[np.isfinite(pair).all(axis=1)]
    n = len(pair)
    row = dict(pairs=n, status="insufficient pairs")
    if n == 0:
        return row
    delta = pair[:,1]-pair[:,0]
    row.update(mean_change=delta.mean(), median_abs_change=np.median(abs(delta)),
               within_sd=np.sqrt(np.mean(delta**2)/2))
    if n < 10:
        return row
    if np.any(np.ptp(pair,axis=0) == 0):
        return dict(row, status="constant trial")
    estimate = float(icc(pair))
    indices = np.random.default_rng(2027).integers(n, size=(2000,n))
    lo, hi = np.nanpercentile(icc(pair[indices]), [2.5,97.5])
    half = 1.96*delta.std(ddof=1)
    ranks = pd.DataFrame(pair).rank()
    row.update(icc_a1=estimate, ci_low=lo, ci_high=hi,
               spearman=ranks[0].corr(ranks[1]), loa_low=delta.mean()-half,
               loa_high=delta.mean()+half, status="weak" if estimate < .5 else
               "moderate" if estimate < .75 else "higher")
    return row


def reliability(args, f, d):
    valid = attempts(args.raw_dir/"combine_tracking.csv", f)
    eligible = d.loc[d.eligible & d.threshold.eq(50),"player_id"]
    rows = []
    for cohort, ids in [("all_wr", d.player_id.unique()), ("eligible_50", eligible)]:
        subset = valid[valid.player_id.isin(ids)]
        for feature in MEDIANS + SPREADS:
            row = dict(cohort=cohort, feature=feature, unit=UNITS[feature],
                       players=len(ids), observed=int(f[feature].reindex(ids).count()),
                       valid_attempts=len(subset), repeat_players=int((subset.order == 1).sum()))
            if feature in SPREADS:
                row.update(status="aggregate spread only")
            else:
                pair = subset.pivot(index="player_id", columns="order", values=feature)
                row.update(agreement(pair.reindex(columns=[0,1]).to_numpy()))
            rows.append(row)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir/"feature_reliability.csv", index=False)
    return result


if __name__ == "__main__":
    args = options()
    _, features, eligibility, _ = inputs(args)
    reliability(args, features, eligibility)

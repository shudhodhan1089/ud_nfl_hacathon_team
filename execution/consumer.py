"""Draft rookie audit. Each CLI rebuilds its prerequisites from source."""
import hashlib
import json
from pathlib import Path

import jsonschema
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from execution.build_player_index import EXPECTED_NFL_SUBPOSITIONS

ROOT = Path(__file__).resolve().parents[1]
CORE = "combine_height combine_weight forty ten_yd_split".split()
FULL = CORE + "vertical broad_jump three_cone short_shuttle".split()
KEYS = {"players": ["nfl_id"], "combine_results": ["nfl_id", "draft_year"],
        "games": ["game_id"], "player_play": ["game_id", "play_id", "nfl_id"]}
FIELDS = """play_nullified_by_penalty team_abbr possession_team route_ran pass_result
target rec_yards separation_at_pass_forward reception yards_after_catch
expected_yards_after_catch coverage_assignment_at_snap coverage_assignment
team_coverage_man_zone player_get_off quick_pressure time_to_pressure pass_rusher""".split()
ROUTES = "CROSS IN OUT FLAT GO HITCH POST CORNER SLANT SCREEN WHEEL ANGLE COMEBACK DIG FADE SEAM".split()
DRILLS = ["FORTY_YARD_DASH", "SHORT_SHUTTLE"]
SPEED = "peak_speed_yd_s_median"


def unique(df, keys):
    null = df[keys].isna().any(axis=1).sum()
    dup = df.duplicated(keys).sum()
    if null or dup:
        raise ValueError(f"{keys}: {null} null keys, {dup} duplicate keys")


def counts(df, *cols):
    return df[list(cols)].astype("string").fillna("<missing>").value_counts().rename(
        "count").reset_index().to_dict("records")


def producer(path, schema_name, report, meta):
    schema = json.loads((ROOT / "contracts" / (schema_name + ".schema.json")).read_text())
    keys = schema["primary_key"]
    table = pq.read_table(path).sort_by([(k, "ascending") for k in keys])
    df = table.to_pandas()
    unique(df, keys)
    rows = table.to_pylist()
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    check = meta[path.name] = dict(row_count=len(rows), logical_hash=digest,
                                   schema_version=schema["version"], status="unverified")
    validator = jsonschema.Draft202012Validator(schema)
    for row in rows:
        validator.validate(row)
    expected = report.get("output", {}).get(path.name, {}) if schema_name == "features" else report
    if schema["version"] != "1.0.0" or report.get("schema_version") != schema["version"] or (
            expected.get("row_count"), expected.get("logical_hash")) != (len(rows), digest):
        raise ValueError(f"{path.name} version/count/logical hash mismatch")
    check["status"] = "verified"
    return df


def verify(raw, proc, reports, meta):
    files = [raw / (k + ".csv") for k in KEYS] + [
        proc / "player_index.parquet", proc / "combine_features.parquet",
        reports / "player_index_audit.json", reports / "data_run_manifest.json"]
    meta["inputs"] = [str(p) for p in files]
    meta["missing"] = [str(p) for p in files if not p.is_file()]
    checked = {}
    for i, name in [(4, "player_index"), (5, "features")]:
        if files[i].exists() and files[i+2].exists():
            checked[name] = producer(files[i], name, json.loads(files[i+2].read_text()), meta)
    if meta["missing"]:
        raise ValueError("Missing inputs: " + ", ".join(meta["missing"]))
    idx, feat = checked.values()
    idx["nfl_id"] = idx.player_id  # producer v1 identity mapping
    unique(idx, ["nfl_id"])
    data = {}
    for name, keys in KEYS.items():
        df = data[name] = pd.read_csv(raw / (name + ".csv"), low_memory=False)
        unique(df, keys)
        meta[name] = len(df)
    players, tests, games, plays = data.values()
    match = idx.merge(players, on="nfl_id", how="outer", validate="1:1", indicator=True)
    joint = idx.merge(tests, on=KEYS["combine_results"], how="outer", validate="1:1",
                      suffixes=("", "_raw"), indicator=True)
    fc = feat.merge(idx, on="player_id", how="left", validate="m:1", indicator=True)
    conflicts = meta["conflicts"] = {
        "players_unmatched": counts(match, "_merge"),
        "players_fields": int(((match.draft_year_x != match.draft_year_y) |
                               (match.nfl_position_x != match.nfl_position_y)).sum()),
        "combine_links": counts(joint, "_merge"),
        "combine_position": int((joint.combine_position.fillna("?") !=
                                 joint.combine_position_raw.fillna("?")).sum()),
        "features": int(((fc._merge != "both") | (fc.draft_year_x != fc.draft_year_y) |
                         (fc.combine_position_x.fillna("?") != fc.combine_position_y.fillna("?"))).sum()),
        "position_mapping": counts(idx, "combine_position", "nfl_position", "position_mismatch_flag")}
    meta["unmapped"] = counts(idx[~idx.combine_position.isin(EXPECTED_NFL_SUBPOSITIONS)], "combine_position")
    meta["games_categories"] = counts(games, "season", "season_type")
    bad = False
    for key, lookup in [("game_id", games), ("nfl_id", idx)]:
        n = int((~plays[key].isin(lookup[key])).sum())
        meta["unmatched_play_" + key] = n
        bad |= bool(n)
    if bad or conflicts["players_fields"] or conflicts["features"] or conflicts["combine_position"] or (
            match._merge != "both").any() or (joint._merge == "right_only").any() or (
            (joint._merge == "both") != joint.has_combine_results).any():
        raise ValueError("Unmatched or conflicting identities, see verification")
    spine = joint.drop(columns="_merge")
    values = spine.reindex(columns=FULL).apply(pd.to_numeric, errors="coerce")
    valid = values.gt(0) & np.isfinite(values)
    meta["missing_or_invalid_tests"] = (~valid).sum().to_dict()
    spine["core"] = valid[CORE].all(axis=1)
    spine["extended"] = valid.all(axis=1)
    for other, key, cols in [(games, "game_id", ["season", "season_type"]),
                             (idx, "nfl_id", ["draft_year", "combine_position"])]:
        plays = plays.merge(other[[key]+cols], on=key, validate="m:1", how="left")
        assert len(plays) == meta["player_play"]
    return spine, feat, plays


def flag(s):
    return s.astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0,
                                         "1.0": 1, "0.0": 0, "y": 1, "n": 0})


def number(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def audit(p):
    missing = sorted(set(FIELDS) - set(p))
    info = dict(missing_columns=missing, types=p.dtypes.astype(str).to_dict(), nulls=p.isna().sum().to_dict())
    for col in missing:
        p[col] = np.nan
    p["reg"] = p.season_type.eq("REG")
    p["rookie"] = p.reg & p.season.eq(p.draft_year)
    p["clean"] = p.rookie & p.play_nullified_by_penalty.eq("N")
    known = p.team_abbr.notna() & p.possession_team.notna()
    p["off"] = p.clean & known & p.team_abbr.eq(p.possession_team)
    p["defense"] = p.clean & known & ~p.off
    p["route"] = p.off & p.route_ran.isin(ROUTES) & p.pass_result.isin(
        ["C", "I", "IN", "S", "R", "COMPLETE", "INCOMPLETE", "INTERCEPTION", "SACK", "SCRAMBLE"])
    p["t"] = flag(p.target)
    p["caught"] = p.route & flag(p.reception).eq(1) & p.t.eq(1)
    p["rush"] = p.defense & flag(p.pass_rusher).eq(1)
    p["coverage"] = p.defense & ~p.coverage_assignment_at_snap.fillna("UNKNOWN").isin(
        ["UNKNOWN", "NONE", "RUSH", "BLITZ", "NOT_APPLICABLE"])
    rec = p[p.combine_position.isin(["TE","WR"]) & p.off]
    db = p[p.combine_position.eq("DB") & p.defense]
    dl = p[p.combine_position.eq("DL") & p.defense]
    routes = rec[rec.route].copy()
    routes["observed"] = number(routes.separation_at_pass_forward).notna()
    routes["yards_present"] = number(routes.rec_yards).notna()
    info["production_by_result"] = counts(
        routes, "combine_position", "pass_result", "target", "yards_present", "observed")
    info["receiver_totals"] = routes.groupby("combine_position").agg(
        routes=("t", "size"), targets=("t", "sum"), known_flags=("t", "count"),
        separation_observed=("observed", "sum")).reset_index().to_dict("records")
    info.update(penalties=counts(p[p.rookie], "play_nullified_by_penalty"),
                route_results=counts(rec, "route_ran", "pass_result"),
                targets=counts(routes, "target", "reception"),
                separation=routes.groupby(["route_ran","t"], dropna=False)["observed"].agg(
                    ["size","sum","mean"]).reset_index().fillna({"t":-1}).to_dict("records"),
                targeted_only=bool(routes.observed.any() and routes.loc[routes.observed,"t"].eq(1).all()),
                coverage=counts(db,"coverage_assignment_at_snap","coverage_assignment","team_coverage_man_zone"),
                pressure=counts(dl,"quick_pressure","pass_rusher"),
                dl_observed={c:int(number(dl[c]).notna().sum()) for c in ["player_get_off","time_to_pressure"]})
    return info

"""Shared command-line interface for the four draft consumer stages."""
import argparse
import json
from pathlib import Path

import jsonschema
import pyarrow as pa

from execution.consumer import ROOT, audit, counts, verify
from execution.rookie import joint, outcomes


def unsupported(missing):
    route = {"route_ran","pass_result"}
    required = {"yards_per_route":route | {"rec_yards","target"},
                "targets_per_route":route | {"target"},
                "separation_at_throw":route | {"separation_at_pass_forward"},
                "yac_above_expected":route | {"target","reception","yards_after_catch",
                                              "expected_yards_after_catch"},
                "get_off":{"pass_rusher","player_get_off"}}
    return [k for k,v in required.items() if set(missing) & (
        v | {"team_abbr","possession_team","play_nullified_by_penalty"})]


def run(stage, argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("nfl-big-data-bowl-2027"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/summaries"))
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--run-type", choices=["real","synthetic"], default="real")
    args = parser.parse_args(argv)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    meta = {"run_type":args.run_type, "status":"unverified"}

    def save(name, data):
        (dest / (name+".json")).write_text(json.dumps(
            dict(meta, **data), indent=2, allow_nan=False, default=int)+"\n", encoding="utf8")

    try:
        spine, feat, p = verify(args.raw_dir, args.processed_dir,
                                args.manifest_dir or dest, meta)
    except (ValueError, KeyError, OSError, jsonschema.ValidationError) as exc:
        save("consumer_verification", {"error":str(exc).splitlines()[0]})
        raise SystemExit(str(exc).splitlines()[0]) from exc
    meta["status"] = "verified"
    save("consumer_verification", {})
    if stage == 0:
        return
    info = audit(p)
    blocked = unsupported(info["missing_columns"])
    save("outcome_column_audit", dict(info, unavailable=blocked))
    if stage == 1:
        return
    df = outcomes(spine,p)
    mask = df.endpoint_id.isin(blocked)
    df.loc[mask, ["outcome_value","numerator_value"]] = None
    df.loc[mask, "endpoint_eligible"] = False
    df.loc[mask, "eligibility_reason_code"] = "PENDING_SOURCE_DATA"
    schema = json.loads((ROOT/"contracts/outcomes.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    for row in pa.Table.from_pandas(df, preserve_index=False).to_pylist():
        validator.validate(row)
    df.to_parquet(args.processed_dir/"nfl_outcomes.parquet", index=False)
    save("outcome_qc", dict(rows=len(df), reasons=counts(df,"endpoint_id","eligibility_reason_code"),
        non_reg=int((~p.reg).sum()), other_year=int((p.reg & ~p.rookie).sum()),
        penalty=int((p.rookie & p.play_nullified_by_penalty.eq("Y")).sum()),
        unknown_penalty=int((p.rookie & ~p.play_nullified_by_penalty.isin(["Y","N"])).sum()),
        clean=int(p.clean.sum()), unknown_side=int((p.clean & ~p.off & ~p.defense).sum()),
        receiver_stages=counts(p[p.combine_position.isin(["WR","TE"]) & p.clean],"off","route","caught"),
        defensive_stages=counts(p[p.combine_position.isin(["DB","DL"]) & p.clean],
                                "combine_position","defense","coverage","rush")))
    if stage == 2:
        return
    players, summary = joint(spine,feat,df,blocked)
    players.to_parquet(args.processed_dir/"player_eligibility.parquet", index=False)
    summary["run_type"] = args.run_type
    summary["verification"] = "consumer_verification.json"
    summary.to_csv(dest/"joint_eligibility.csv", index=False)
    save("joint_eligibility", {"rows":summary.to_dict("records")})

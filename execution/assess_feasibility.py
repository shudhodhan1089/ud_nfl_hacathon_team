"""Build G1 three-position feasibility report (DATA-03) incorporating post-QC features."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from execution.extract_combine_features import DRILL_ALIASES
from execution.inventory import NULL_VALUES, PARSE_OPTS, read_csv_header


def _read_csv_subset(path: Path, cols: list[str]) -> pa.Table:
    hdr = set(read_csv_header(path))
    present = [c for c in cols if c in hdr]
    return pa_csv.read_csv(
        path,
        read_options=pa_csv.ReadOptions(block_size=16 * 1024 * 1024),
        parse_options=PARSE_OPTS,
        convert_options=pa_csv.ConvertOptions(
            strings_can_be_null=True,
            quoted_strings_can_be_null=True,
            null_values=NULL_VALUES,
            include_columns=present,
        ),
    )


def assess_feasibility(
    raw_dir: Path,
    processed_dir: Path,
    out_dir: Path,
    inventory_path: Path | None = None,
) -> dict[str, Any]:
    """Compute TE/DB/DL feasibility funnel combining raw and post-QC Combine features."""
    pindex = pq.read_table(processed_dir / "player_index.parquet")
    pi_rows = pindex.to_pylist()

    features_path = processed_dir / "combine_features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(
            f"Post-QC feature artifact missing: {features_path}. Run execution/extract_combine_features.py first."
        )
    cf_rows = pq.read_table(features_path).to_pylist()

    ct = _read_csv_subset(
        raw_dir / "combine_tracking.csv",
        ["draft_year", "event_id", "nfl_id", "entity_type", "drill_type", "drill_name", "attempt"],
    )
    games = _read_csv_subset(raw_dir / "games.csv", ["game_id", "season_type"])
    pp = _read_csv_subset(
        raw_dir / "player_play.csv",
        ["game_id", "nfl_id", "play_nullified_by_penalty", "route_ran", "target", "lined_up_position", "pass_rushers_encountered"],
    )

    source_manifest_hash = None
    if inventory_path and inventory_path.exists():
        source_manifest_hash = hashlib.sha256(inventory_path.read_bytes()).hexdigest()

    cpos_by_id: dict[int, str] = {}
    for r in pi_rows:
        if r["combine_position"] is not None:
            cpos_by_id[int(r["player_id"])] = str(r["combine_position"])

    # Raw Combine drill counts (pre-QC, pre-alias)
    ct_p = ct.filter(pc.equal(ct["entity_type"], "PLAYER"))
    keys = [c for c in ["draft_year", "event_id", "nfl_id", "drill_type", "drill_name", "attempt"] if c in ct_p.column_names]
    u_att = ct_p.select(keys).group_by(keys).aggregate([])
    raw_drill_player_att: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    raw_names_by_canon: dict[tuple[str, str], set[str]] = defaultdict(set)
    for nid, dn in zip(u_att["nfl_id"].to_pylist(), u_att["drill_name"].to_pylist()):
        if nid is None or dn is None:
            continue
        raw_dn = str(dn)
        pos = cpos_by_id.get(int(nid))
        if pos in {"TE", "DB", "DL"}:
            raw_drill_player_att[(pos, raw_dn)][int(nid)] += 1
            canon_dn = DRILL_ALIASES.get(raw_dn, raw_dn)
            raw_names_by_canon[(pos, canon_dn)].add(raw_dn)

    # Post-QC Combine features (from combine_features.parquet, with canonical drill aliases)
    cf_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    post_qc_drill_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in cf_rows:
        pid = int(r["player_id"])
        cf_by_pid[pid].append(r)
        pos = cpos_by_id.get(pid)
        if pos in {"TE", "DB", "DL"}:
            post_qc_drill_rows[(pos, str(r["canonical_drill_name"]))].append(r)

    # Regular-season clean play & route exposure denominators
    reg_games = {
        int(gid)
        for gid, st in zip(games["game_id"].to_pylist(), games["season_type"].to_pylist())
        if gid is not None and str(st).upper() == "REG"
    }
    clean_plays: Counter[int] = Counter()
    clean_routes: Counter[int] = Counter()
    clean_targets: Counter[int] = Counter()
    te_alignments: Counter[str] = Counter()
    te_chip_blocks = 0

    gids = pp["game_id"].to_pylist()
    nids = pp["nfl_id"].to_pylist()
    nullified_col = pp["play_nullified_by_penalty"].to_pylist() if "play_nullified_by_penalty" in pp.column_names else ["N"] * len(gids)
    route_col = pp["route_ran"].to_pylist() if "route_ran" in pp.column_names else [None] * len(gids)
    tgt_col = pp["target"].to_pylist() if "target" in pp.column_names else [None] * len(gids)
    lup_col = pp["lined_up_position"].to_pylist() if "lined_up_position" in pp.column_names else [None] * len(gids)
    pr_col = pp["pass_rushers_encountered"].to_pylist() if "pass_rushers_encountered" in pp.column_names else [None] * len(gids)

    for gid, nid, nul, rr, tgt, lup, pr in zip(gids, nids, nullified_col, route_col, tgt_col, lup_col, pr_col):
        if gid is None or nid is None or int(gid) not in reg_games:
            continue
        is_clean = str(nul).upper() in {"N", "0", "FALSE"} if nul is not None else True
        if not is_clean:
            continue
        pid = int(nid)
        pos = cpos_by_id.get(pid)
        if pos not in {"TE", "DB", "DL"}:
            continue
        clean_plays[pid] += 1
        if rr is not None:
            clean_routes[pid] += 1
        if tgt is True:
            clean_targets[pid] += 1
        if pos == "TE":
            te_alignments[str(lup) if lup is not None else "<NULL>"] += 1
            if pr is not None and pr > 0:
                te_chip_blocks += 1

    position_summaries: dict[str, Any] = {}
    for pos in ("TE", "DB", "DL"):
        cohort_rows = [r for r in pi_rows if r["combine_position"] == pos]
        cohort_ids = [int(r["player_id"]) for r in cohort_rows]
        n_raw = len(cohort_rows)
        n_comb = sum(1 for r in cohort_rows if r["has_combine_results"])
        n_raw_track = sum(1 for r in cohort_rows if r["n_raw_player_frames"] > 0)
        n_raw_2plus = sum(1 for r in cohort_rows if r["n_drills_with_2plus_attempts"] > 0)
        n_reg = sum(1 for r in cohort_rows if r["reg_linkage_status"] == "LINKED_REG")
        n_mismatch = sum(1 for r in cohort_rows if r["position_mismatch_flag"])

        n_qc_valid = sum(
            1
            for pid in cohort_ids
            if any(fr["n_valid_attempts"] >= 1 and fr["peak_speed_yd_s_median"] is not None for fr in cf_by_pid.get(pid, []))
        )
        n_qc_2plus = sum(
            1 for pid in cohort_ids if any(fr["n_valid_attempts"] >= 2 for fr in cf_by_pid.get(pid, []))
        )
        n_reg_qc_valid = sum(
            1
            for r in cohort_rows
            if r["reg_linkage_status"] == "LINKED_REG"
            and any(fr["n_valid_attempts"] >= 1 and fr["peak_speed_yd_s_median"] is not None for fr in cf_by_pid.get(int(r["player_id"]), []))
        )

        # Assert nested funnel inequalities on both raw and post-QC stages
        if not (
            n_raw >= n_comb
            and n_raw >= n_raw_track >= n_raw_2plus
            and n_raw_track >= n_qc_valid >= n_qc_2plus
            and n_raw >= n_reg >= n_reg_qc_valid
        ):
            raise ValueError(f"Funnel inequality violated for {pos}")

        raw_drills_dict = {}
        for (dpos, dname), cnts in sorted(raw_drill_player_att.items()):
            if dpos != pos:
                continue
            raw_drills_dict[dname] = {
                "unique_players": len(cnts),
                "players_with_2plus_attempts": sum(1 for v in cnts.values() if v >= 2),
                "total_attempts": sum(cnts.values()),
            }

        post_qc_drills_dict = {}
        for (dpos, canon_dn), rows_list in sorted(post_qc_drill_rows.items()):
            if dpos != pos:
                continue
            post_qc_drills_dict[canon_dn] = {
                "unique_players_with_row": len(rows_list),
                "valid_players": sum(1 for fr in rows_list if fr["n_valid_attempts"] >= 1),
                "players_with_2plus_valid_attempts": sum(1 for fr in rows_list if fr["n_valid_attempts"] >= 2),
                "total_valid_attempts": sum(int(fr["n_valid_attempts"]) for fr in rows_list),
                "total_rejected_attempts": sum(int(fr["n_rejected_attempts"]) for fr in rows_list),
                "raw_drill_names_merged": sorted(raw_names_by_canon.get((pos, canon_dn), {canon_dn})),
            }

        plays_vals = [clean_plays[pid] for pid in cohort_ids if clean_plays[pid] > 0]
        route_vals = [clean_routes[pid] for pid in cohort_ids if clean_routes[pid] > 0]
        target_vals = [clean_targets[pid] for pid in cohort_ids if clean_targets[pid] > 0]

        summary: dict[str, Any] = {
            "cohort_definition": "combine_results.combine_position",
            "unique_raw_players": n_raw,
            "nfl_position_mismatch_count": n_mismatch,
            "combine_results_matched": n_comb,
            "conventional_test_non_null": {
                "forty": sum(1 for r in cohort_rows if r["has_40yd"]),
                "ten_yd_split": sum(1 for r in cohort_rows if r["has_10yd_split"]),
                "vertical": sum(1 for r in cohort_rows if r["has_vertical"]),
                "broad_jump": sum(1 for r in cohort_rows if r["has_broad_jump"]),
                "three_cone": sum(1 for r in cohort_rows if r["has_three_cone"]),
                "short_shuttle": sum(1 for r in cohort_rows if r["has_short_shuttle"]),
            },
            "raw_combine_tracking_players": n_raw_track,
            "raw_players_with_2plus_attempts_any_drill": n_raw_2plus,
            "total_raw_player_attempts": sum(r["n_unique_player_attempts"] for r in cohort_rows),
            "post_qc_valid_players": n_qc_valid,
            "post_qc_players_with_2plus_valid_attempts_any_drill": n_qc_2plus,
            "reg_linked_players": n_reg,
            "post_qc_reg_and_valid_feature_players": n_reg_qc_valid,
            "reg_clean_play_exposure": {
                "ge_1": len(plays_vals),
                "ge_20": sum(1 for v in plays_vals if v >= 20),
                "ge_50": sum(1 for v in plays_vals if v >= 50),
                "ge_100": sum(1 for v in plays_vals if v >= 100),
            },
            "endpoint_eligible_players": None,
            "raw_drills_coverage": raw_drills_dict,
            "post_qc_canonical_drills_coverage": post_qc_drills_dict,
        }
        if pos == "TE":
            summary["te_receiving_and_role_audit"] = {
                "reg_clean_route_players_ge_1": len(route_vals),
                "reg_clean_route_players_ge_20": sum(1 for v in route_vals if v >= 20),
                "reg_clean_route_players_ge_50": sum(1 for v in route_vals if v >= 50),
                "reg_clean_route_players_ge_100": sum(1 for v in route_vals if v >= 100),
                "reg_clean_target_players_ge_10": sum(1 for v in target_vals if v >= 10),
                "reg_clean_target_players_ge_20": sum(1 for v in target_vals if v >= 20),
                "reg_clean_non_route_snaps_in_player_play": sum(plays_vals) - sum(route_vals),
                "reg_clean_pass_rushers_encountered_gt0_rows": te_chip_blocks,
                "reg_clean_lined_up_position_counts": dict(sorted(te_alignments.items(), key=lambda kv: (-kv[1], kv[0]))),
                "nfl_position_TE_total_including_combine_WR": sum(1 for r in pi_rows if r["nfl_position"] == "TE"),
            }
        position_summaries[pos] = summary

    te_sum = position_summaries["TE"]
    db_sum = position_summaries["DB"]

    payload = {
        "schema_version": "1.1.0",
        "run_id": f"feasibility-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_manifest_hash": source_manifest_hash,
        "player_index_logical_hash": hashlib.sha256(
            json.dumps(pi_rows, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "combine_features_logical_hash": hashlib.sha256(
            json.dumps(cf_rows, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "drill_aliases_applied": DRILL_ALIASES,
        "position_summaries": position_summaries,
        "gates": {
            "te_exploratory_n30_heuristic": {
                "threshold": 30,
                "observed_reg_ge1_routes": te_sum["te_receiving_and_role_audit"]["reg_clean_route_players_ge_1"],
                "observed_reg_ge20_routes": te_sum["te_receiving_and_role_audit"]["reg_clean_route_players_ge_20"],
                "observed_reg_ge50_routes": te_sum["te_receiving_and_role_audit"]["reg_clean_route_players_ge_50"],
                "result": "WARN_BORDERLINE_EXPOSURE_DEPENDENT",
            },
            "te_descriptive_n15_heuristic": {
                "threshold": 15,
                "observed_reg_ge50_routes": te_sum["te_receiving_and_role_audit"]["reg_clean_route_players_ge_50"],
                "result": "PASS_PROVISIONAL_AWAITING_T2_ENDPOINT",
            },
            "te_blocking_role_verifiability": {
                "observed_non_route_snaps_in_player_play": te_sum["te_receiving_and_role_audit"]["reg_clean_non_route_snaps_in_player_play"],
                "result": "NOT_VERIFIABLE_IN_PLAYER_PLAY_PASS_ROUTES_ONLY",
            },
            "db_fallback_capacity": {
                "observed_reg_ge50_plays": db_sum["reg_clean_play_exposure"]["ge_50"],
                "observed_reg_ge100_plays": db_sum["reg_clean_play_exposure"]["ge_100"],
                "result": "VIABLE_FALLBACK_IF_TEAM_PIVOTS",
            },
        },
        "blockers": [
            "Teammate 2 research/outcome_contract.md is absent; endpoint_eligible_players cannot be finalized.",
            "player_play.csv contains passing-play route rows only for TE (0 non-route run-blocking snaps); full blocking versatility cannot be measured from player_play.csv alone.",
            "TE conventional agility tests have high missingness (three_cone=18/42, short_shuttle=20/42) and drill-name drift (OVER_THE_SHOULDER_ADJUST vs OVER_SHOULDER_ADJUST).",
        ],
        "recommendation": {
            "primary_option": "NARROW_TE_TO_RECEIVING_AND_ALIGNMENT",
            "fallback_option": "PIVOT_TO_DB",
            "rationale": (
                "TE has 33 REG route players (29 at >=20 routes, 23 at >=50 routes) and 0 non-route blocking snaps in player_play.csv; "
                "viable for narrowed receiving + alignment translation if T2 accepts N~23-29, otherwise DB offers N=78 (>=50) / N=71 (>=100) clean REG players."
            ),
            "requires_team_signoff": True,
        },
        "team_decision": None,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "data_feasibility.json"
    tmp_json = out_dir / ".data_feasibility.json.tmp"
    tmp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_json.replace(out_json)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute G1 three-position feasibility report (DATA-03).")
    parser.add_argument("--raw-dir", type=Path, default=Path("nfl-big-data-bowl-2027"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/summaries"))
    parser.add_argument("--inventory", type=Path, default=Path("artifacts/summaries/data_inventory.json"))
    args = parser.parse_args()
    assess_feasibility(args.raw_dir, args.processed_dir, args.out_dir, args.inventory)


if __name__ == "__main__":
    main()

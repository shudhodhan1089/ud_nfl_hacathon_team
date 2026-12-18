"""Build canonical player_index.parquet (DATA-02) with strict identity & entity checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from execution.inventory import NULL_VALUES, PARSE_OPTS, read_csv_header

EXPECTED_NFL_SUBPOSITIONS: dict[str, set[str]] = {
    "TE": {"TE"},
    "WR": {"WR"},
    "DB": {"DB", "CB", "SS", "FS"},
    "DL": {"DL", "DE", "DT", "NT", "OLB"},
    "OL": {"OL", "G", "T", "C"},
}


def _read_table(path: Path, include_columns: list[str] | None = None) -> pa.Table:
    read_opts = pa_csv.ReadOptions(block_size=16 * 1024 * 1024)
    if include_columns is not None:
        hdr = set(read_csv_header(path))
        include_columns = [c for c in include_columns if c in hdr]
    conv_opts = pa_csv.ConvertOptions(
        strings_can_be_null=True,
        quoted_strings_can_be_null=True,
        null_values=NULL_VALUES,
        include_columns=include_columns,
    )
    return pa_csv.read_csv(path, read_options=read_opts, parse_options=PARSE_OPTS, convert_options=conv_opts)


def build_player_index(
    raw_dir: Path,
    out_dir: Path,
    audit_dir: Path,
) -> dict[str, Any]:
    """Build deterministic player_index.parquet and audit summary JSON."""
    players_tbl = _read_table(raw_dir / "players.csv", ["nfl_id", "draft_year", "nfl_position"])
    combine_tbl = _read_table(
        raw_dir / "combine_results.csv",
        [
            "draft_year",
            "nfl_id",
            "combine_position",
            "ten_yd_split",
            "forty",
            "vertical",
            "broad_jump",
            "three_cone",
            "short_shuttle",
        ],
    )
    ct_tbl = _read_table(
        raw_dir / "combine_tracking.csv",
        ["draft_year", "event_id", "nfl_id", "entity_type", "drill_type", "drill_name", "attempt"],
    )
    games_tbl = _read_table(raw_dir / "games.csv", ["game_id", "season", "season_type"])
    pp_tbl = _read_table(
        raw_dir / "player_play.csv",
        ["game_id", "play_id", "nfl_id", "play_nullified_by_penalty", "route_ran"],
    )

    # 1. Validate canonical players.csv grain (reject null or duplicate nfl_id)
    p_ids_raw = players_tbl.column("nfl_id").to_pylist()
    p_dy_raw = players_tbl.column("draft_year").to_pylist()
    p_pos_raw = players_tbl.column("nfl_position").to_pylist()

    players_map: dict[int, dict[str, Any]] = {}
    null_player_rows = 0
    duplicate_player_ids: set[int] = set()
    for nid, dy, npos in zip(p_ids_raw, p_dy_raw, p_pos_raw):
        if nid is None:
            null_player_rows += 1
            continue
        pid = int(nid)
        if pid in players_map:
            duplicate_player_ids.add(pid)
            continue
        players_map[pid] = {
            "player_id": pid,
            "draft_year": int(dy) if dy is not None else None,
            "nfl_position": str(npos) if npos is not None else None,
        }

    if null_player_rows > 0 or duplicate_player_ids:
        raise ValueError(
            f"Invalid players.csv grain: null_rows={null_player_rows}, duplicate_ids={sorted(duplicate_player_ids)}"
        )

    # 2. Validate combine_results.csv grain (1:1 on nfl_id) and cohort consistency
    c_ids = combine_tbl.column("nfl_id").to_pylist()
    c_dy = combine_tbl.column("draft_year").to_pylist()
    c_pos = combine_tbl.column("combine_position").to_pylist()
    comb_cols = {
        name: combine_tbl.column(name).to_pylist()
        for name in ["ten_yd_split", "forty", "vertical", "broad_jump", "three_cone", "short_shuttle"]
        if name in combine_tbl.column_names
    }

    combine_map: dict[int, dict[str, Any]] = {}
    combine_dups: set[int] = set()
    combine_unmatched: list[int] = []
    draft_year_mismatches: list[int] = []

    for i, nid in enumerate(c_ids):
        if nid is None:
            raise ValueError("Null nfl_id encountered in combine_results.csv")
        pid = int(nid)
        if pid in combine_map:
            combine_dups.add(pid)
            continue
        if pid not in players_map:
            combine_unmatched.append(pid)
            continue
        dy_val = int(c_dy[i]) if c_dy[i] is not None else None
        if dy_val is not None and players_map[pid]["draft_year"] is not None and dy_val != players_map[pid]["draft_year"]:
            draft_year_mismatches.append(pid)
        combine_map[pid] = {
            "combine_position": str(c_pos[i]) if c_pos[i] is not None else None,
            "has_40yd": comb_cols.get("forty", [None] * len(c_ids))[i] is not None,
            "has_10yd_split": comb_cols.get("ten_yd_split", [None] * len(c_ids))[i] is not None,
            "has_three_cone": comb_cols.get("three_cone", [None] * len(c_ids))[i] is not None,
            "has_short_shuttle": comb_cols.get("short_shuttle", [None] * len(c_ids))[i] is not None,
            "has_vertical": comb_cols.get("vertical", [None] * len(c_ids))[i] is not None,
            "has_broad_jump": comb_cols.get("broad_jump", [None] * len(c_ids))[i] is not None,
        }

    if combine_dups:
        raise ValueError(f"Duplicate nfl_id in combine_results.csv: {sorted(combine_dups)}")
    if combine_unmatched:
        raise ValueError(f"Unmatched nfl_id in combine_results.csv: {sorted(combine_unmatched)}")
    if draft_year_mismatches:
        raise ValueError(f"draft_year mismatch between players and combine_results: {sorted(draft_year_mismatches)}")

    # 3. Combine tracking entity audit & full attempt key counts
    player_frame_counts: dict[int, int] = defaultdict(int)
    ball_frame_counts: dict[int, int] = defaultdict(int)
    other_entity_counts: dict[str, int] = defaultdict(int)
    unmatched_tracking_ids: set[int] = set()
    player_attempts: dict[int, set[tuple[Any, Any, Any, Any, Any]]] = defaultdict(set)
    player_drill_attempts: dict[tuple[int, str], set[tuple[Any, Any, Any, Any]]] = defaultdict(set)

    ct_dy = ct_tbl.column("draft_year").to_pylist()
    ct_eid = ct_tbl.column("event_id").to_pylist()
    ct_nid = ct_tbl.column("nfl_id").to_pylist()
    ct_ent = ct_tbl.column("entity_type").to_pylist()
    ct_dt = ct_tbl.column("drill_type").to_pylist()
    ct_dn = ct_tbl.column("drill_name").to_pylist()
    ct_att = ct_tbl.column("attempt").to_pylist()

    for dy, eid, nid, ent, dt, dn, att in zip(ct_dy, ct_eid, ct_nid, ct_ent, ct_dt, ct_dn, ct_att):
        if nid is None:
            other_entity_counts["<NULL_NFL_ID>"] += 1
            continue
        pid = int(nid)
        if ent == "PLAYER":
            if pid not in players_map:
                unmatched_tracking_ids.add(pid)
                continue
            player_frame_counts[pid] += 1
            player_attempts[pid].add((dy, eid, dt, dn, att))
            player_drill_attempts[(pid, str(dn))].add((dy, eid, dt, att))
        elif ent == "BALL":
            ball_frame_counts[pid] += 1
        else:
            other_entity_counts[str(ent)] += 1

    # 4. Games & player_play structural REG linkage (zero outcome tuning)
    games_stype: dict[int, str] = {}
    for gid, st in zip(games_tbl.column("game_id").to_pylist(), games_tbl.column("season_type").to_pylist()):
        if gid is not None:
            if int(gid) in games_stype:
                raise ValueError(f"Duplicate game_id in games.csv: {gid}")
            games_stype[int(gid)] = str(st).upper() if st is not None else "<NULL>"

    reg_rows: dict[int, int] = defaultdict(int)
    reg_clean_rows: dict[int, int] = defaultdict(int)
    reg_games: dict[int, set[int]] = defaultdict(set)
    reg_clean_routes: dict[int, int] = defaultdict(int)
    pre_rows: dict[int, int] = defaultdict(int)
    post_rows: dict[int, int] = defaultdict(int)
    unmatched_pp_games = 0
    unmatched_pp_players: set[int] = set()

    pp_gids = pp_tbl.column("game_id").to_pylist()
    pp_nids = pp_tbl.column("nfl_id").to_pylist()
    pp_nullified = pp_tbl.column("play_nullified_by_penalty").to_pylist() if "play_nullified_by_penalty" in pp_tbl.column_names else [None] * len(pp_gids)
    pp_routes = pp_tbl.column("route_ran").to_pylist() if "route_ran" in pp_tbl.column_names else [None] * len(pp_gids)

    for gid, nid, nullified, route in zip(pp_gids, pp_nids, pp_nullified, pp_routes):
        if gid is None or nid is None:
            continue
        igid = int(gid)
        pid = int(nid)
        if pid not in players_map:
            unmatched_pp_players.add(pid)
            continue
        stype = games_stype.get(igid)
        if stype is None:
            unmatched_pp_games += 1
            continue
        if stype == "REG":
            reg_rows[pid] += 1
            reg_games[pid].add(igid)
            is_clean = str(nullified).upper() in {"N", "0", "FALSE"} if nullified is not None else True
            if is_clean:
                reg_clean_rows[pid] += 1
                if route is not None:
                    reg_clean_routes[pid] += 1
        elif stype == "PRE":
            pre_rows[pid] += 1
        elif stype == "POST":
            post_rows[pid] += 1

    # 5. Assemble sorted canonical rows
    drills_tracked_map: dict[int, int] = defaultdict(int)
    drills_2plus_map: dict[int, int] = defaultdict(int)
    for (pid, _dn), atts in player_drill_attempts.items():
        drills_tracked_map[pid] += 1
        if len(atts) >= 2:
            drills_2plus_map[pid] += 1

    rows: list[dict[str, Any]] = []
    mismatch_count = 0
    for pid in sorted(players_map):
        base = players_map[pid]
        comb = combine_map.get(pid)
        cpos = comb["combine_position"] if comb else None
        npos = base["nfl_position"]
        if cpos is not None and npos is not None:
            expected_sub = EXPECTED_NFL_SUBPOSITIONS.get(cpos, {cpos})
            mismatch = npos not in expected_sub
        else:
            mismatch = False
        if mismatch:
            mismatch_count += 1

        n_reg = reg_rows[pid]
        n_pre = pre_rows[pid]
        n_post = post_rows[pid]
        if n_reg > 0:
            linkage = "LINKED_REG"
        elif n_pre > 0 or n_post > 0:
            linkage = "NON_REG_ONLY"
        else:
            linkage = "UNLINKED"

        n_pframes = player_frame_counts[pid]
        if comb is None:
            qc_status = "QUARANTINED"
            excl = "MISSING_COMBINE_RESULTS"
        elif n_pframes == 0:
            qc_status = "QUARANTINED"
            excl = "MISSING_COMBINE_TRACKING"
        elif mismatch:
            qc_status = "WARN_POSITION_MISMATCH"
            excl = None
        else:
            qc_status = "PASS"
            excl = None

        rows.append(
            {
                "player_id": pid,
                "draft_year": base["draft_year"],
                "combine_position": cpos,
                "nfl_position": npos,
                "position_mismatch_flag": mismatch,
                "has_combine_results": comb is not None,
                "has_40yd": comb["has_40yd"] if comb else False,
                "has_10yd_split": comb["has_10yd_split"] if comb else False,
                "has_three_cone": comb["has_three_cone"] if comb else False,
                "has_short_shuttle": comb["has_short_shuttle"] if comb else False,
                "has_vertical": comb["has_vertical"] if comb else False,
                "has_broad_jump": comb["has_broad_jump"] if comb else False,
                "n_raw_player_frames": n_pframes,
                "n_raw_ball_frames_sharing_id": ball_frame_counts[pid],
                "n_unique_player_attempts": len(player_attempts[pid]),
                "n_drills_tracked": drills_tracked_map[pid],
                "n_drills_with_2plus_attempts": drills_2plus_map[pid],
                "n_reg_player_play_rows": n_reg,
                "n_reg_clean_player_play_rows": reg_clean_rows[pid],
                "n_reg_games": len(reg_games[pid]),
                "n_reg_clean_route_rows": reg_clean_routes[pid],
                "n_pre_player_play_rows": n_pre,
                "n_post_player_play_rows": n_post,
                "reg_linkage_status": linkage,
                "endpoint_eligible": None,
                "endpoint_eligibility_status": "PENDING_TEAMMATE2_CONTRACT",
                "qc_status": qc_status,
                "exclusion_reason": excl,
            }
        )

    arrow_schema = pa.schema(
        [
            ("player_id", pa.int64()),
            ("draft_year", pa.int64()),
            ("combine_position", pa.string()),
            ("nfl_position", pa.string()),
            ("position_mismatch_flag", pa.bool_()),
            ("has_combine_results", pa.bool_()),
            ("has_40yd", pa.bool_()),
            ("has_10yd_split", pa.bool_()),
            ("has_three_cone", pa.bool_()),
            ("has_short_shuttle", pa.bool_()),
            ("has_vertical", pa.bool_()),
            ("has_broad_jump", pa.bool_()),
            ("n_raw_player_frames", pa.int64()),
            ("n_raw_ball_frames_sharing_id", pa.int64()),
            ("n_unique_player_attempts", pa.int64()),
            ("n_drills_tracked", pa.int64()),
            ("n_drills_with_2plus_attempts", pa.int64()),
            ("n_reg_player_play_rows", pa.int64()),
            ("n_reg_clean_player_play_rows", pa.int64()),
            ("n_reg_games", pa.int64()),
            ("n_reg_clean_route_rows", pa.int64()),
            ("n_pre_player_play_rows", pa.int64()),
            ("n_post_player_play_rows", pa.int64()),
            ("reg_linkage_status", pa.string()),
            ("endpoint_eligible", pa.bool_()),
            ("endpoint_eligibility_status", pa.string()),
            ("qc_status", pa.string()),
            ("exclusion_reason", pa.string()),
        ]
    )

    out_table = pa.Table.from_pylist(rows, schema=arrow_schema)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "player_index.parquet"
    tmp_parquet = out_dir / ".player_index.parquet.tmp"
    pq.write_table(out_table, tmp_parquet)
    tmp_parquet.replace(out_parquet)

    logical_hash = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
    linkage_counts: dict[str, int] = defaultdict(int)
    qc_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        linkage_counts[r["reg_linkage_status"]] += 1
        qc_counts[r["qc_status"]] += 1

    audit_payload = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_parquet": str(out_parquet),
        "row_count": len(rows),
        "unique_player_id_count": len({r["player_id"] for r in rows}),
        "logical_hash": logical_hash,
        "qc_status_counts": dict(sorted(qc_counts.items())),
        "reg_linkage_counts": dict(sorted(linkage_counts.items())),
        "position_mismatch_count": mismatch_count,
        "total_ball_frames_excluded": sum(ball_frame_counts.values()),
        "other_non_player_entity_counts": dict(sorted(other_entity_counts.items())),
        "unmatched_tracking_player_ids_count": len(unmatched_tracking_ids),
        "unmatched_player_play_games_count": unmatched_pp_games,
        "unmatched_player_play_player_ids_count": len(unmatched_pp_players),
    }

    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_json = audit_dir / "player_index_audit.json"
    tmp_json = audit_dir / ".player_index_audit.json.tmp"
    tmp_json.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    tmp_json.replace(audit_json)
    return audit_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical player_index.parquet (DATA-02).")
    parser.add_argument("--raw-dir", type=Path, default=Path("nfl-big-data-bowl-2027"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--audit-dir", type=Path, default=Path("artifacts/summaries"))
    args = parser.parse_args()
    build_player_index(args.raw_dir, args.out_dir, args.audit_dir)


if __name__ == "__main__":
    main()

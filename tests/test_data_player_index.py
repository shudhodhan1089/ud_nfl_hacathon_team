"""Synthetic unit tests for execution/build_player_index.py (DATA-02)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from execution.build_player_index import build_player_index


class TestBuildPlayerIndexSynthetic(unittest.TestCase):
    def _write_fixture(self, raw_dir: Path, reverse_order: bool = False) -> None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        players_rows = [
            "101,A,2024,TE",
            "102,B,2024,FB",
            "103,C,2025,CB",
            "104,D,2025,ILB",
        ]
        if reverse_order:
            players_rows.reverse()
        (raw_dir / "players.csv").write_text(
            "nfl_id,display_name,draft_year,nfl_position\n" + "\n".join(players_rows) + "\n",
            encoding="utf-8",
        )
        (raw_dir / "combine_results.csv").write_text(
            "draft_year,nfl_id,combine_position,ten_yd_split,forty,vertical,broad_jump,three_cone,short_shuttle\n"
            "2024,101,TE,1.58,4.65,34.0,118,NA,4.30\n"
            "2024,102,TE,1.62,4.72,32.5,115,7.10,\n"
            "2025,103,DB,1.50,4.42,38.0,125,NA,NA\n"
            "2025,104,DB,1.55,4.52,35.0,120,NA,NA\n",
            encoding="utf-8",
        )
        (raw_dir / "games.csv").write_text(
            "game_id,game_key,season,season_type,week,home_team_abbr,visitor_team_abbr\n"
            "1,1,2024,PRE,1,A,B\n"
            "2,2,2024,REG,1,A,B\n",
            encoding="utf-8",
        )
        # 101 has 2 attempts in GAUNTLET, 1 in FORTY, plus 2 BALL rows sharing nfl_id=101
        # 102 has 0 Combine tracking -> QUARANTINED, and only PRE game rows -> NON_REG_ONLY
        (raw_dir / "combine_tracking.csv").write_text(
            "draft_year,event_id,nfl_id,entity_type,time,drill_type,drill_name,attempt,x,y,s,a,dis,dir\n"
            "2024,1,101,PLAYER,2024-03-01T10:00:00.000,SKILL,GAUNTLET_DRILL,1,0,0,0,0,0,90\n"
            "2024,1,101,PLAYER,2024-03-01T10:00:10.000,SKILL,GAUNTLET_DRILL,2,0,0,0,0,0,90\n"
            "2024,2,101,PLAYER,2024-03-01T10:01:00.000,FORTY,FORTY_YARD_DASH,1,0,0,0,0,0,90\n"
            "2024,1,101,BALL,2024-03-01T10:00:00.000,SKILL,GAUNTLET_DRILL,1,5,5,10,0,0,180\n"
            "2024,1,101,BALL,2024-03-01T10:00:00.100,SKILL,GAUNTLET_DRILL,1,6,5,10,0,0,180\n"
            "2025,3,103,PLAYER,2025-03-01T10:00:00.000,SKILL,BOX_DRILL,1,0,0,0,0,0,90\n"
            "2025,3,104,PLAYER,2025-03-01T10:00:00.000,SKILL,BOX_DRILL,1,0,0,0,0,0,90\n",
            encoding="utf-8",
        )
        (raw_dir / "player_play.csv").write_text(
            "game_id,play_id,nfl_id,play_nullified_by_penalty,route_ran\n"
            "1,1,101,N,CROSS\n"
            "2,1,101,N,CORNER\n"
            "2,2,101,Y,FLAT\n"
            "1,3,102,N,FLAT\n",
            encoding="utf-8",
        )

    def test_player_index_grain_ball_filter_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            raw1, out1, aud1 = Path(t1) / "raw", Path(t1) / "proc", Path(t1) / "aud"
            raw2, out2, aud2 = Path(t2) / "raw", Path(t2) / "proc", Path(t2) / "aud"
            self._write_fixture(raw1, reverse_order=False)
            self._write_fixture(raw2, reverse_order=True)

            a1 = build_player_index(raw1, out1, aud1)
            a2 = build_player_index(raw2, out2, aud2)

            self.assertEqual(a1["row_count"], 4)
            self.assertEqual(a1["logical_hash"], a2["logical_hash"])
            self.assertEqual(a1["total_ball_frames_excluded"], 2)

            rows = {r["player_id"]: r for r in pq.read_table(out1 / "player_index.parquet").to_pylist()}
            self.assertEqual(rows[101]["n_raw_player_frames"], 3)
            self.assertEqual(rows[101]["n_raw_ball_frames_sharing_id"], 2)
            self.assertEqual(rows[101]["n_unique_player_attempts"], 3)
            self.assertEqual(rows[101]["n_drills_tracked"], 2)
            self.assertEqual(rows[101]["n_drills_with_2plus_attempts"], 1)
            self.assertEqual(rows[101]["n_reg_player_play_rows"], 2)
            self.assertEqual(rows[101]["n_reg_clean_player_play_rows"], 1)
            self.assertEqual(rows[101]["n_reg_clean_route_rows"], 1)
            self.assertEqual(rows[101]["n_pre_player_play_rows"], 1)
            self.assertEqual(rows[101]["reg_linkage_status"], "LINKED_REG")
            self.assertIsNone(rows[101]["endpoint_eligible"])
            self.assertEqual(rows[101]["qc_status"], "PASS")

            self.assertEqual(rows[102]["reg_linkage_status"], "NON_REG_ONLY")
            self.assertEqual(rows[102]["qc_status"], "QUARANTINED")
            self.assertEqual(rows[102]["exclusion_reason"], "MISSING_COMBINE_TRACKING")

            self.assertFalse(rows[103]["position_mismatch_flag"])
            self.assertEqual(rows[103]["qc_status"], "PASS")
            self.assertEqual(rows[103]["reg_linkage_status"], "UNLINKED")

            self.assertTrue(rows[104]["position_mismatch_flag"])
            self.assertEqual(rows[104]["qc_status"], "WARN_POSITION_MISMATCH")

    def test_duplicate_player_id_raises(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            raw = Path(t) / "raw"
            self._write_fixture(raw)
            (raw / "players.csv").write_text(
                "nfl_id,display_name,draft_year,nfl_position\n"
                "101,A,2024,TE\n"
                "101,A_DUP,2024,TE\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_player_index(raw, Path(t) / "proc", Path(t) / "aud")

    def test_null_player_id_and_many_to_one_violation_raise(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            raw = Path(t) / "raw"
            self._write_fixture(raw)
            (raw / "players.csv").write_text(
                "nfl_id,display_name,draft_year,nfl_position\n"
                ",NullPlayer,2024,TE\n"
                "101,A,2024,TE\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_player_index(raw, Path(t) / "proc", Path(t) / "aud")

        with tempfile.TemporaryDirectory() as t:
            raw = Path(t) / "raw"
            self._write_fixture(raw)
            # Duplicate nfl_id in combine_results (would cause many-to-many join explosion)
            (raw / "combine_results.csv").write_text(
                "draft_year,nfl_id,combine_position,ten_yd_split,forty,vertical,broad_jump,three_cone,short_shuttle\n"
                "2024,101,TE,1.58,4.65,34.0,118,NA,4.30\n"
                "2024,101,TE,1.59,4.66,34.0,118,NA,4.30\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                build_player_index(raw, Path(t) / "proc", Path(t) / "aud")

    def test_unknown_season_type_excluded_from_reg(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            raw = Path(t) / "raw"
            proc = Path(t) / "proc"
            aud = Path(t) / "aud"
            self._write_fixture(raw)
            (raw / "games.csv").write_text(
                "game_id,game_key,season,season_type,week,home_team_abbr,visitor_team_abbr\n"
                "1,1,2024,ALLSTAR,1,A,B\n"
                "2,2,2024,REG,1,A,B\n",
                encoding="utf-8",
            )
            build_player_index(raw, proc, aud)
            rows = {r["player_id"]: r for r in pq.read_table(proc / "player_index.parquet").to_pylist()}
            # Game 1 is ALLSTAR -> excluded from REG, PRE, and POST
            self.assertEqual(rows[101]["n_reg_player_play_rows"], 2)
            self.assertEqual(rows[101]["n_pre_player_play_rows"], 0)
            self.assertEqual(rows[102]["reg_linkage_status"], "UNLINKED")


if __name__ == "__main__":
    unittest.main()

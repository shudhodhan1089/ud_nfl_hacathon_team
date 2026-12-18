"""Synthetic unit tests for execution/inventory.py (no dependency on competition files)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from execution.inventory import build_inventory


class TestInventorySynthetic(unittest.TestCase):
    def test_inventory_handles_ball_overlap_preseason_and_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "summaries"
            audit_md = tmp_path / "research" / "schema_audit.md"
            raw_dir.mkdir(parents=True)

            (raw_dir / "players.csv").write_text(
                "nfl_id,display_name,draft_year,nfl_position\n"
                "101,Player A,2024,TE\n"
                "102,Player B,2024,DB\n",
                encoding="utf-8",
            )
            (raw_dir / "combine_results.csv").write_text(
                "draft_year,nfl_id,combine_position,forty\n"
                "2024,101,TE,4.65\n",
                encoding="utf-8",
            )
            (raw_dir / "games.csv").write_text(
                "game_id,game_key,season,season_type,week,home_team_abbr,visitor_team_abbr\n"
                "1,1,2024,PRE,1,A,B\n"
                "2,2,2024,REG,1,A,B\n",
                encoding="utf-8",
            )
            (raw_dir / "player_career_successes.csv").write_text(
                "nfl_id,career_offensive_snaps\n"
                "101,50\n",
                encoding="utf-8",
            )
            # Include BALL entity sharing nfl_id=101, same attempt=1 across two drills, and a 0.3s gap
            (raw_dir / "combine_tracking.csv").write_text(
                "draft_year,event_id,nfl_id,entity_type,time,drill_type,drill_name,attempt,x,y,s,a,dis,dir\n"
                "2024,10,101,PLAYER,2024-03-01T10:00:00.000,TIMED,FORTY,1,0.0,0.0,0.0,0.0,0.0,90.0\n"
                "2024,10,101,PLAYER,2024-03-01T10:00:00.100,TIMED,FORTY,1,0.0,0.5,5.0,1.0,0.5,90.0\n"
                "2024,10,101,PLAYER,2024-03-01T10:00:00.400,TIMED,FORTY,1,0.0,2.0,5.0,-1.0,1.5,90.0\n"
                "2024,11,101,PLAYER,2024-03-01T11:00:00.000,POSITION,GAUNTLET,1,0.0,0.0,1.0,0.0,0.0,0.0\n"
                "2024,11,101,BALL,2024-03-01T11:00:00.000,PASS,GAUNTLET,1,5.0,5.0,10.0,0.0,0.0,180.0\n",
                encoding="utf-8",
            )
            (raw_dir / "player_play.csv").write_text(
                "game_id,play_id,nfl_id,play_description,lined_up_position,play_nullified_by_penalty,route_ran\n"
                '1,1,101,"PENALTY line1\nline2",TE,0,CROSS\n'
                "2,1,101,Clean play,TE,0,CROSS\n"
                "2,2,102,Defense play,CB,0,\n",
                encoding="utf-8",
            )

            payload = build_inventory(raw_dir, out_dir, audit_md)

            self.assertTrue((out_dir / "data_inventory.json").exists())
            self.assertTrue(audit_md.exists())
            loaded = json.loads((out_dir / "data_inventory.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["file_count"], 6)

            ct = payload["combine_tracking_audit"]
            self.assertEqual(ct["entity_type_counts"], {"PLAYER": 4, "BALL": 1})
            self.assertEqual(ct["non_player_id_overlap"]["overlap_with_players_csv"], 1)
            self.assertEqual(ct["cadence"]["unique_attempts"], 2)
            self.assertEqual(ct["cadence"]["gap_gt_0_15s_pairs"], 1)
            self.assertEqual(ct["attempt_key_uniqueness"]["nfl_id,attempt"]["unique_combinations"], 1)
            self.assertEqual(
                ct["attempt_key_uniqueness"]["draft_year,event_id,nfl_id,drill_type,drill_name,attempt"]["unique_combinations"],
                2,
            )

            pp = payload["player_play_audit"]
            self.assertEqual(pp["rows_by_season_and_type"], {"2024|PRE": 1, "2024|REG": 2})
            self.assertEqual(pp["unique_matched_players_REG_by_pos"], {"DB": 1, "TE": 1})
            self.assertEqual(pp["unique_players_with_nonnull_route_ran_REG_by_pos"], {"TE": 1})


if __name__ == "__main__":
    unittest.main()

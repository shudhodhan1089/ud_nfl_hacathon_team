"""Synthetic unit tests for execution/assess_feasibility.py (DATA-03)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from execution.assess_feasibility import assess_feasibility
from execution.build_player_index import build_player_index
from execution.extract_combine_features import extract_combine_features


class TestAssessFeasibilitySynthetic(unittest.TestCase):
    def test_feasibility_funnel_post_qc_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            raw = tmp / "raw"
            proc = tmp / "proc"
            aud = tmp / "aud"
            raw.mkdir()

            (raw / "players.csv").write_text(
                "nfl_id,display_name,draft_year,nfl_position\n"
                "1,T1,2023,TE\n"
                "2,T2,2024,TE\n"
                "3,D1,2024,CB\n"
                "4,L1,2024,DT\n",
                encoding="utf-8",
            )
            (raw / "combine_results.csv").write_text(
                "draft_year,nfl_id,combine_position,forty\n"
                "2023,1,TE,4.65\n"
                "2024,2,TE,4.70\n"
                "2024,3,DB,4.45\n"
                "2024,4,DL,4.90\n",
                encoding="utf-8",
            )
            (raw / "games.csv").write_text(
                "game_id,game_key,season,season_type,week,home_team_abbr,visitor_team_abbr\n"
                "10,10,2024,PRE,1,A,B\n"
                "20,20,2024,REG,1,A,B\n",
                encoding="utf-8",
            )

            # Build 12-frame valid sequences for GAUNTLET/OVER_SHOULDER aliases, plus
            # 1 stationary rejected attempt (s=0.4 < 1.0) in BLOCK_EXPLOSION for TE id=2
            rows = []
            for i in range(12):
                ti = i * 0.1
                si = 1.0 + 0.5 * i
                rows.append(f"2023,1,1,PLAYER,2023-03-01T10:00:{ti:06.3f},SKILL,GAUNTLET_DRILL,1,0,{si*ti*0.5:.3f},{si:.2f},0,0,0")
                rows.append(f"2023,1,1,PLAYER,2023-03-01T10:01:{ti:06.3f},SKILL,GAUNTLET_DRILL,2,0,{si*ti*0.5:.3f},{si:.2f},0,0,0")
                rows.append(f"2023,1,1,PLAYER,2023-03-01T10:02:{ti:06.3f},SKILL,OVER_THE_SHOULDER_ADJUST,1,0,{si*ti*0.5:.3f},{si:.2f},0,0,0")
                rows.append(f"2024,2,2,PLAYER,2024-03-01T10:00:{ti:06.3f},SKILL,OVER_SHOULDER_ADJUST,1,0,{si*ti*0.5:.3f},{si:.2f},0,0,0")
                # Stationary rejected attempt (s=0.4 < 1.0)
                rows.append(f"2024,2,2,PLAYER,2024-03-01T10:01:{ti:06.3f},SKILL,BLOCK_EXPLOSION,1,0,{0.4*ti:.3f},0.40,0,0,0")
                rows.append(f"2024,3,3,PLAYER,2024-03-01T10:00:{ti:06.3f},SKILL,BOX_DRILL,1,0,{si*ti*0.5:.3f},{si:.2f},0,0,0")
                rows.append(f"2024,4,4,PLAYER,2024-03-01T10:00:{ti:06.3f},SKILL,PASS_RUSH_DRILL,1,0,{si*ti*0.5:.3f},{si:.2f},0,0,0")

            (raw / "combine_tracking.csv").write_text(
                "draft_year,event_id,nfl_id,entity_type,time,drill_type,drill_name,attempt,x,y,s,a,dis,dir\n"
                + "\n".join(rows)
                + "\n",
                encoding="utf-8",
            )
            (raw / "player_play.csv").write_text(
                "game_id,play_id,nfl_id,play_nullified_by_penalty,route_ran,target,lined_up_position\n"
                "10,1,1,N,CROSS,true,TE\n"
                "20,1,1,N,CROSS,true,SLOT_WR\n"
                "20,2,3,N,NA,false,CB\n",
                encoding="utf-8",
            )

            build_player_index(raw, proc, aud)
            extract_combine_features(raw, proc, aud, qa_plots_dir=None)
            report = assess_feasibility(raw, proc, aud)

            te = report["position_summaries"]["TE"]
            self.assertIsNone(report["team_decision"])
            self.assertEqual(te["unique_raw_players"], 2)
            self.assertEqual(te["raw_combine_tracking_players"], 2)
            self.assertEqual(te["post_qc_valid_players"], 2)
            self.assertEqual(te["reg_linked_players"], 1)
            self.assertEqual(te["post_qc_reg_and_valid_feature_players"], 1)
            self.assertEqual(te["te_receiving_and_role_audit"]["reg_clean_route_players_ge_1"], 1)

            # Discrepancy 1: Rejected stationary attempt counted in raw, excluded in post-QC
            self.assertEqual(te["raw_drills_coverage"]["BLOCK_EXPLOSION"]["unique_players"], 1)
            self.assertEqual(te["post_qc_canonical_drills_coverage"]["BLOCK_EXPLOSION"]["unique_players_with_row"], 1)
            self.assertEqual(te["post_qc_canonical_drills_coverage"]["BLOCK_EXPLOSION"]["valid_players"], 0)
            self.assertEqual(te["post_qc_canonical_drills_coverage"]["BLOCK_EXPLOSION"]["total_rejected_attempts"], 1)

            # Discrepancy 2: Syntactic drill aliases split in raw, merged in post-QC canonical
            self.assertEqual(te["raw_drills_coverage"]["OVER_THE_SHOULDER_ADJUST"]["unique_players"], 1)
            self.assertEqual(te["raw_drills_coverage"]["OVER_SHOULDER_ADJUST"]["unique_players"], 1)
            canon_adj = te["post_qc_canonical_drills_coverage"]["OVER_SHOULDER_ADJUST"]
            self.assertEqual(canon_adj["valid_players"], 2)
            self.assertEqual(canon_adj["raw_drill_names_merged"], ["OVER_SHOULDER_ADJUST", "OVER_THE_SHOULDER_ADJUST"])

            self.assertEqual(report["position_summaries"]["DB"]["reg_linked_players"], 1)
            self.assertEqual(report["position_summaries"]["DL"]["reg_linked_players"], 0)
            self.assertIsNone(te["endpoint_eligible_players"])


if __name__ == "__main__":
    unittest.main()

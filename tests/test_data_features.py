"""Synthetic unit & contract tests for Combine feature extraction (DATA-05 & DATA-06)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from execution.extract_combine_features import extract_combine_features


class TestExtractCombineFeaturesSynthetic(unittest.TestCase):
    def _build_combine_only_raw(self, raw_dir: Path, shuffle: bool = False) -> None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        # Intentionally NO player_play.csv or games.csv to prove zero outcome dependence
        (raw_dir / "players.csv").write_text(
            "nfl_id,display_name,draft_year,nfl_position\n"
            "201,Player One,2024,TE\n",
            encoding="utf-8",
        )
        (raw_dir / "combine_results.csv").write_text(
            "draft_year,nfl_id,combine_position\n"
            "2024,201,TE\n",
            encoding="utf-8",
        )

        # Build 2 valid attempts of IN_ROUTE_LEFT (with turn), 1 invalid attempt (TOO_SHORT),
        # plus 1 valid attempt of FORTY_YARD_DASH (no turn) and 2 BALL rows
        rows: list[str] = []
        t = np.arange(30) * 0.1
        # Attempt 1: turn from 0 to 90 deg
        s1 = np.concatenate([np.linspace(1.0, 8.0, 10), np.linspace(8.0, 3.0, 6), np.linspace(3.0, 7.5, 14)])
        d1 = np.concatenate([np.full(10, 0.0), np.linspace(0.0, 90.0, 6), np.full(14, 90.0)])
        x1 = np.cumsum(np.r_[0.0, s1[:-1] * np.sin(np.deg2rad(d1[:-1])) * 0.1])
        y1 = np.cumsum(np.r_[0.0, s1[:-1] * np.cos(np.deg2rad(d1[:-1])) * 0.1])
        for i in range(len(t)):
            rows.append(
                f"2024,1,201,PLAYER,2024-03-01T10:00:{t[i]:06.3f},SKILL,IN_ROUTE_LEFT,1,{x1[i]:.4f},{y1[i]:.4f},{s1[i]:.4f},{d1[i]:.4f}"
            )
        # Attempt 2: slightly faster peak
        s2 = s1 * 1.05
        for i in range(len(t)):
            rows.append(
                f"2024,1,201,PLAYER,2024-03-01T10:01:{t[i]:06.3f},SKILL,IN_ROUTE_LEFT,2,{x1[i]*1.05:.4f},{y1[i]*1.05:.4f},{s2[i]:.4f},{d1[i]:.4f}"
            )
        # Attempt 3: TOO_SHORT (3 frames)
        for i in range(3):
            rows.append(
                f"2024,1,201,PLAYER,2024-03-01T10:02:0{i*0.1:.1f},SKILL,IN_ROUTE_LEFT,3,0.0,0.0,1.0,0.0"
            )
        # Separate drill: FORTY_YARD_DASH (must stay separate row, never mixed!)
        for i in range(25):
            ti = i * 0.1
            si = min(10.0, 4.0 * ti)
            rows.append(
                f"2024,2,201,PLAYER,2024-03-01T10:05:{ti:06.3f},FORTY,FORTY_YARD_DASH,1,0.0,{si*ti*0.5:.4f},{si:.4f},0.0"
            )
        # BALL noise sharing nfl_id=201
        rows.append("2024,1,201,BALL,2024-03-01T10:00:00.000,SKILL,IN_ROUTE_LEFT,1,99.0,99.0,20.0,180.0")

        if shuffle:
            rng = np.random.default_rng(42)
            rng.shuffle(rows)

        (raw_dir / "combine_tracking.csv").write_text(
            "draft_year,event_id,nfl_id,entity_type,time,drill_type,drill_name,attempt,x,y,s,dir\n"
            + "\n".join(rows)
            + "\n",
            encoding="utf-8",
        )

    def test_outcome_independence_unlike_drills_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            raw1, out1, aud1 = Path(t1) / "raw", Path(t1) / "proc", Path(t1) / "aud"
            raw2, out2, aud2 = Path(t2) / "raw", Path(t2) / "proc", Path(t2) / "aud"
            self._build_combine_only_raw(raw1, shuffle=False)
            self._build_combine_only_raw(raw2, shuffle=True)

            q1 = extract_combine_features(raw1, out1, aud1, qa_plots_dir=None)
            q2 = extract_combine_features(raw2, out2, aud2, qa_plots_dir=None)

            # Determinism under input row order perturbation
            self.assertEqual(q1["logical_hash"], q2["logical_hash"])
            self.assertEqual(q1["row_count"], 2)  # 2 distinct drills, never combined

            tbl = pq.read_table(out1 / "combine_features.parquet")
            rows = {(r["player_id"], r["canonical_drill_name"]): r for r in tbl.to_pylist()}

            in_row = rows[(201, "IN_ROUTE_LEFT")]
            self.assertEqual(in_row["n_raw_attempts"], 3)
            self.assertEqual(in_row["n_valid_attempts"], 2)
            self.assertEqual(in_row["n_rejected_attempts"], 1)
            self.assertEqual(in_row["quality_flag"], "PARTIAL_REJECTED")
            self.assertEqual(in_row["rejection_reasons"], "TOO_SHORT")
            self.assertIsNotNone(in_row["speed_retention_ratio_median"])
            self.assertIsNotNone(in_row["peak_speed_yd_s_iqr"])

            forty_row = rows[(201, "FORTY_YARD_DASH")]
            self.assertEqual(forty_row["quality_flag"], "PASS")
            self.assertIsNone(forty_row["turn_duration_s_median"])
            self.assertEqual(forty_row["turn_reason"], "NO_TURN_EVENT")
            self.assertIsNone(forty_row["peak_speed_yd_s_iqr"])  # only 1 valid attempt

            # Verify contract fields match features.schema.json required list
            schema_doc = json.loads(Path("contracts/features.schema.json").read_text(encoding="utf-8"))
            self.assertEqual(set(tbl.column_names), set(schema_doc["required"]))


if __name__ == "__main__":
    unittest.main()

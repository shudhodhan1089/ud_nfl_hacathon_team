"""End-to-end consumer integration smoke test using standalone synthetic fixture."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import jsonschema
import pyarrow.parquet as pq

from execution.assess_feasibility import assess_feasibility
from execution.build_player_index import build_player_index
from execution.extract_combine_features import extract_combine_features
from execution.inventory import build_inventory

FIXTURE_DIR = Path("tests/fixtures/synthetic_combine_bundle")


class TestConsumerIntegrationSmoke(unittest.TestCase):
    def test_end_to_end_pipeline_and_safe_consumer_join(self) -> None:
        self.assertTrue(FIXTURE_DIR.exists(), "Standalone synthetic fixture bundle missing")
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            proc = tp / "processed"
            aud = tp / "summaries"
            audit_md = tp / "schema_audit.md"

            build_inventory(FIXTURE_DIR, aud, audit_md)
            pi_audit = build_player_index(FIXTURE_DIR, proc, aud)
            cf_qc = extract_combine_features(FIXTURE_DIR, proc, aud, qa_plots_dir=None)
            feas = assess_feasibility(FIXTURE_DIR, proc, aud, aud / "data_inventory.json")

            self.assertEqual(pi_audit["row_count"], 4)
            self.assertEqual(pi_audit["total_ball_frames_excluded"], 1)
            self.assertEqual(cf_qc["row_count"], 7)
            self.assertEqual(feas["position_summaries"]["TE"]["unique_raw_players"], 2)

            # Validate against JSON schemas
            pi_schema = json.loads(Path("contracts/player_index.schema.json").read_text(encoding="utf-8"))
            cf_schema = json.loads(Path("contracts/features.schema.json").read_text(encoding="utf-8"))
            pi_rows = pq.read_table(proc / "player_index.parquet").to_pylist()
            cf_rows = pq.read_table(proc / "combine_features.parquet").to_pylist()
            for r in pi_rows:
                jsonschema.validate(r, pi_schema)
            for r in cf_rows:
                jsonschema.validate(r, cf_schema)

            # Consumer-side safe join pattern: filter to one drill before joining onto player_index
            te_index = {r["player_id"]: r for r in pi_rows if r["combine_position"] == "TE"}
            gauntlet = {r["player_id"]: r for r in cf_rows if r["canonical_drill_name"] == "GAUNTLET_DRILL"}
            joined = [
                {**p_row, "gauntlet_burst": gauntlet[pid]["burst_accel_p80_yd_s2_median"]}
                for pid, p_row in te_index.items()
                if pid in gauntlet
            ]
            self.assertEqual(len(joined), 2)  # zero row multiplication


if __name__ == "__main__":
    unittest.main()

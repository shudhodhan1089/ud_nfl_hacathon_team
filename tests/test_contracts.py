"""Contract & integration validation tests for processed Parquet artifacts (DATA-06)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import jsonschema
import pyarrow.parquet as pq


class TestProcessedContracts(unittest.TestCase):
    def test_player_index_contract_if_present(self) -> None:
        parquet_path = Path("data/processed/player_index.parquet")
        schema_path = Path("contracts/player_index.schema.json")
        if not parquet_path.exists():
            self.skipTest("data/processed/player_index.parquet not generated (integration check skipped)")

        spec = json.loads(schema_path.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(spec)
        tbl = pq.read_table(parquet_path)
        self.assertEqual(set(tbl.column_names), set(spec["required"]))

        rows = tbl.to_pylist()
        pids = [r["player_id"] for r in rows]
        self.assertEqual(len(pids), len(set(pids)), "Duplicate player_id in player_index.parquet")
        for r in rows:
            validator.validate(r)
            self.assertGreater(r["player_id"], 0)
            self.assertIsNone(r["endpoint_eligible"], "endpoint_eligible must remain null until T2 contract")

    def test_combine_features_contract_if_present(self) -> None:
        parquet_path = Path("data/processed/combine_features.parquet")
        schema_path = Path("contracts/features.schema.json")
        if not parquet_path.exists():
            self.skipTest("data/processed/combine_features.parquet not generated (integration check skipped)")

        spec = json.loads(schema_path.read_text(encoding="utf-8"))
        validator = jsonschema.Draft202012Validator(spec)
        tbl = pq.read_table(parquet_path)
        self.assertEqual(set(tbl.column_names), set(spec["required"]))

        rows = tbl.to_pylist()
        keys = [(r["player_id"], r["canonical_drill_name"]) for r in rows]
        self.assertEqual(len(keys), len(set(keys)), "Duplicate (player_id, canonical_drill_name) key")
        for r in rows:
            validator.validate(r)
            self.assertEqual(r["n_raw_attempts"], r["n_valid_attempts"] + r["n_rejected_attempts"])
            if r["path_efficiency_median"] is not None:
                self.assertGreaterEqual(r["path_efficiency_median"], 0.0)
                self.assertLessEqual(r["path_efficiency_median"], 1.0001)
            if r["n_valid_attempts"] < 2:
                self.assertIsNone(r["peak_speed_yd_s_iqr"])


if __name__ == "__main__":
    unittest.main()

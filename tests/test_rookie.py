import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from execution.build_player_index import build_player_index
from execution.extract_combine_features import extract_combine_features
from execution.consumer import audit, unique, verify
from execution.rookie import outcomes, joint

FIX = Path("tests/fixtures/synthetic_combine_bundle")


@pytest.fixture
def bundle(tmp_path):
    raw, proc, dest = [tmp_path / s for s in ("raw","processed","reports")]
    shutil.copytree(FIX, raw)
    build_player_index(raw,proc,dest)
    extract_combine_features(raw,proc,dest,qa_plots_dir=None)
    tests = pd.read_csv(raw/"combine_results.csv")
    tests.assign(combine_height=75,combine_weight=220).to_csv(raw/"combine_results.csv",index=False)
    p = pd.read_csv(raw/"player_play.csv").iloc[[0,1,2,2,2,2,2]].copy()
    p["play_id"] = range(7)
    p["game_id"] = [91001,92001,92001,92001,92001,92001,92002]
    p["play_nullified_by_penalty"] = ["N","N","N","N","Y","?", "N"]
    p["rec_yards"] = [99,12,None,None,99,99,99]
    p["separation_at_pass_forward"] = [None,2,None,None,None,None,None]
    p.assign(team_abbr="A", possession_team="A",pass_result="C").to_csv(raw/"player_play.csv",index=False)
    return raw,proc,dest


def test_clis(bundle):
    raw,proc,dest = bundle
    for name in ["verify_consumer_inputs","audit_outcome_columns","prepare_outcomes",
                 "compute_joint_eligibility","compute_joint_eligibility"]:
        command = [sys.executable,f"execution/{name}.py","--raw-dir",str(raw),"--processed-dir",
                   str(proc),"--output-dir",str(dest),"--run-type","synthetic"]
        path = dest/"joint_eligibility.csv"
        previous = path.read_bytes() if path.exists() else None
        subprocess.run(command,check=True)
        if previous:
            assert previous == path.read_bytes()
    out = pd.read_parquet(proc/"nfl_outcomes.parquet")
    te = out[out.player_id.eq(9001)].set_index("endpoint_id")
    assert te.loc["yards_per_route","outcome_value"] == 4
    assert te.loc["targets_per_route","outcome_value"] == pytest.approx(1/3)
    assert te.loc["separation_at_throw","n_observed"] == 1
    assert te.loc["yac_above_expected","eligibility_reason_code"] == "PENDING_SOURCE_DATA"
    assert set(out.player_id) == {9001,9002,9003,9004}
    assert not out[out.player_id.eq(9002)].n_opportunities.any()
    assert json.loads((dest/"outcome_qc.json").read_text())["unknown_penalty"] == 1
    assert json.loads((dest/"outcome_column_audit.json").read_text())["targeted_only"]
    assert not pd.read_parquet(proc/"player_eligibility.parquet").eligible.any()
    pd.testing.assert_frame_equal(pd.read_csv(path,dtype={"draft_year":str}),
        pd.DataFrame(json.loads((dest/"joint_eligibility.json").read_text())["rows"]))


def test_integrity(bundle):
    raw,proc,dest = bundle
    path = raw/"games.csv"
    g = pd.read_csv(path)
    pd.concat([g,g]).to_csv(path,index=False)
    with pytest.raises(ValueError,match="duplicate"):
        verify(*bundle,{})
    g.iloc[:1].to_csv(path,index=False)
    with pytest.raises(ValueError,match="Unmatched"):
        verify(*bundle,{})
    with pytest.raises(ValueError,match="null"):
        unique(pd.DataFrame({"x":[None]}),["x"])
    path = dest/"data_run_manifest.json"
    report = json.loads(path.read_text())
    report["output"]["combine_features.parquet"]["logical_hash"] = "bad"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match="hash"):
        verify(*bundle,{})


def test_unknown_and_thresholds(bundle):
    spine,f,p = verify(*bundle,{})
    p.loc[1,"rec_yards"] = None
    audit(p)
    out = outcomes(spine,p)
    assert pd.isna(out.iloc[0].outcome_value)
    p.loc[1,"rec_yards"] = -3
    out = outcomes(spine,p)
    assert out.iloc[0].outcome_value == -1
    for n in [20,50,100]:
        out.loc[0,"n_opportunities"] = n
        detail,summary = joint(spine,f.iloc[:0],out)
        rows = summary.query("endpoint_id == 'yards_per_route' and draft_year == 'ALL'")
        assert (rows.exposed == rows.threshold.le(n)).all()
        assert not rows.sensor.any()
        assert not detail.eligible.any()
    good = f.iloc[:1].assign(player_id=9001, canonical_drill_name="FORTY_YARD_DASH",
                             n_valid_attempts=1, quality_flag="PASS", peak_speed_yd_s_median=9)
    detail, summary = joint(spine,good,out)
    assert len(detail.query("eligible and endpoint_id == 'yards_per_route' and baseline == 'core'")) == 3
    p.loc[1,"rec_yards"] = 0
    assert outcomes(spine,p).iloc[0].outcome_value == 0
    p.loc[1,"t"] = None
    assert pd.isna(outcomes(spine,p).iloc[1].outcome_value)

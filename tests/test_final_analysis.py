import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from execution.final_analysis import predict, evaluate, improvement, Y, P, CORE, ROOT, SUMMARY


def test_training_only_scaling_and_labels():
    x = np.array([[1.], [2.], [3.], [100.]])
    y = np.array([1., 2., 3., -999.])
    folds = list(LeaveOneOut().split(x))
    # Training variance 2/3, standardized sum of squares 3, Ridge shrinkage 3/4.
    for value in [-999, 999]:
        y[-1] = value
        assert predict(x, y, 1, folds)[-1] == pytest.approx(2 + 98*3/4)


def test_duplicate_and_bootstrap():
    with pytest.raises(ValueError):
        evaluate(pd.DataFrame(index=[1,1]), "test")
    result = improvement(np.zeros(5), np.ones(5), np.full(5,.75))
    assert result["low"] == result["high"] == .25
    assert result["percent"] == 25


def test_exported_predictions():
    path = ROOT/"predictions/oof_predictions.parquet"
    if not path.exists():
        pytest.skip("Requires completed real analysis")
    data = pd.read_parquet(path)
    models = json.loads((SUMMARY/"model_results.json").read_text())
    assert not data.duplicated(["scenario","player_id"]).any()
    assert len(data.scenario.unique()) == len(models) == 8
    assert len(data.query("scenario == 'primary'")) == 57
    for scenario, frame in data.groupby("scenario"):
        for key in Y:
            y = frame[key]
            row = models[scenario][key]
            assert len(y) == row["comparison"]["n"]
            for name, scores in row["models"].items():
                p = frame[key+"_"+name]
                np.testing.assert_allclose(
                    [scores[k] for k in ["mae","rmse","r2","spearman"]],
                    [mean_absolute_error(y,p),root_mean_squared_error(y,p),
                     r2_score(y,p),y.corr(p,method="spearman")])
            assert row["comparison"]["gain"] == pytest.approx(
                (y-frame[key+"_M1"]).abs().mean()-(y-frame[key+"_M3"]).abs().mean())

import numpy as np
import pandas as pd
import pytest

from execution.analyze_distributions import (BASE, SENSOR, correlations, describe,
                                             weighted_mean, smd)
from execution.audit_feature_reliability import agreement, icc


def test_agreement_and_uncertainty():
    v = np.arange(25.)
    same = np.column_stack([v,v])
    assert agreement(same)["icc_a1"] == pytest.approx(1)
    assert agreement(same[:4])["status"] == "insufficient pairs"
    assert agreement(np.ones_like(same))["status"] == "constant trial"
    shifted = np.column_stack([v,v+5])
    stats = agreement(shifted)
    assert stats["spearman"] == pytest.approx(1)
    assert stats["icc_a1"] < 1
    assert stats["within_sd"] == pytest.approx(5/np.sqrt(2))
    assert agreement(shifted) == stats
    assert icc(np.column_stack([v,-v])) < 0
    shifted[0,0] = np.nan
    assert agreement(shifted)["pairs"] == 24


def test_missingness_weights_and_flags():
    x = pd.Series([1.,1,2,2,100,np.nan])
    row = describe(x)
    assert (row["outliers"],row["count"],row["missing"],row["max"]) == (1,5,1,100)
    assert np.isnan(describe(x.iloc[-1:])["median"])
    assert weighted_mean(pd.Series([0.,1,np.nan]),pd.Series([3,1,9])) == .25
    assert np.isnan(weighted_mean(pd.Series([1.]),pd.Series([0])))
    assert smd(pd.Series([1.,2]),pd.Series([0.,1])) == pytest.approx(np.sqrt(2))


def test_predictors_only():
    df = pd.DataFrame({k: np.arange(24.) for k in BASE+SENSOR})
    df["forty"] = 1
    df.loc[0,"vertical"] = np.nan
    df["target_rate"] = df["vertical"]
    result = correlations(df)
    assert set(result.left) | set(result.right) == set(BASE+SENSOR)
    assert result.loc[result.left.eq("forty"),"pearson"].isna().all()
    row = result[(result.left == "vertical") & (result.right == "broad_jump")].iloc[0]
    assert row.pairs == 23 and row.redundant

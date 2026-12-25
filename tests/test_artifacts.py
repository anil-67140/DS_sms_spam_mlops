"""Quality gate: the saved results must be consistent and good enough to ship."""

import json

import pandas as pd
import pytest

from spamdetector.predictor import ARTIFACTS


def read(name):
    return pd.read_csv(ARTIFACTS / "reports" / f"{name}.csv", index_col=0)


def test_selected_model_has_the_best_validation_f1():
    best = json.loads((ARTIFACTS / "best_model.json").read_text())
    assert best["name"] == read("metrics_validation")["f1"].idxmax()
    assert best["test_metrics"]["f1"] == pytest.approx(read("metrics_test").loc[best["name"], "f1"])


def test_every_model_clears_the_minimum_f1():
    assert (read("metrics_test")["f1"] >= 0.90).all()

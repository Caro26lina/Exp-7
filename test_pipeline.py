# test_pipeline.py
import os
import joblib
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
import numpy as np

def test_dataset_loads():
    data = load_breast_cancer()
    assert data.data.shape[0] > 0

def test_model_training_runs(tmp_path):
    data = load_breast_cancer()
    X, y = data.data, data.target
    model = RandomForestClassifier(n_estimators=10, random_state=1)
    model.fit(X, y)
    # save and load
    p = tmp_path / "m.pkl"
    joblib.dump(model, str(p))
    loaded = joblib.load(str(p))
    assert hasattr(loaded, "predict")

import os
import joblib
import numpy as np


def _ensure_model():
    os.makedirs("models", exist_ok=True)
    model_path = "models/model.pkl"
    if not os.path.exists(model_path):
        # Train a tiny model on the included sample data so tests are self-contained
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier

        df = pd.read_csv("data/sample.csv")
        X = df[["feature1", "feature2"]]
        y = df["target"]
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        joblib.dump(model, model_path)


def test_prediction():
    _ensure_model()
    model = joblib.load("models/model.pkl")
    pred = model.predict(np.array([[5, 6]]))
    assert pred[0] in [0, 1]

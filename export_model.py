"""Reproduce Signal Three's Week 3 KNN once, outside the web app."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).parent


def build_model():
    data = pd.read_csv(ROOT / "Customer Churn.csv")
    data.columns = data.columns.str.split().str.join(" ")
    X = data.drop(columns=["Age", "Churn"])
    train, test, y_train, y_test = train_test_split(
        X, data["Churn"], test_size=0.2, random_state=42
    )
    # Preserve the notebook's order of nine numeric and three binary inputs.
    before = ["Call Failure", "Subscription Length", "Charge Amount",
              "Seconds of Use", "Frequency of use"]
    after = ["Distinct Called Numbers", "Age Group", "Customer Value"]
    prepare = ColumnTransformer([
        ("usage", "passthrough", before),
        ("sms", FunctionTransformer(np.log1p), ["Frequency of SMS"]),
        ("other", "passthrough", after),
        ("complaint", "passthrough", ["Complains"]),
        ("flags", OrdinalEncoder(categories=[[1, 2], [1, 2]]), ["Tariff Plan", "Status"]),
    ])
    scale = ColumnTransformer([("numeric", StandardScaler(), list(range(9)))],
                              remainder="passthrough")
    model = make_pipeline(prepare, scale, KNeighborsClassifier(n_neighbors=5))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, train, y_train, cv=folds, scoring="f1")
    print(f"CV churn F1 {scores.mean():.3f} +/- {scores.std():.3f}")
    model.fit(train, y_train)
    predicted = model.predict(test)
    print(classification_report(y_test, predicted, digits=3))
    np.testing.assert_array_equal(confusion_matrix(y_test, predicted), [[499, 21], [29, 81]])
    joblib.dump(model, ROOT / "model.joblib", compress=3)


if __name__ == "__main__":
    build_model()

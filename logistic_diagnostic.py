"""Probe linear extrapolation using the same 512-row samples as the main experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from experiment import EXCLUDED, load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("runtime/bank.zip"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    data, _ = load_data(args.archive)
    y = data.pop("y").eq("yes").astype(int)
    x = data.drop(columns=EXCLUDED)
    categorical = x.select_dtypes(exclude="number").columns.to_list()
    numeric = [col for col in x if col not in categorical]
    rows, outputs = [], []
    for window in ("early", "recent"):
        for run in sorted((args.results / "runs").glob(f"logistic_all_{window}_512_*.csv")):
            info = json.loads(run.with_suffix(".json").read_text())
            original = pd.read_csv(run)
            train = x.iloc[info["train_rows"]]
            test = x.iloc[original.test_row].copy()
            # The diagnostic caps each numeric feature to the training min/max.
            # Test labels and feature ranges play no role in fitting these bounds.
            test[numeric] = test[numeric].clip(train[numeric].min(), train[numeric].max(), axis=1)
            prep = ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
                ("numeric", StandardScaler(), numeric),
            ])
            design = prep.fit_transform(train)
            model = LogisticRegression(max_iter=2000, C=1.0).fit(design, y.iloc[info["train_rows"]])
            prob = model.predict_proba(prep.transform(test))[:, 1]
            rows.append({
                "window": window, "seed": info["seed"],
                "original_auc": roc_auc_score(original.y, original.p),
                "clipped_auc": roc_auc_score(original.y, prob),
                "original_log_loss": log_loss(original.y, original.p),
                "clipped_log_loss": log_loss(original.y, prob),
                "original_brier": brier_score_loss(original.y, original.p),
                "clipped_brier": brier_score_loss(original.y, prob),
                "original_exact_zeros_ones": int(np.isin(original.p, [0.0, 1.0]).sum()),
            })
            outputs.append(original.assign(window=window, seed=info["seed"], clipped_p=prob))
    assert len(rows) == 10
    results = pd.DataFrame(rows)
    results.to_csv(args.results / "logistic_diagnostic.csv", index=False)
    pd.concat(outputs).to_csv(args.results / "logistic_diagnostic_predictions.csv", index=False)
    print(results.groupby("window").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()

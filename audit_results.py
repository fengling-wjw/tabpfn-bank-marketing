"""Independently audit the public results using raw data and saved probabilities."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def metrics(y, p):
    order = np.argsort(-p, kind="stable")
    positives = np.cumsum(y[order])
    endpoints = np.r_[np.flatnonzero(p[order][:-1] != p[order][1:]), len(p) - 1]
    count = int(y.sum())
    auc = (rankdata(p)[y == 1].sum() - count * (count + 1) / 2) / (count * (len(y) - count))
    ap = np.dot(np.diff(np.r_[0, positives[endpoints]]) / count,
                positives[endpoints] / (endpoints + 1))
    clipped = np.clip(p, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    loss = -np.mean(np.where(y == 1, np.log(clipped), np.log1p(-clipped)))
    return np.array([auc, ap, loss, np.mean((y - p) ** 2)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--archive", type=Path, default=Path("runtime/bank.zip"))
    args = parser.parse_args()
    results = args.results
    runs = results / "runs"
    meta = json.loads((runs / "metadata_tabpfn.json").read_text())
    assert hashlib.sha256(args.archive.read_bytes()).hexdigest() == meta["archive_sha256"]
    with zipfile.ZipFile(args.archive) as archive:
        with zipfile.ZipFile(io.BytesIO(archive.read("bank-additional.zip"))) as nested:
            raw = nested.read("bank-additional/bank-additional-full.csv")
    assert hashlib.sha256(raw).hexdigest() == meta["csv_sha256"]
    records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=";"))
    y = np.array([row["y"] == "yes" for row in records], dtype=int)
    assert (len(records), y.sum()) == (meta["rows"], meta["positives"])
    assert [key for key in records[0] if key not in {"y", *meta["excluded"]}] == meta["features"]
    for key, count in meta["unknown_counts"].items():
        assert sum(row[key] == "unknown" for row in records) == count
    for block in meta["intervals"].values():
        assert y[block["start"]:block["stop"]].sum() == block["positives"]
    keys = ["model", "variant", "window", "n", "seed"]
    names = ["auc", "ap", "log_loss", "brier"]
    stored = pd.read_csv(results / "metrics.csv").set_index(keys)
    calculated = []
    for path in sorted(runs.glob("*.csv")):
        info = json.loads(path.with_suffix(".json").read_text())
        data = pd.read_csv(path)
        np.testing.assert_array_equal(data.y, y[data.test_row])
        assert y[info["train_rows"]].sum() == info["train_positives"]
        key = tuple(info[k] for k in keys)
        values = metrics(data.y.to_numpy(), data.p.to_numpy())
        np.testing.assert_allclose(values, stored.loc[key, names].to_numpy(dtype=float), atol=1e-12)
        calculated.append([*key, *values])
    table = pd.DataFrame(calculated, columns=keys + names)
    groups = ["variant", "model", "n", "window"]
    summary = pd.read_csv(results / "summary.csv").set_index(groups).sort_index()
    for metric in names:
        for statistic in ["mean", "std"]:
            series = table.groupby(groups)[metric].agg(statistic)
            np.testing.assert_allclose(series, summary[f"{metric}_{statistic}"], atol=1e-12)
    paired_keys = ["variant", "model", "n", "seed"]
    paired = (table[table.window == "recent"].set_index(paired_keys)[names] -
              table[table.window == "early"].set_index(paired_keys)[names]).sort_index()
    published_deltas = pd.read_csv(results / "paired_deltas.csv").set_index(paired_keys).sort_index()
    np.testing.assert_allclose(paired, published_deltas[names], atol=1e-12)

    diag = pd.read_csv(results / "logistic_diagnostic.csv").set_index(["window", "seed"])
    diag_rows = pd.read_csv(results / "logistic_diagnostic_predictions.csv")
    for (window, seed), group in diag_rows.groupby(["window", "seed"]):
        original = pd.read_csv(runs / f"logistic_all_{window}_512_{seed}.csv")
        np.testing.assert_array_equal(group[["test_row", "y"]], original[["test_row", "y"]])
        # Diagnostic CSV reserializes the base probabilities through pandas.
        np.testing.assert_allclose(group["p"], original["p"], atol=1e-15, rtol=1e-14)
        for col, tag in [("p", "original"), ("clipped_p", "clipped")]:
            independent = metrics(group.y.to_numpy(), group[col].to_numpy())[[0, 2, 3]]
            expected = diag.loc[(window, seed), [f"{tag}_{m}" for m in ["auc", "log_loss", "brier"]]]
            np.testing.assert_allclose(independent, expected, atol=1e-12)
    assert len(table) == 120 and len(paired) == 60 and len(diag) == 10
    repeat_file = results / "tabpfn_repeat_audit.csv"
    if repeat_file.exists():
        repeat = pd.read_csv(repeat_file)
        written_names = {file.name for file in runs.glob("tabpfn_*.csv")}
        assert len(repeat) == 40 and set(repeat.file) == written_names
        assert repeat.test_rows.eq(1600).all() and repeat.max_abs_difference.eq(0).all()
        for row in repeat.itertuples():
            digest = hashlib.sha256((runs / row.file).read_bytes()).hexdigest()
            assert digest == row.original_sha256 == row.repeat_sha256
    print("Verified source data, 120 runs, 24 summary groups, 60 paired differences and 10 diagnostics.")


if __name__ == "__main__":
    main()

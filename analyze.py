"""Regenerate the published tables from saved predictions and run metadata."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from experiment import METHODS, SEEDS, SIZES, TEST_SEED, load_data

METRICS = ["auc", "ap", "log_loss", "brier"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--archive", type=Path, default=Path("runtime/bank.zip"),
                        help="Check row labels against the original data when available")
    parser.add_argument("--repeat-tabpfn", type=Path,
                        help="Directory from an independent rerun of all TabPFN settings")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    shared_test = None
    shared_train = {}
    repeat_deltas = []
    test_ids = np.sort(np.random.default_rng(TEST_SEED).choice(
        np.arange(32950, 41188), size=1600, replace=False))
    labels = None
    if args.archive.exists():
        data, _ = load_data(args.archive)
        labels = data.y.eq("yes").to_numpy()
    for file in sorted(args.runs.glob("*.csv")):
        info = json.loads(file.with_suffix(".json").read_text())
        values = pd.read_csv(file)
        test = values[["test_row", "y"]]
        if shared_test is None:
            shared_test = test
        assert test.equals(shared_test) and len(test) == 1600 and test.test_row.is_unique
        assert np.array_equal(test.test_row, test_ids)
        ids = info.pop("train_rows")
        assert len(ids) == len(set(ids)) == info["n"]
        bounds = {"early": (0, 16475), "recent": (16475, 32950)}
        start, stop = bounds[info["window"]]
        assert start <= min(ids) <= max(ids) < stop <= test.test_row.min()
        expected_train = np.sort(np.random.default_rng(info["seed"]).choice(
            np.arange(start, stop), size=1000, replace=False)[:info["n"]])
        assert np.array_equal(ids, expected_train)
        if labels is not None:
            assert np.array_equal(labels[test_ids], test.y)
            assert labels[ids].sum() == info["train_positives"]
        key = (info["window"], info["n"], info["seed"])
        assert shared_train.setdefault(key, ids) == ids
        y, p = values.y, values.p
        assert p.between(0, 1).all() and np.isfinite(p).all()
        if args.repeat_tabpfn and info["model"] == "TabPFN v2":
            repeat = pd.read_csv(args.repeat_tabpfn / file.name)
            assert repeat[["test_row", "y"]].equals(test)
            repeat_deltas.append(float(np.max(np.abs(p - repeat.p))))
        prior = np.full(len(y), info["train_positives"] / info["n"])
        rows.append({
            **info, "auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "mean_p": p.mean(), "test_rate": y.mean(),
            "prior_log_loss": log_loss(y, prior), "prior_brier": brier_score_loss(y, prior),
        })
    scores = pd.DataFrame(rows)
    assert len(scores) == 120
    keys = set(zip(scores.model, scores.variant, scores.window, scores.n, scores.seed))
    expected = {(m, v, w, n, s) for m in METHODS for v in ["all", "no_macro"]
                for w in ["early", "recent"] for n in (SIZES if v == "all" else [512])
                for s in SEEDS}
    assert keys == expected
    for seed in SEEDS:
        for window in ["early", "recent"]:
            assert set(shared_train[window, 128, seed]) < set(shared_train[window, 512, seed])
            assert set(shared_train[window, 512, seed]) < set(shared_train[window, 1000, seed])
    scores.to_csv(args.out / "metrics.csv", index=False)
    columns = METRICS + ["mean_p", "train_positives", "seconds", "prior_log_loss", "prior_brier"]
    group = ["variant", "model", "n", "window"]
    summary = scores.groupby(group)[columns].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.reset_index().to_csv(args.out / "summary.csv", index=False)

    pairing = ["variant", "model", "n", "seed"]
    early = scores[scores.window == "early"].set_index(pairing)
    recent = scores[scores.window == "recent"].set_index(pairing)
    delta = recent[METRICS] - early[METRICS]
    delta.reset_index().to_csv(args.out / "paired_deltas.csv", index=False)
    verification = {
        "runs": len(scores), "test_rows": len(shared_test), "training_sets": len(shared_train),
        "original_labels_checked": labels is not None,
    }
    if args.repeat_tabpfn:
        assert len(repeat_deltas) == 40
        verification["tabpfn_repeated_runs"] = len(repeat_deltas)
        verification["tabpfn_max_probability_difference"] = max(repeat_deltas)
    (args.out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(f"Verified {len(scores)} runs, {len(shared_test)} shared test rows, "
          f"{len(shared_train)} distinct training subsets.")
    print(summary[[f"{m}_mean" for m in METRICS] + ["mean_p_mean"]].round(4).to_string())
    print("\nMean paired changes, recent minus early:")
    print(delta.groupby(level=["variant", "model", "n"]).mean().round(4).to_string())


if __name__ == "__main__":
    main()

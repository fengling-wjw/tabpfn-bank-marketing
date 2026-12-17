"""Recompute expanded PDF tables 2, 4, and 8 from the row-level run files."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from audit_results import metrics


def read_runs(folder):
    runs = {}
    for path in sorted(folder.glob("*_all_*.csv")):
        meta = json.loads(path.with_suffix(".json").read_text())
        # Match the published CSV parsing convention. Near 0 or 1, a change
        # of one floating-point unit can affect the logarithmic loss.
        frame = pd.read_csv(path)
        rows = list(frame[["test_row", "y", "p"]].itertuples(index=False, name=None))
        key = tuple(meta[field] for field in ["model", "n", "window", "seed"])
        assert key not in runs and len(rows) == 1600
        runs[key] = (meta, rows)
    assert len(runs) == 90
    reference = [(i, y) for i, y, _ in next(iter(runs.values()))[1]]
    assert len({i for i, _ in reference}) == 1600
    assert all([(i, y) for i, y, _ in rows] == reference for _, rows in runs.values())
    return runs


def recompute(runs):
    sizes = [128, 512, 1000]
    names = {"TabPFN v2": "TabPFN v2", "CatBoost": "CatBoost", "Logistic regression": "逻辑回归"}
    counts = defaultdict(dict)
    values = {}
    top = defaultdict(list)
    for (model, n, window, seed), (meta, predictions) in runs.items():
        bucket = counts[n, window]
        sample = (meta["train_rows"], meta["train_positives"])
        assert bucket.setdefault(seed, sample) == sample
        _, labels, probs = zip(*predictions)
        values[model, n, window, seed] = metrics(np.array(labels), np.array(probs))
        if n == 512 and window == "recent":
            ranked = sorted(predictions, key=lambda r: (-r[2], r[0]))
            top[model].append(sum(y for _, y, _ in ranked[:160]))

    tables = {2: [], 4: [], 8: []}
    for n in sizes:
        early, recent = [[v[1] for v in counts[n, window].values()]
                         for window in ["early", "recent"]]
        assert len(early) == len(recent) == 5
        cells = [f"{mean(x):.1f}（{min(x)}-{max(x)}）" for x in [early, recent]]
        tables[2].append([f"{n:,}", *cells, f"{mean(early)/n:.2%} / {mean(recent)/n:.2%}"])
        for model, label in names.items():
            changes = [values[model, n, "recent", seed] - values[model, n, "early", seed]
                       for seed in sorted(counts[n, "early"])]
            auc, loss = np.array(changes)[:, [0, 2]].T
            cells = [f"{sum(x > 0)}/5 {min(x):+.3f} 到 {max(x):+.3f}" for x in [auc, -loss]]
            tables[4].append([f"{n:,}", label, *cells])
    positives = sum(y for _, y, _ in next(iter(runs.values()))[1])
    for model, label in names.items():
        hits = top[model]
        assert len(hits) == 5
        avg = mean(hits)
        tables[8].append([label, f"{avg:.1f}（{min(hits)}-{max(hits)}）",
                          f"{avg/160:.2%}", f"{avg/positives:.2%}", f"{10*avg/positives:.2f}"])
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--pdf", type=Path)
    args = parser.parse_args()
    tables = recompute(read_runs(args.runs))
    if args.pdf:
        from pypdf import PdfReader

        def compact(text):
            return re.sub(r"\s+", "", text)

        pages = [compact(page.extract_text()) for page in PdfReader(args.pdf).pages]
        for number, page in {2: 3, 4: 6, 8: 9}.items():
            for row in tables[number]:
                assert compact("".join(row)) in pages[page - 1], (number, row)
    for number, rows in tables.items():
        print(f"Table {number} ({len(rows)} rows)")
        for row in rows:
            print(" | ".join(row))


if __name__ == "__main__":
    main()

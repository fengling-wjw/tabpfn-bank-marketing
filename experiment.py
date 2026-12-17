"""Run the fixed, chronological small-sample comparison."""
import argparse
import hashlib
import io
import json
import platform
import time
import urllib.request
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from tabpfn import TabPFNClassifier

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
MODEL_URL = ("https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/main/"
             "tabpfn-v2-classifier-v2_default.ckpt")
DATA_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
MODEL_SHA256 = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
SEEDS = [17, 31, 53, 71, 97]
SIZES = [128, 512, 1000]
TEST_SEED = 20261217
EXCLUDED = ["duration", "campaign"]
MACRO = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
METHODS = ["TabPFN v2", "CatBoost", "Logistic regression"]


def fetch(url, path):
    if not path.exists():
        temporary = path.with_suffix(".download")
        with urllib.request.urlopen(url, timeout=90) as response:
            temporary.write_bytes(response.read())
        temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(path):
    with zipfile.ZipFile(path) as outer:
        with zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip"))) as inner:
            raw = inner.read("bank-additional/bank-additional-full.csv")
    data = pd.read_csv(io.BytesIO(raw), sep=";")
    assert data.shape == (41188, 21) and set(data.y) == {"yes", "no"}
    return data, hashlib.sha256(raw).hexdigest()


def train_predict(method, train, target, test, cat, args, seed):
    numeric = [col for col in train if col not in cat]
    if method == "Logistic regression":
        transform = ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat),
            ("numeric", StandardScaler(), numeric),
        ])
        model = make_pipeline(transform, LogisticRegression(max_iter=2000, C=1.0))
        return model.fit(train, target).predict_proba(test)[:, 1]

    if method == "CatBoost":
        model = CatBoostClassifier(
            iterations=350, depth=5, learning_rate=0.05, loss_function="Logloss",
            verbose=False, random_seed=seed, thread_count=4, allow_writing_files=False,
            cat_features=cat,
        )
        return model.fit(train, target).predict_proba(test)[:, 1]

    encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    train, test = train.copy(), test.copy()
    train[cat] = encoder.fit_transform(train[cat]).astype("int32")
    test[cat] = encoder.transform(test[cat]).astype("int32")
    model = TabPFNClassifier(
        device=args.device, model_path=args.work / MODEL_URL.rsplit("/", 1)[1],
        n_estimators=4, random_state=seed, fit_mode="fit_preprocessors",
        categorical_features_indices=[train.columns.get_loc(col) for col in cat],
    )
    model.fit(train.to_numpy(dtype=np.float32), target)
    batches = [
        model.predict_proba(test.iloc[start:start + 400].to_numpy(dtype=np.float32))[:, 1]
        for start in range(0, len(test), 400)
    ]
    return np.concatenate(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runtime"))
    parser.add_argument("--out", type=Path, default=Path("results/runs"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--only", choices=METHODS, help="Run one method using identical splits")
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.work / "bank.zip"
    checkpoint = args.work / MODEL_URL.rsplit("/", 1)[1]
    methods = METHODS if args.only is None else [args.only]
    archive_hash = fetch(DATA_URL, archive)
    model_hash = fetch(MODEL_URL, checkpoint) if "TabPFN v2" in methods else None
    if archive_hash != DATA_SHA256 or model_hash not in (None, MODEL_SHA256):
        raise ValueError("Input hash differs from the published experiment.")
    data, data_hash = load_data(archive)
    torch.set_num_threads(4)
    if args.device == "cuda" and "TabPFN v2" in methods:
        assert torch.cuda.is_available(), "CUDA is unavailable"
    y = data.pop("y").eq("yes").astype(int).to_numpy()
    x = data.drop(columns=EXCLUDED)
    categorical = x.select_dtypes(exclude="number").columns.to_list()
    x[categorical] = x[categorical].fillna("unknown").astype(str)
    first, last = int(len(x) * .4), int(len(x) * .8)
    spans = {"early": (0, first), "recent": (first, last), "future": (last, len(x))}
    test_pool = np.arange(last, len(x))
    # Fixed random sample of the future interval, chosen without looking at labels.
    test_ids = np.sort(np.random.default_rng(TEST_SEED).choice(
        test_pool, size=100 if args.pilot else 1600, replace=False
    ))
    metadata = {
        "rows": len(x), "original_features": len(data.columns), "features": x.columns.tolist(),
        "categorical": categorical, "excluded": EXCLUDED, "ablation_removed": MACRO,
        "unknown_counts": {col: int(x[col].eq("unknown").sum()) for col in categorical},
        "numeric_nulls": int(x.select_dtypes(include="number").isna().sum().sum()),
        "positives": int(y.sum()), "intervals": {
            k: {"start": a, "stop": b, "n": b-a, "positives": int(y[a:b].sum())}
            for k, (a, b) in spans.items()
        },
        "test_seed": TEST_SEED, "test_n": len(test_ids), "test_positives": int(y[test_ids].sum()),
        "archive_sha256": archive_hash, "csv_sha256": data_hash, "model_sha256": model_hash,
        "python": platform.python_version(), "device": args.device, "pilot": args.pilot,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_cuda": torch.version.cuda,
        "versions": {pkg: version(pkg) for pkg in
                     ["numpy", "pandas", "scikit-learn", "torch", "tabpfn", "catboost"]},
    }
    for method in methods:
        tag = {"TabPFN v2":"tabpfn", "CatBoost":"catboost", "Logistic regression":"logistic"}[method]
        (args.out / f"metadata_{tag}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for variant in (["all"] if args.pilot else ["all", "no_macro"]):
            sizes = [128] if args.pilot else SIZES if variant == "all" else [512]
            features = x if variant == "all" else x.drop(columns=MACRO)
            for span in ["early", "recent"] if not args.pilot else ["early"]:
                a, b = spans[span]
                for seed in SEEDS[:1] if args.pilot else SEEDS:
                    # Same rows across methods and ablations, nested across budgets.
                    rng = np.random.default_rng(seed)
                    sample = rng.choice(np.arange(a, b), size=max(SIZES), replace=False)
                    for n in sizes:
                        ids = np.sort(sample[:n])
                        assert ids.max() < test_ids.min() and len(np.unique(y[ids])) == 2
                        run = args.out / f"{tag}_{variant}_{span}_{n}_{seed}.csv"
                        start = time.perf_counter()
                        prob = train_predict(method, features.iloc[ids], y[ids],
                                             features.iloc[test_ids], categorical, args, seed)
                        elapsed = time.perf_counter() - start
                        assert np.isfinite(prob).all() and ((0 <= prob) & (prob <= 1)).all()
                        pd.DataFrame({"test_row": test_ids, "y": y[test_ids], "p": prob}).to_csv(run, index=False)
                        run.with_suffix(".json").write_text(json.dumps({
                            "model": method, "variant": variant, "window": span,
                            "n": n, "seed": seed, "train_positives": int(y[ids].sum()),
                            "train_rows": ids.tolist(), "seconds": elapsed,
                        }) + "\n")
                        print(f"{run.stem}: {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()

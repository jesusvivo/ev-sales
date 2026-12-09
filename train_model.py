"""Compare the baseline with a candidate, refit the winner, and export predictions."""

import hashlib
import json
import platform
import shutil
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
TARGET = "Will_Buy_EV"
CAT = [
    "Gender", "City_Type", "Current_Car_Type", "Home_Charging_Possible",
    "Subsidy_Available", "Range_Anxiety_Level",
]
COMMON = dict(random_state=42, n_jobs=4, verbosity=-1,
              deterministic=True, force_col_wise=True)
CONFIGS = {
    "baseline": dict(class_weight="balanced", learning_rate=0.1, n_estimators=100),
    "candidate": dict(class_weight=None, learning_rate=0.03, n_estimators=2000),
}


def prepare_features(frame, reference=None):
    features = frame.drop(columns=TARGET, errors="ignore").copy()
    if reference is not None:
        features = features.loc[:, reference.columns]
    for col in CAT:
        if col not in features.columns:
            continue
        if reference is None:
            features[col] = features[col].astype("category")
        else:
            unknown = features[col].notna() & ~features[col].isin(reference[col].cat.categories)
            if unknown.any():
                raise ValueError(f"Unseen categories in {col}: {features.loc[unknown, col].unique()}")
            features[col] = features[col].astype(reference[col].dtype)
    return features


def make_model(name, iterations=None):
    params = {**COMMON, **CONFIGS[name]}
    if iterations is not None:
        params["n_estimators"] = iterations
    return LGBMClassifier(**params, metric="auc")


def cross_validate(X, y, folds=5):
    """Select tree counts inside each training fold; score untouched outer folds.

    Assumes independent rows. Use time/group splits if dataset provenance requires it.
    """
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    records = []
    oof = pd.DataFrame({"id": X["id"], "actual": y})
    for name in CONFIGS:
        oof[name] = np.nan

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y), 1):
        inner_train, inner_valid = train_test_split(
            train_idx, test_size=0.15, stratify=y.iloc[train_idx], random_state=42 + fold,
        )
        candidate_X = X.drop(columns="id")
        selector = make_model("candidate")
        selector.fit(
            candidate_X.iloc[inner_train], y.iloc[inner_train],
            eval_X=candidate_X.iloc[inner_valid], eval_y=y.iloc[inner_valid],
            callbacks=[early_stopping(100, first_metric_only=True, verbose=False)],
        )
        iterations = selector.best_iteration_
        print(f"Fold {fold}/{folds}: selected {iterations} trees on inner validation", flush=True)

        for name in CONFIGS:
            features = X if name == "baseline" else candidate_X
            trees = 100 if name == "baseline" else iterations
            model = make_model(name, trees)
            model.fit(features.iloc[train_idx], y.iloc[train_idx])
            yes_index = list(model.classes_).index(1)
            probabilities = model.predict_proba(features.iloc[valid_idx])[:, yes_index]
            actual = y.iloc[valid_idx]
            oof.loc[valid_idx, name] = probabilities
            record = dict(
                fold=fold, model=name, iterations=int(trees),
                roc_auc=float(roc_auc_score(actual, probabilities)),
                log_loss=float(log_loss(actual, probabilities)),
                mean_probability=float(probabilities.mean()),
                positive_rate=float(actual.mean()),
            )
            records.append(record)
            print(f"  {name}: AUC={record['roc_auc']:.6f}, log loss={record['log_loss']:.6f}", flush=True)

    results = pd.DataFrame(records)
    summary = results.groupby("model").agg(
        auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
        log_loss_mean=("log_loss", "mean"), iterations_median=("iterations", "median"),
    )
    assert oof.notna().all().all()
    for name in CONFIGS:
        summary.loc[name, "oof_auc"] = roc_auc_score(oof["actual"], oof[name])
        summary.loc[name, "oof_log_loss"] = log_loss(oof["actual"], oof[name])
    selected = str(summary["auc_mean"].idxmax())
    trees = int(summary.loc[selected, "iterations_median"])
    report = {
        "selection_metric": "mean outer-fold ROC-AUC",
        "validation": "5-fold shuffled stratified CV; inner 15% holdout for early stopping".replace("5-fold", f"{folds}-fold"),
        "assumption": "Rows are independent; no temporal or group identifiers supplied.",
        "selected_model": selected,
        "final_iterations": trees,
        "folds": records,
        "summary": summary.to_dict(orient="index"),
        "candidate_auc_wins": int((
            results.pivot(index="fold", columns="model", values="roc_auc")["candidate"]
            > results.pivot(index="fold", columns="model", values="roc_auc")["baseline"]
        ).sum()),
    }
    print(summary.to_string(), flush=True)
    return report, oof


def fit_final(X, y, report):
    name = report["selected_model"]
    features = X if name == "baseline" else X.drop(columns="id")
    model = make_model(name, report["final_iterations"])
    model.fit(features, y)
    print(f"Refitted {name} on all {len(y):,} rows with {model.n_estimators} trees", flush=True)
    return model, features


def write_submission(model, features, test_df, sample, path):
    test_X = prepare_features(test_df, reference=features)
    assert sample.columns.tolist() == ["id", TARGET]
    assert sample["id"].is_unique and test_df["id"].is_unique
    assert len(sample) == len(test_df)
    assert set(sample["id"]) == set(test_df["id"])
    yes_index = list(model.classes_).index(1)
    probabilities = pd.Series(model.predict_proba(test_X)[:, yes_index], index=test_df["id"])
    submission = sample.copy()
    submission[TARGET] = submission["id"].map(probabilities)
    assert submission[TARGET].notna().all() and submission[TARGET].between(0, 1).all()
    submission.to_csv(path, index=False)
    saved = pd.read_csv(path)
    assert saved.shape == sample.shape and saved.columns.equals(sample.columns)
    assert saved["id"].equals(sample["id"])
    assert saved[TARGET].notna().all() and saved[TARGET].between(0, 1).all()
    print(f"Validated {len(saved):,} predictions in {path}", flush=True)
    return submission


def run_training():
    train = pd.read_csv(ROOT / "data/train.csv")
    X = prepare_features(train)
    y = train[TARGET].map({"No": 0, "Yes": 1})
    assert y.notna().all(), "Unexpected target labels"
    y = y.astype(int)
    report, oof = cross_validate(X, y)
    model, features = fit_final(X, y, report)
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    joblib.dump(model, artifacts / "model.joblib")
    restored = joblib.load(artifacts / "model.joblib")
    np.testing.assert_array_equal(
        model.predict_proba(features.iloc[:100]), restored.predict_proba(features.iloc[:100]),
    )
    report["training_rows"] = len(train)
    report["features"] = features.columns.tolist()
    report["target_mapping"] = {"No": 0, "Yes": 1}
    report["parameters"] = model.get_params()
    report["versions"] = dict(python=platform.python_version(), lightgbm=lightgbm.__version__,
                              sklearn=sklearn.__version__, pandas=pd.__version__, numpy=np.__version__)
    report["data_sha256"] = {
        name: hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest()
        for name in ["train.csv", "test.csv", "sample_submission.csv"]
    }
    (artifacts / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    oof.to_csv(artifacts / "oof_predictions.csv", index=False)
    path = ROOT / "data/submission.csv"
    backup = ROOT / "data/submission_baseline.csv"
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)
    submission = write_submission(
        restored, features, pd.read_csv(ROOT / "data/test.csv"),
        pd.read_csv(ROOT / "data/sample_submission.csv"), path,
    )
    return model, report, submission


if __name__ == "__main__":
    run_training()

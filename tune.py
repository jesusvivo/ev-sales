"""Small nested LightGBM search, compared with the preserved 0.94128 submission."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from train_model import COMMON, ROOT, TARGET, prepare_features, write_submission

REFERENCE = ROOT / "artifacts/runs/public_0.94128"
OUTPUT = ROOT / "artifacts/tuning"
FOUR = ["Environmental_Concern_Level", "Subsidy_Available", "Annual_Income_USD", "Range_Anxiety_Level"]
# Fixed before scoring outer folds. No additional dependencies or adaptive search.
TRIALS = {
    "full_default": {"features": "full", "params": {}},
    "full_small": {"features": "full", "params": dict(num_leaves=15, min_child_samples=300, reg_lambda=5.0)},
    "full_regularized": {"features": "full", "params": dict(min_child_samples=300, reg_lambda=5.0)},
    "full_larger": {"features": "full", "params": dict(num_leaves=63, min_child_samples=300, reg_lambda=5.0)},
    "full_sampling": {"features": "full", "params": dict(min_child_samples=100, reg_lambda=1.0, colsample_bytree=0.9, subsample=0.8, subsample_freq=1)},
    "full_finer_bins": {"features": "full", "params": dict(min_child_samples=100, reg_lambda=5.0, max_bin=511)},
    "four_default": {"features": "four", "params": {}},
    "four_small": {"features": "four", "params": dict(num_leaves=15, min_child_samples=300, reg_lambda=5.0)},
}
MIN_GAIN = 0.0002
MIN_WINS = 4


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def preserve_reference():
    if (REFERENCE / "manifest.json").exists():
        return
    public = json.loads((ROOT / "artifacts/public_submission.json").read_text())
    sources = {
        "train_model.py": ROOT / "train_model.py",
        "model.joblib": ROOT / "artifacts/model.joblib",
        "validation.json": ROOT / "artifacts/validation.json",
        "oof_predictions.csv": ROOT / "artifacts/oof_predictions.csv",
        "submission.csv": ROOT / "data/submission.csv",
        "notebook.ipynb": ROOT / "notebook.ipynb",
    }
    if not all(path.exists() for path in sources.values()):
        raise FileNotFoundError("Run python train_model.py first to recreate the reference model and submission.")
    digest = hashlib.sha256(sources["submission.csv"].read_bytes()).hexdigest()
    if digest != public["submission_sha256"]:
        raise ValueError("Current submission differs from the recorded 0.94128 file; restore that run before tuning.")
    REFERENCE.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        shutil.copy2(source, REFERENCE / name)
    save_json(REFERENCE / "manifest.json", {
        **public, "files": {name: hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() for name in sources},
    })


def features_for(X, trial):
    return X.loc[:, FOUR] if TRIALS[trial]["features"] == "four" else X


def make_trial(trial, trees=2000):
    return LGBMClassifier(
        **COMMON, class_weight=None, learning_rate=0.03, n_estimators=trees,
        metric="auc", **TRIALS[trial]["params"],
    )


def run_search():
    preserve_reference()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reference = json.loads((REFERENCE / "validation.json").read_text())
    manifest = json.loads((REFERENCE / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        assert hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() == expected, name
    for name, expected in reference["data_sha256"].items():
        assert hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() == expected, name

    train = pd.read_csv(ROOT / "data/train.csv")
    X = prepare_features(train).drop(columns="id")
    y = train[TARGET].map({"No": 0, "Yes": 1})
    assert y.notna().all()
    y = y.astype(int)
    old_oof = pd.read_csv(REFERENCE / "oof_predictions.csv")
    assert old_oof["id"].equals(train["id"]) and old_oof["actual"].equals(y)
    versions = dict(lightgbm=lightgbm.__version__, sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__)
    cache_key = hashlib.sha256(json.dumps({
        "trials": TRIALS, "common": COMMON, "versions": versions,
        "data": reference["data_sha256"], "protocol_version": 1,
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ["tune.py", "train_model.py"]
        },
    }, sort_keys=True).encode()).hexdigest()[:12]
    cache = OUTPUT / cache_key
    cache.mkdir(exist_ok=True)
    records, search_records = [], []
    oof = pd.DataFrame({"id": train["id"], "actual": y, "current": old_oof["candidate"]})
    for name in ["four_features", "tuned_full", "tuned_four"]:
        oof[name] = np.nan

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y), 1):
        inner_train, inner_valid = train_test_split(
            train_idx, test_size=0.15, stratify=y.iloc[train_idx], random_state=42 + fold,
        )
        fold_trials = {}
        for trial in TRIALS:
            path = cache / f"fold_{fold}_{trial}_inner.json"
            if path.exists():
                result = json.loads(path.read_text())
            else:
                features = features_for(X, trial)
                selector = make_trial(trial)
                selector.fit(
                    features.iloc[inner_train], y.iloc[inner_train],
                    eval_X=features.iloc[inner_valid], eval_y=y.iloc[inner_valid],
                    callbacks=[early_stopping(100, first_metric_only=True, verbose=False)],
                )
                result = dict(fold=fold, trial=trial, iterations=int(selector.best_iteration_),
                              inner_auc=float(selector.best_score_["valid_0"]["auc"]))
                save_json(path, result)
            fold_trials[trial] = result
            search_records.append(result)
            print(f"Fold {fold}/5 | {trial}: inner AUC={result['inner_auc']:.6f}, trees={result['iterations']}", flush=True)

        choices = {
            "current": "full_default",
            "four_features": "four_default",
            "tuned_full": max((t for t in TRIALS if TRIALS[t]["features"] == "full"), key=lambda t: fold_trials[t]["inner_auc"]),
            "tuned_four": max((t for t in TRIALS if TRIALS[t]["features"] == "four"), key=lambda t: fold_trials[t]["inner_auc"]),
        }
        predictions = {"full_default": old_oof["candidate"].iloc[valid_idx].to_numpy()}
        old_fold = next(r for r in reference["folds"] if r["fold"] == fold and r["model"] == "candidate")
        assert fold_trials["full_default"]["iterations"] == old_fold["iterations"]
        for name, trial in choices.items():
            trees = fold_trials[trial]["iterations"]
            if trial not in predictions:
                path = cache / f"fold_{fold}_{trial}_outer.npy"
                if path.exists():
                    probabilities = np.load(path)
                else:
                    features = features_for(X, trial)
                    model = make_trial(trial, trees)
                    model.fit(features.iloc[train_idx], y.iloc[train_idx])
                    probabilities = model.predict_proba(features.iloc[valid_idx])[:, list(model.classes_).index(1)]
                    temporary = path.with_suffix(".npy.tmp")
                    with temporary.open("wb") as stream:
                        np.save(stream, probabilities)
                    temporary.replace(path)
                assert len(probabilities) == len(valid_idx)
                predictions[trial] = probabilities
            probabilities = predictions[trial]
            oof.loc[valid_idx, name] = probabilities
            record = dict(fold=fold, model=name, trial=trial, iterations=trees,
                          roc_auc=float(roc_auc_score(y.iloc[valid_idx], probabilities)),
                          log_loss=float(log_loss(y.iloc[valid_idx], probabilities)))
            records.append(record)
            print(f"  OUTER {name} ({trial}): AUC={record['roc_auc']:.6f}, log loss={record['log_loss']:.6f}", flush=True)
        save_json(OUTPUT / "progress.json", {"folds": records, "search": search_records})

    assert oof.notna().all().all()
    frame = pd.DataFrame(records)
    summary = frame.groupby("model").agg(auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"), log_loss_mean=("log_loss", "mean"))
    paired = frame.pivot(index="fold", columns="model", values="roc_auc").subtract(
        frame.loc[frame.model.eq("current")].set_index("fold")["roc_auc"], axis=0,
    )
    for name in summary.index:
        summary.loc[name, "auc_gain"] = paired[name].mean()
        summary.loc[name, "fold_wins"] = int(paired[name].gt(0).sum())
        summary.loc[name, "oof_auc"] = roc_auc_score(y, oof[name])
    eligible = summary[(summary.auc_gain >= MIN_GAIN) & (summary.fold_wins >= MIN_WINS)]
    selected = "current" if eligible.empty else str(eligible.auc_mean.idxmax())
    report = {
        "reference": "public_0.94128", "public_auc_reference": 0.94128,
        "protocol": "Same five outer folds as the current model; settings and tree counts selected on an inner 15% holdout, followed by outer training refit.",
        "score_scope": "Tuned scores evaluate the search procedure; its chosen settings can differ by fold. Outer scores also select the feature/search approach.",
        "promotion_rule": {"min_mean_auc_gain": MIN_GAIN, "min_fold_wins": MIN_WINS,
                           "note": "Practical cutoff declared before the run, not a statistical significance test."},
        "selected": selected, "trials": TRIALS, "summary": summary.to_dict(orient="index"),
        "paired_auc_deltas": paired.to_dict(orient="list"), "folds": records,
        "search": search_records, "versions": versions, "data_sha256": reference["data_sha256"],
    }
    if selected != "current":
        winners = frame.loc[frame.model.eq(selected), "trial"].tolist()
        counts = Counter(winners)
        inner_means = pd.DataFrame(search_records).groupby("trial").inner_auc.mean()
        trial = max(sorted(counts), key=lambda t: (counts[t], inner_means[t]))
        trees = int(np.median([r["iterations"] for r in search_records if r["trial"] == trial]))
        report["final_trial"] = trial
        report["final_iterations"] = trees
        report["final_settings_rule"] = "Most frequently selected setting across folds; ties use mean inner AUC. Median tree count for that setting across all five inner fits."
        features = features_for(X, trial)
        model = make_trial(trial, trees)
        model.fit(features, y)
        model_path = OUTPUT / "model.joblib"
        joblib.dump(model, model_path)
        restored = joblib.load(model_path)
        np.testing.assert_array_equal(model.predict_proba(features.iloc[:100]), restored.predict_proba(features.iloc[:100]))
        report["final_parameters"] = model.get_params()
        report["features"] = features.columns.tolist()
        report["training_rows"] = len(train)
        path = ROOT / "data/submission_tuned.csv"
        submission = write_submission(restored, features, pd.read_csv(ROOT / "data/test.csv"),
                                      pd.read_csv(ROOT / "data/sample_submission.csv"), path)
        report["submission"] = str(path.relative_to(ROOT))
        report["submission_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["submission_rows"] = len(submission)
    oof.to_csv(OUTPUT / "oof_predictions.csv", index=False)
    save_json(ROOT / "artifacts/tuning.json", report)
    print(summary.to_string(), flush=True)
    print(f"Selected: {selected}", flush=True)
    return report


if __name__ == "__main__":
    run_search()

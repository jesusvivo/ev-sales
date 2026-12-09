# Predicting EV Purchases

My solution for Kaggle's [Predicting Electric Vehicle Purchases](https://www.kaggle.com/competitions/playground-series-s6e9)
(Playground Series S6E9).

The task is to predict the probability of `Will_Buy_EV = Yes` for each test row.
The competition scores submissions using **ROC AUC**.

## Result

| Leaderboard | ROC AUC | Rank |
| --- | ---: | ---: |
| Public (September 13, 2026) | 0.94128 | 1,367 / 1,746 |
| Private (final) | **0.94076** | **2,734 / 3,575** |

One submission, the 880-tree LightGBM below. The private score is 0.00052 below the
public one and 0.00092 below mean CV. The rank doubled because the leaderboard did:
relative position barely moved, from 78% down the public board on September 13 to
76% down the final private one. The tuned model from the later experiments was never
submitted.

| Metric | Baseline | Submitted model |
| --- | ---: | ---: |
| Mean ROC AUC across 5 folds | 0.941075 | **0.941683** |
| Standard deviation across folds | 0.000932 | 0.000855 |
| Mean log loss | 0.317934 | **0.226767** |

Higher AUC means better ranking of buyers. Log loss is an extra local check; it
does not affect the Kaggle score. The submitted model improved AUC in all five folds,
but the gain is small. The table shows local validation results.

The public score is **0.000403 below** the mean CV score. The baseline was never
scored on the leaderboard, so the two models are compared on CV only.

The submitted model is one LightGBM classifier with **880 trees**, trained on all
**668,665 labeled rows**. It uses a learning rate of 0.03, no class weights, and no
`id` feature. The submission has 286,571 predictions.

Full scores, settings, package versions, and input file hashes are in
[`artifacts/validation.json`](artifacts/validation.json).

## Experiments after the submission

A tuned model using all 13 features improved AUC in **all five folds**. It was
never submitted, so it has no leaderboard score.

| Approach | Mean CV AUC | Change vs. submitted model | Folds won |
| --- | ---: | ---: | ---: |
| Submitted model | 0.941683 | | |
| Four features, same settings | 0.940676 | -0.001007 | 0 / 5 |
| Four features, tuned settings | 0.940770 | -0.000913 | 0 / 5 |
| All features, tuned settings | **0.942365** | **+0.000682** | **5 / 5** |

Removing the weaker features hurt the score. Low training importance did not mean
they were safe to remove.

All five folds chose the same settings: `max_bin=511`, `min_child_samples=100`,
and `reg_lambda=5`. These allow finer splits on numeric values and add more
regularization. Learning rate stays at 0.03 and each tree has at most 31 leaves.
We tested these settings together, so the gain cannot be assigned to one change.

Mean log loss also improved, from 0.226767 to 0.225544. The AUC gains by fold were
0.000842, 0.000525, 0.000640, 0.000665, and 0.000738.

The new model was trained on all 668,665 rows with **1,252 trees**, the median tree
count selected across the five training splits. Its file is
`data/submission_tuned.csv`, with 286,571 validated predictions.
Full search results are in [`artifacts/tuning.json`](artifacts/tuning.json).

## Data

| File | Rows | Contents |
| --- | ---: | --- |
| `data/train.csv` | 668,665 | ID, 13 features, and target |
| `data/test.csv` | 286,571 | ID and 13 features |
| `data/sample_submission.csv` | 286,571 | Expected IDs and output columns |

The target is `Will_Buy_EV`: **17.46% Yes**, 82.54% No.

There are seven numeric features, including age, income, commute distance, and
charging station counts. Six categorical features describe gender, city type,
current car, home charging, subsidies, and range anxiety. LightGBM handles these
as categories. The training data has no missing values.

Input data, saved models, and submission files stay local and are excluded from Git.

## How to run

Tested with Python 3.14.5. Download the files from the competition's
[Data page](https://www.kaggle.com/competitions/playground-series-s6e9/data),
put the three CSVs in `data/`, then run:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_model.py
```

On macOS, LightGBM also needs the OpenMP runtime (`brew install libomp` if missing).

You can also open `notebook.ipynb` in VS Code and select the `.venv` Python kernel.
Run it from top to bottom to repeat training. The last two cells can read saved
results without training again.

```text
ev-sales/
├── README.md
├── requirements.txt
├── notebook.ipynb          # Data review, training, and saved results
├── train_model.py          # Validation, final training, and submission export
├── tune.py                 # Small search and four-feature comparison
├── data/                   # Local CSV inputs and submissions
└── artifacts/
    ├── validation.json     # Small results report, included in Git
    ├── tuning.json         # Search results, included in Git
    ├── model.joblib        # Saved model, local only
    └── oof_predictions.csv # Predictions for held-out training rows, local only
```

The training code stays in one script while the project is small.

To repeat the tuning experiments after the baseline run:

```bash
python tune.py
```

`tune.py` compares eight fixed settings, including two that use only environmental
concern, subsidies, income, and range anxiety. It chooses settings and tree counts
inside each training fold, then scores separate held-out rows. The scoring rows do
not choose the settings for their fold.

The script keeps the submitted model unless another approach gains at least 0.0002
mean AUC and wins in at least four of five folds. This is a practical cutoff set
before the run, not a statistical significance test. It saves each completed trial
so an interrupted search can resume.

The model and submission that scored 0.94128 are preserved in
`artifacts/runs/public_0.94128/`. A fresh checkout recreates them with
`python train_model.py`; the tuning script checks the submission's file hash before
using it as the reference. Its public score and file hash are recorded in
[`artifacts/public_submission.json`](artifacts/public_submission.json).

If a candidate passes, the script trains it on all labeled rows and writes
`data/submission_tuned.csv` and `artifacts/tuning/model.joblib`. Search results go
to `artifacts/tuning.json`. The submitted file stays at `data/submission.csv`.

## Validation

We use ROC AUC to choose the model, matching the competition's
[evaluation metric](https://www.kaggle.com/competitions/playground-series-s6e9/overview/citation).
Log loss helps us inspect the probabilities, but model selection is based on AUC.

1. Split the training data into five parts, keeping a similar share of buyers in each.
2. Hold out one part for scoring. Use the other four for training.
3. For the updated model, reserve 15% of those training rows to choose the tree
   count. Stop when AUC has not improved for 100 rounds, up to 2,000 trees.
4. Train again on all four training parts with that tree count. Score the held-out part.
5. Repeat for all five parts and compare the mean AUC with the baseline.

The held-out scoring rows are not used to choose the tree count. Both models use
the same five splits. The random seed is 42.

After choosing the model, train it on all labeled rows. Use the median tree count
from the five runs: 880 in the current run.

This assumes rows are independent. If rows are linked by customer or time, we need
a split that keeps those links out of the validation data. These scores also helped
us choose the model, so they are not a separate final test score.

## Iterations

| Step | Change | Validation AUC | Public LB | Outcome |
| --- | --- | ---: | ---: | --- |
| 1 | Default LightGBM, balanced class weights, includes `id` | 0.940338 on the original 80/20 split | — | Baseline submission file |
| 2 | Remove `id` and class weights; lower learning rate; add early stopping | 0.941317 on the same 80/20 split | — | Check across five folds |
| 3 | Compare both models on five folds, then train the winner on all rows | 0.941683 mean, vs. 0.941075 baseline | **0.94128** | Submitted; private 0.94076, rank 2,734 / 3,575 |
| 4 | Keep only the four strongest features | 0.940676; 0.940770 after tuning | — | Worse on all five folds; rejected |
| 5 | Small LightGBM search with all 13 features | **0.942365** mean | — | Won all five folds; not submitted |

**Baseline.** The original notebook trained 100 trees on the first 80% of rows.
It used balanced class weights and included the row ID as a feature. The first
submission file used that model without training on the remaining rows.

**First changes.** Removing `id` slightly improved AUC. Removing class weights as
well reduced log loss from 0.320640 to 0.229103 on the original split. Average
predicted probability moved from 29.6% to 17.6%, close to the 17.5% observed rate in
that split. Matching the average alone does not prove that all probabilities are
accurate, but the lower log loss supports the change.

Lowering the learning rate to 0.03 and allowing more trees raised AUC to 0.941317.
Early stopping chose 997 trees in that first check. These were early experiments
on one split, so they were followed by the five-fold comparison.

**Submitted model.** It won on AUC in all five folds. Selected tree counts were 962,
887, 638, 880, and 632. The final fit uses their median, 880, and all training rows.
This is a small AUC improvement and uses 8.8 times as many trees as the baseline.
Training and prediction take more work; timing has not been measured separately.

## Kaggle submission

Upload `data/submission.csv` on the competition page. It contains one probability
per test ID, with the columns `id,Will_Buy_EV`. Keep probabilities as numbers between
0 and 1; do not convert them to `Yes`/`No` labels.

Generating the file does not submit it to Kaggle. The only submission scored
**0.94128** public and **0.94076** private.

## Saved files

Running the script writes `data/submission.csv`. It checks the ID order, output
columns, missing values, and probability range. It also saves the fitted model
and checks that loading it back gives the same predictions on a sample.

`artifacts/oof_predictions.csv` stores each model's predictions for rows it did not
train on. `artifacts/validation.json` stores the scores and settings from that run.

The first notebook and submission are kept locally as
`artifacts/notebook_baseline.ipynb` and `data/submission_baseline.csv`.
Later runs replace the current outputs but keep those backups.

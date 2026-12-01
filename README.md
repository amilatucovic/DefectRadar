# DefectRadar

A web application that estimates the defect risk of a software class (software defect prediction). Built as part of the bachelor's thesis **"The Impact of Different Categories of Software Metrics on Defect Prediction Using Machine Learning"** (University "Džemal Bijedić" in Mostar, Faculty of Information Technologies).

The application helps a QA team decide where to put more testing effort. For each class it gives an estimated defect risk, a risk level, a testing recommendation and an explanation of the prediction.

## What the application does

- **Manual input** of the metric values of a single class, for any of the three metric sets (E1, E2, E3).
- **CSV upload**: for every row (class) it returns the estimated risk, risk level, QA recommendation and explanation, with classes sorted by risk. The CSV is processed in memory only and is not stored. A CSV template with the correct column names can be downloaded for each metric set.
- **Prediction explanation (SHAP, TreeExplainer)**: shows which metrics raised or lowered the estimate for a specific class, relative to the model's base value.
- **Results page**: within-project evaluation results for all projects, experiments and algorithms, with charts.
- **Cross-project page**: leave-one-project-out results (training on four projects, testing on the fifth).
- **Input validation**: an unknown or missing metric set, missing columns, empty values, text in numeric fields, `NaN` and infinite values return HTTP 400 with a clear error message.

### Risk levels

| Level | Estimated risk | Recommendation in the app |
| --- | --- | --- |
| Minimal | below 20% | Standard testing is likely sufficient, smoke test, monitor metric changes |
| Low | 20% to 45% | Same as minimal |
| Moderate | 45% to 70% | Extra attention to edge and negative cases, targeted code review, check test coverage |
| High | 70% and above | Test first with high-priority manual and automated tests, code review, full regression on changes, consider refactoring |


## Routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Home page (manual input and CSV upload) |
| POST | `/predict` | Prediction and explanation for one class (JSON) |
| POST | `/predict_csv` | Predictions for all classes in an uploaded CSV |
| GET | `/csv_template/<exp_key>` | CSV template for E1, E2 or E3 |
| GET | `/results` | Within-project evaluation results |
| GET | `/cross_project` | Leave-one-project-out results |
| GET | `/static/results_output/<file>` | Serves the result charts |

## Data

The public **AEEEM** benchmark is used (D'Ambros, Lanza, Robbes, 2012): five open-source Java projects in ARFF format, 61 metrics per class.

| Project | Code | Classes | Buggy share |
| --- | --- | --- | --- |
| Equinox | EQ | 324 | 39.8% |
| Eclipse JDT Core | JDT | 997 | 20.7% |
| Apache Lucene | LC | 691 | 9.3% |
| Mylyn | ML | 1,862 | 13.2% |
| Eclipse PDE UI | PDE | 1,497 | 14.0% |

In total 5,371 classes (about 16% buggy). After removing 139 exact duplicates, 5,232 classes remain. Conflicting duplicates (same metrics, different label, 20 rows in ML) are kept.

## Experiments

The three experiments differ only in the set of metrics the model is allowed to see:

| Experiment | Metrics | Count |
| --- | --- | --- |
| E1 | Source code metrics (CK and OO) | 17 |
| E2 | E1 plus code evolution metrics (WCHU, LDHH, CVS entropy) | 56 |
| E3 | E2 plus previous-defect metrics | 61 |

In LC the three previous-defect columns are always 0, so E3 there effectively uses 58 informative metrics.

## Methodology

- **Data audit and preparation** (`data_audit.py`, `preprocessing.py`): check for missing values, zero-variance columns and duplicates. Zero-variance columns are dropped per project and exact duplicates are removed before splitting into folds.
- **Exploratory analysis** (`eda.py`): class distribution, metric distributions, correlations, buggy vs clean comparison. Charts in `eda_output/`.
- **Within-project evaluation** (`experiments.py`): stratified 10-fold cross-validation (`random_state=42`), run separately for each of the five projects. Models: logistic regression (with standardization), Random Forest, Gaussian Naive Bayes. Metrics: precision, recall, F1, ROC-AUC, PR-AUC and accuracy (mean and standard deviation across folds).
- **Cross-project evaluation** (`cross_project.py`): leave-one-project-out, training on four projects and testing on the fifth.
- **Metric category importance** (`category_importance.py`): impurity importance summed by category, and permutation importance (drop in ROC-AUC when a whole category or metric group is shuffled).
- **Model in the application** (`train_model.py`): Random Forest (200 trees, `max_depth=10`, `min_samples_leaf=5`, `max_features='sqrt'`, `class_weight='balanced'`, `random_state=42`) trained on all five projects combined, one model each for E1, E2 and E3. The same configuration is used in the evaluation. Hyperparameters were not tuned.

## Main results

Average across the five projects, within-project 10-fold cross-validation:

| Experiment | Algorithm | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- |
| E1 | Logistic regression | 0.455 | 0.751 | 0.501 |
| E1 | Naive Bayes | 0.361 | 0.709 | 0.433 |
| E1 | Random Forest | 0.455 | 0.772 | 0.515 |
| E2 | Logistic regression | 0.475 | 0.752 | 0.531 |
| E2 | Naive Bayes | 0.439 | 0.763 | 0.470 |
| E2 | Random Forest | 0.533 | 0.817 | 0.584 |
| E3 | Logistic regression | 0.478 | 0.752 | 0.534 |
| E3 | Naive Bayes | 0.442 | 0.762 | 0.472 |
| E3 | Random Forest | **0.541** | **0.820** | **0.587** |

Leave-one-project-out (Random Forest): F1 0.416 / 0.433 / 0.435 and ROC-AUC 0.697 / 0.741 / 0.743 for E1 / E2 / E3.

- Code evolution metrics (E1 to E2) clearly improve prediction for all three algorithms on average.
- Previous-defect metrics (E2 to E3) add only a small improvement (about 0.008 F1), well within the variation between folds (standard deviation of F1 about 0.08).
- Code evolution metrics account for about 64% of the impurity importance and cause the largest ROC-AUC drop when permuted (about 0.19).
- Random Forest is the best algorithm in E2 and E3.
- Results on a project not seen during training are weaker, which shows limited transferability between projects.

Results were produced with scikit-learn 1.9.0. Older versions (e.g. 1.3) give slightly different values (differences of about 0.01).

## Project structure

```
DefectRadar/
├── app.py                      # Flask application
├── templates/                  # index.html, results_page.html, cross_project_page.html
├── preprocessing.py            # ARFF loading, zero-variance and duplicate removal
├── data_audit.py               # data quality checks
├── eda.py                      # exploratory analysis -> eda_output/
├── experiments.py              # within-project evaluation -> results.csv
├── cross_project.py            # leave-one-project-out -> cross_project_results.csv
├── results_analysis.py         # charts and summary -> results_output/
├── category_importance.py      # category importance -> results_output/
├── train_model.py              # final models -> models/
├── test_defectradar.py         # automated tests -> qa_results.json
├── models/                     # rf_e1/e2/e3.pkl, feature names and importances
├── results_output/             # result charts and CSV summaries
├── eda_output/                 # EDA charts
├── EQ.arff, JDT.arff, LC.arff, ML.arff, PDE.arff
└── requirements.txt
```

## Getting started

Developed and tested with Python 3.12.

```bash
pip install -r requirements.txt
```

1. **Train the models** (creates the `models/` folder):

   ```bash
   python train_model.py
   ```

2. **Run the application**:

   ```bash
   python app.py
   ```

   The app is available at http://127.0.0.1:5000.

3. **Optional: reproduce the analysis and evaluation**:

   ```bash
   python data_audit.py
   python eda.py
   python experiments.py
   python cross_project.py
   python results_analysis.py
   python category_importance.py
   ```

The ARFF files must be in the project root. All scripts use a fixed `random_state=42`, so re-running them gives the same results.

## Testing

```bash
python test_defectradar.py
```

33 automated black-box test cases (T01 to T33) cover page loading, predictions for E1, E2 and E3, determinism, input validation (missing and invalid values, unknown metric set, non-JSON requests), CSV upload and templates, and metamorphic checks (column order in a CSV does not change the result; the same class entered manually and via CSV gives the same estimate). All 33 tests pass. Results are saved to `qa_results.json`.

## Limitations

- Moderate performance (F1 around 0.5): the tool supports test prioritization and does not replace testing.
- One benchmark with five Java projects, so results may not transfer to other projects or languages.
- The output is a relative risk score, not a calibrated probability.
- Random Forest does not extrapolate: for metric values outside the training range the estimate is unreliable.
- SHAP explanations describe what the model relies on, not the cause of defects.
- Metrics are entered manually or via CSV. The application does not analyze source code itself.

## Author

Amila Tucović, Faculty of Information Technologies, University "Džemal Bijedić" in Mostar.
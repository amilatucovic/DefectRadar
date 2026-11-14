# DefectRadar

A web application that estimates the probability that a software class contains a defect (software defect prediction). Built as part of the bachelor's thesis **"The Impact of Different Categories of Software Metrics on Defect Prediction Using Machine Learning"** (University "Džemal Bijedić" in Mostar, Faculty of Information Technologies).

The application helps a QA team decide where to put more testing effort: for each class it gives a defect probability, a risk level, a testing recommendation and an explanation of the prediction.

## What the application does

- **Manual input** of the metric values of a single class, with a defect probability estimate.
- **CSV upload**: for every row (class) it returns the probability, risk level, QA recommendation and explanation. The CSV is not stored, it is processed in memory only. A template with the column names is available in the app.
- **Prediction explanation (SHAP)**: shows which metrics raised or lowered the estimate for a specific example.
- **Experiment results page**: tables and charts from the model evaluation.
- Input validation: an unknown experiment, missing values, `NaN` and infinite values return a clear error message.

Risk levels: minimal (below 20%), low (20 to 45%), moderate (45 to 70%), high (70% and above).

## Data

The public **AEEEM** benchmark is used (D'Ambros, Lanza, Robbes, 2012): five open-source Java projects, in ARFF format.

| Project | Code | Classes | Buggy share |
| --- | --- | --- | --- |
| Equinox | EQ | 324 | 39.8% |
| Eclipse JDT Core | JDT | 997 | 20.7% |
| Apache Lucene | LC | 691 | 9.3% |
| Mylyn | ML | 1,862 | 13.2% |
| Eclipse PDE UI | PDE | 1,497 | 14.0% |

In total 5,371 classes (about 16% buggy). After removing 139 exact duplicates, 5,232 classes remain.

## Experiments

The three experiments differ only in the set of metrics the model is allowed to see:

| Experiment | Metrics | Count |
| --- | --- | --- |
| E1 | Source code metrics | 17 |
| E2 | E1 plus code evolution metrics | 56 |
| E3 | E2 plus previous-defect metrics | 61 |

## Methodology

- **Evaluation** (`experiments.py`): within-project stratified 10-fold cross-validation, run separately for each project. Models: logistic regression, Random Forest, Naive Bayes. Metrics: precision, recall, F1, ROC-AUC, PR-AUC (mean and standard deviation across folds).
- **Data preparation** (`preprocessing.py`): removal of zero-variance columns and exact duplicates. Conflicting duplicates (same metrics, different label) are kept.
- **Model in the application** (`train_model.py`): Random Forest (200 trees, `max_depth=10`, `min_samples_leaf=5`, `max_features='sqrt'`, `class_weight='balanced'`), trained on all five projects combined, one model each for E1, E2 and E3.

## Main results

Average F1 across the five projects (10-fold, within-project):

| Experiment | Logistic regression | Naive Bayes | Random Forest |
| --- | --- | --- | --- |
| E1 | 0.455 | 0.361 | 0.456 |
| E2 | 0.475 | 0.439 | 0.519 |
| E3 | 0.478 | 0.442 | 0.530 |

- Code evolution metrics (E1 to E2) clearly improve prediction.
- Previous-defect metrics (E2 to E3) add only a small improvement, within the noise between folds.
- Random Forest is the best model in E2 and E3.

Note: these results come from the per-project evaluation. The combined model used in the application has no separate evaluation.

## Getting started

Python 3.10 or newer is required.

```bash
pip install -r requirements.txt
```

1. **Train the models** (once, creates the `models/` folder):

   ```bash
   python train_model.py
   ```

2. **Run the application**:

   ```bash
   python app.py
   ```

   The app is available at http://127.0.0.1:5000.

3. **Optional: re-run the evaluation** (creates `results.csv`, then charts in `results_output/`):

   ```bash
   python experiments.py
   python results_analysis.py
   ```

The ARFF files (`EQ.arff`, `JDT.arff`, `LC.arff`, `ML.arff`, `PDE.arff`) must be in the project root.


## Limitations

- Moderate accuracy (F1 around 0.5): the tool supports test prioritization and does not replace testing.
- One benchmark and five Java projects, so results may not transfer to other projects.
- Cross-project evaluation (training on some projects, testing on another) has not been carried out.
- Random Forest does not extrapolate: for metric values outside the training range the estimate is unreliable.
- Metrics are entered manually or via CSV, the application does not analyze source code itself.

## Author

Amila Tucović, Faculty of Information Technologies, University "Džemal Bijedić" in Mostar.
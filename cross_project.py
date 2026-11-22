"""
cross_project.py - Leave-One-Project-Out (LOPO) evaluacija

Za svaki od pet projekata: model se trenira na ostala cetiri projekta spojena
zajedno, a testira na izostavljenom projektu, koji model nikad nije vidio.
Radi se za sva tri eksperimenta (E1, E2, E3) i tri modela (LR, RF, NB).

Za razliku od experiments.py (within-project 10-fold), ova evaluacija mjeri
moze li model naucen na drugim projektima raditi na potpuno novom projektu.
To je i najblize situaciji u kojoj bi firma koristila model koji nije treniran
na njenim podacima.

Rezultati se spremaju u cross_project_results.csv.

NAPOMENA: za razliku od 10-fold, ovdje je za svaki projekat samo jedno
mjerenje (jedan test), pa nema standardne devijacije po foldovima.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             accuracy_score)
from preprocessing import (load_arff_manual, remove_zero_variance,
                           handle_duplicates, PROJECTS, EXPERIMENT_FEATURES)

# Isti RF parametri kao u experiments.py, train_model.py i aplikaciji
RF_PARAMS = dict(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',
    max_depth=10,
    min_samples_leaf=5,
    max_features='sqrt',
)

CLASSIFIERS = {
    'LR': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'RF': RandomForestClassifier(**RF_PARAMS),
    'NB': GaussianNB(),
}


def load_project(project):
    """Ucitava i cisti jedan projekat (isti koraci kao u experiments.py)."""
    df = load_arff_manual(f"{project}.arff")
    df, _ = remove_zero_variance(df, project)
    df = handle_duplicates(df, project)
    df['label'] = (df['class'] == 'buggy').astype(int)
    return df


def get_xy(df, feature_cols):
    """Kolone koje nedostaju (zero-variance u tom projektu) postavlja na 0."""
    df = df.copy()
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    return df[feature_cols].values, df['label'].values


def main():
    print("Ucitavam i cistim projekte ...")
    data = {p: load_project(p) for p in PROJECTS}
    results = []

    for exp_name, feature_cols in EXPERIMENT_FEATURES.items():
        print(f"\n{'=' * 60}\n  Eksperiment {exp_name} ({len(feature_cols)} feature-a)\n{'=' * 60}")

        for test_project in PROJECTS:
            train_projects = [p for p in PROJECTS if p != test_project]

            xy_train = [get_xy(data[p], feature_cols) for p in train_projects]
            X_train = np.vstack([x for x, _ in xy_train])
            y_train = np.concatenate([y for _, y in xy_train])
            X_test, y_test = get_xy(data[test_project], feature_cols)

            for clf_name, clf_template in CLASSIFIERS.items():
                Xtr, Xte = X_train, X_test
                if clf_name == 'LR':
                    scaler = StandardScaler()
                    Xtr = scaler.fit_transform(Xtr)
                    Xte = scaler.transform(Xte)

                clf = clone(clf_template)
                clf.fit(Xtr, y_train)
                y_pred = clf.predict(Xte)
                y_proba = clf.predict_proba(Xte)[:, 1]

                row = {
                    'test_project': test_project,
                    'experiment': exp_name,
                    'classifier': clf_name,
                    'n_train': len(y_train),
                    'n_test': len(y_test),
                    'buggy_test_pct': round(float(y_test.mean()) * 100, 1),
                    'precision': round(precision_score(y_test, y_pred, zero_division=0), 3),
                    'recall': round(recall_score(y_test, y_pred, zero_division=0), 3),
                    'f1': round(f1_score(y_test, y_pred, zero_division=0), 3),
                    'roc_auc': round(roc_auc_score(y_test, y_proba), 3),
                    'pr_auc': round(average_precision_score(y_test, y_proba), 3),
                    'accuracy': round(accuracy_score(y_test, y_pred), 3),
                }
                results.append(row)
                print(f"  test={test_project:<3} | {exp_name} | {clf_name} -> "
                      f"F1={row['f1']:.3f}  ROC-AUC={row['roc_auc']:.3f}  "
                      f"PR-AUC={row['pr_auc']:.3f}  Acc={row['accuracy']:.3f}")

    df_res = pd.DataFrame(results)
    df_res.to_csv('cross_project_results.csv', index=False)
    print(f"\nRezultati sacuvani u cross_project_results.csv ({len(df_res)} redova)")
    print("\nProsjek preko 5 projekata (LOPO):")
    summary = (df_res.groupby(['experiment', 'classifier'])[['f1', 'roc_auc', 'pr_auc', 'accuracy']]
               .mean().round(3))
    print(summary.to_string())


if __name__ == '__main__':
    main()
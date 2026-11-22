"""
experiments.py — within-project stratificirana 10-fold cross-validacija

Evaluira tri eksperimenta (E1, E2, E3) s tri modela (LR, RF, NB).
RF koristi iste parametre kao model u aplikaciji (train_model.py).
Rezultati se spremaju u results.csv s prosjekom i standardnom devijacijom
svakog metrika po foldovima (npr. f1_mean, f1_std).

NAPOMENA O METODOLOGIJI:
  Ova evaluacija mjeri within-project generalizaciju — model se trenira i
  testira unutar istog projekta kroz 10 foldova. Ovo je RAZLIČITO od
  train_model.py koji spaja svih 5 projekata i trenira kombinovani model
  za aplikaciju. Rezultati u results.csv odgovaraju within-project
  evaluaciji, ne direktnoj evaluaciji kombinovanog modela.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             accuracy_score)
from preprocessing import (load_arff_manual, remove_zero_variance,
                           handle_duplicates, PROJECTS,
                           SC_COLS, EVOLUTION_COLS, PREV_DEFECT_COLS,
                           EXPERIMENT_FEATURES)

# ── RF parametri — identični kao u train_model.py i aplikaciji ──────────
# StandardScaler se ne koristi jer RF (stabla odlučivanja) ne treba
# standardizaciju feature-a.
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

METRIC_KEYS = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'accuracy']
N_SPLITS = 10
results = []


def evaluate_project(project, exp_name, feature_cols):
    """Stratificirana 10-fold CV za jedan projekat i jedan eksperiment.

    Za svaki classifier sprema prosjek i uzoračku standardnu devijaciju (ddof=1)
    svakog metrika po foldovima, npr.: f1, f1_std, roc_auc, roc_auc_std, ...

    NAPOMENA (deduplikacija prije podjele na foldove):
      remove_zero_variance() i handle_duplicates() pozivaju se na cijelom skupu
      prije CV podjele, i to je namjerno. Identični redovi s istom oznakom svode
      se na jedan primjerak, pa isti primjer ne može završiti i u train i u test
      foldu (to bi napuhalo rezultate). Da se deduplikacija radi tek unutar
      foldova, duplikati bi već bili raspoređeni po različitim foldovima i taj
      efekt bi ostao.
      Konfliktni duplikati (iste metrike, različita oznaka) zadržavaju se svi jer
      nose stvarnu neodređenost u podacima; oni ograničavaju tačnost koju bilo koji
      model može postići. remove_zero_variance() ne koristi oznake klase, pa ne
      uvodi curenje podataka.
      Ograničenja: uklanjaju se samo tačni duplikati (ne i gotovo identični redovi),
      a metrike se računaju na deduplikovanom skupu, što treba navesti kad se
      rezultati porede s radovima koji koriste sirove podatke.
    """
    df = load_arff_manual(f"{project}.arff")
    df, _ = remove_zero_variance(df, project)
    df = handle_duplicates(df, project)
    df['label'] = (df['class'] == 'buggy').astype(int)

    # Zero-variance kolone koje nedostaju u ovom projektu → postaviti na 0.
    # Napomena: ovo je namjerno samo za kolone koje su konstantno nula u
    # izvornom projektu (npr. historijske metrike defekata za LC projekt).
    missing = [c for c in feature_cols if c not in df.columns]
    for col in missing:
        df[col] = 0.0

    X = df[feature_cols].values
    y = df['label'].values

    # C. Provjera obje klase — stratifikacija zahtijeva min. N_SPLITS instanci svake
    class_counts = np.bincount(y)
    if len(class_counts) < 2 or int(class_counts.min()) < N_SPLITS:
        print(f"  [{project}/{exp_name}] Premalo instanci jedne klase za "
              f"{N_SPLITS}-fold CV (distribucija: {class_counts}), preskačem.")
        return

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    for clf_name, clf_template in CLASSIFIERS.items():
        fold_metrics = []  # lista dicts, jedna po foldu

        for train_idx, test_idx in skf.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # LR treba skaliranje, RF i NB ne trebaju
            if clf_name == 'LR':
                from sklearn.preprocessing import StandardScaler
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test  = scaler.transform(X_test)

            from sklearn.base import clone
            clf = clone(clf_template)
            clf.fit(X_train, y_train)

            y_pred  = clf.predict(X_test)
            y_proba = clf.predict_proba(X_test)[:, 1]

            # B. Robusna provjera — roc_auc i pr_auc zahtijevaju obje klase u testu
            both_classes = len(np.unique(y_test)) == 2
            fold_metrics.append({
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall':    recall_score(y_test, y_pred, zero_division=0),
                'f1':        f1_score(y_test, y_pred, zero_division=0),
                'roc_auc':   roc_auc_score(y_test, y_proba) if both_classes else np.nan,
                'pr_auc':    average_precision_score(y_test, y_proba) if both_classes else np.nan,
                'accuracy':  accuracy_score(y_test, y_pred),
            })

        # Prosjek i standardna devijacija po svim foldovima
        row = {
            'project':    project,
            'experiment': exp_name,
            'classifier': clf_name,
        }
        # A. Uzoračka std (ddof=1) — mjeri raspršenost 10 foldova kao uzorak
        # np.nanmean/nanstd zanemaruju nan koji može nastati ako fold nema obje klase
        for k in METRIC_KEYS:
            vals = np.array([m[k] for m in fold_metrics], dtype=float)
            row[k]          = round(float(np.nanmean(vals)), 3)
            row[f'{k}_std'] = round(float(np.nanstd(vals, ddof=1)), 3)

        results.append(row)
        print(f"  {project} | {exp_name} | {clf_name} → "
              f"F1={row['f1']:.3f} ± {row['f1_std']:.3f}  "
              f"ROC-AUC={row['roc_auc']:.3f} ± {row['roc_auc_std']:.3f}")


if __name__ == '__main__':
    print("Pokretanje evaluacije ...\n")
    for exp_name, feature_cols in EXPERIMENT_FEATURES.items():
        print(f"\n{'='*60}")
        print(f"  Eksperiment {exp_name} ({len(feature_cols)} feature-a)")
        print(f"{'='*60}")
        for project in PROJECTS:
            evaluate_project(project, exp_name, feature_cols)

    df_results = pd.DataFrame(results)

    # Poredak kolona: identifikatori, pa metrike u paru mean/std
    id_cols     = ['project', 'experiment', 'classifier']
    metric_cols = []
    for k in METRIC_KEYS:
        metric_cols += [k, f'{k}_std']
    df_results = df_results[id_cols + metric_cols]

    df_results.to_csv('results.csv', index=False)
    print(f"\n✓ Rezultati sačuvani u results.csv ({len(df_results)} redova)")
    print("\nProsjek F1 ± std po eksperimentu i modelu:")
    summary = df_results.groupby(['experiment', 'classifier'])[['f1', 'f1_std']].mean().round(3)
    print(summary.to_string())
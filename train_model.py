import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from preprocessing import (load_arff_manual, remove_zero_variance,
                           handle_duplicates, PROJECTS,
                           SC_COLS, EVOLUTION_COLS, PREV_DEFECT_COLS)

os.makedirs("models", exist_ok=True)

# Definicija feature skupa za svaki eksperiment
EXPERIMENT_FEATURES = {
    'E1': SC_COLS,
    'E2': SC_COLS + EVOLUTION_COLS,
    'E3': SC_COLS + EVOLUTION_COLS + PREV_DEFECT_COLS,
}

# RF konfiguracija — ista za sve modele
RF_PARAMS = dict(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',
    max_depth=10,
    min_samples_leaf=5,
    max_features='sqrt',
)


def build_dataset(feature_cols):
    """Učitava i spaja podatke svih projekata za dati skup feature-a.

    Kolone koje nedostaju u projektu (npr. LC nema 3 historijske kolone jer su
    zero-variance pa ih remove_zero_variance izbaci) postavljaju se na 0.
    To je ispravno: te kolone su bile konstantno 0 u tom projektu ionako.
    """
    all_X, all_y = [], []

    for project in PROJECTS:
        df = load_arff_manual(f"{project}.arff")
        df, removed = remove_zero_variance(df, project)
        df = handle_duplicates(df, project)
        df['label'] = (df['class'] == 'buggy').astype(int)

        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            print(f"    [{project}] Kolone bile zero-variance, postavljam na 0: {missing}")
            for col in missing:
                df[col] = 0.0  # konstantno 0 u ovom projektu

        X = df[feature_cols].values  # uvijek pun broj kolona, po istom redoslijedu
        y = df['label'].values
        all_X.append(X)
        all_y.append(y)
        print(f"  {project}: {len(y)} instanci, {X.shape[1]} feature-a")

    return np.vstack(all_X), np.concatenate(all_y), list(feature_cols)


def train_and_save():
    for exp_name, feature_cols in EXPERIMENT_FEATURES.items():
        print(f"\n{'='*55}")
        print(f"  Treniram model za eksperiment {exp_name} ({len(feature_cols)} feature-a)")
        print(f"{'='*55}")

        X_all, y_all, used_cols = build_dataset(feature_cols)
        print(f"\nUkupno: {len(y_all)} instanci, "
              f"buggy={y_all.sum()} ({y_all.mean()*100:.1f}%)")

        # RF ne treba StandardScaler — stabla odlučivanja rade na osnovu
        # redosljeda vrijednosti, ne njihove skale. Model se trenira direktno.
        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(X_all, y_all)

        importances     = model.feature_importances_
        importance_dict = dict(zip(used_cols, importances))

        # Spremi model, listu feature-a i važnosti
        exp_lower = exp_name.lower()  # e1, e2, e3
        joblib.dump(model,           f"models/rf_{exp_lower}.pkl")
        joblib.dump(used_cols,       f"models/feature_names_{exp_lower}.pkl")
        joblib.dump(importance_dict, f"models/feature_importance_{exp_lower}.pkl")

        print(f"\nTop 10 feature-a za {exp_name}:")
        sorted_imp = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        for name, imp in sorted_imp[:10]:
            print(f"  {name}: {imp:.4f}")

    print("\n✓ Sva tri modela sačuvana u models/")
    print("  models/rf_e1.pkl  |  feature_names_e1.pkl  |  feature_importance_e1.pkl")
    print("  models/rf_e2.pkl  |  feature_names_e2.pkl  |  feature_importance_e2.pkl")
    print("  models/rf_e3.pkl  |  feature_names_e3.pkl  |  feature_importance_e3.pkl")


if __name__ == "__main__":
    train_and_save()
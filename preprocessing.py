import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_DIR = "."
PROJECTS = ["EQ", "JDT", "LC", "ML", "PDE"]

PREV_DEFECT_COLS = [
    'numberOfBugsFoundUntil:',
    'numberOfNonTrivialBugsFoundUntil:',
    'numberOfCriticalBugsFoundUntil:',
    'numberOfMajorBugsFoundUntil:',
    'numberOfHighPriorityBugsFoundUntil:'
]

SC_COLS = [
    'ck_oo_wmc', 'ck_oo_dit', 'ck_oo_noc', 'ck_oo_cbo', 'ck_oo_rfc',
    'ck_oo_lcom', 'ck_oo_fanIn', 'ck_oo_fanOut',
    'ck_oo_numberOfLinesOfCode', 'ck_oo_numberOfMethods',
    'ck_oo_numberOfPublicMethods', 'ck_oo_numberOfPrivateMethods',
    'ck_oo_numberOfAttributes', 'ck_oo_numberOfPublicAttributes',
    'ck_oo_numberOfPrivateAttributes', 'ck_oo_numberOfAttributesInherited',
    'ck_oo_numberOfMethodsInherited'
]

EVOLUTION_COLS = [
    'LDHH_wmc', 'LDHH_dit', 'LDHH_noc', 'LDHH_cbo', 'LDHH_rfc',
    'LDHH_lcom', 'LDHH_fanIn', 'LDHH_fanOut',
    'LDHH_numberOfLinesOfCode', 'LDHH_numberOfMethods',
    'LDHH_numberOfPublicMethods', 'LDHH_numberOfPrivateMethods',
    'LDHH_numberOfAttributes', 'LDHH_numberOfPublicAttributes',
    'LDHH_numberOfPrivateAttributes', 'LDHH_numberOfAttributesInherited',
    'LDHH_numberOfMethodsInherited',
    'WCHU_wmc', 'WCHU_dit', 'WCHU_noc', 'WCHU_cbo', 'WCHU_rfc',
    'WCHU_lcom', 'WCHU_fanIn', 'WCHU_fanOut',
    'WCHU_numberOfLinesOfCode', 'WCHU_numberOfMethods',
    'WCHU_numberOfPublicMethods', 'WCHU_numberOfPrivateMethods',
    'WCHU_numberOfAttributes', 'WCHU_numberOfPublicAttributes',
    'WCHU_numberOfPrivateAttributes', 'WCHU_numberOfAttributesInherited',
    'WCHU_numberOfMethodsInherited',
    'CvsEntropy', 'CvsWEntropy', 'CvsLinEntropy',
    'CvsLogEntropy', 'CvsExpEntropy'
]

# E1 = samo source-code metrike (17)
# E2 = source-code + evolution (17 + 39 = 56)
# E3 = sve metrike (56 + 5 = 61)
EXPERIMENT_FEATURES = {
    'E1': SC_COLS,
    'E2': SC_COLS + EVOLUTION_COLS,
    'E3': SC_COLS + EVOLUTION_COLS + PREV_DEFECT_COLS
}


def load_arff_manual(path):
    attributes = []
    data_rows = []
    in_data = False
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%') or line.startswith('#'):
                continue
            if line.upper().startswith('@ATTRIBUTE'):
                parts = line.split()
                attributes.append(parts[1])
            elif line.upper().startswith('@DATA'):
                in_data = True
            elif in_data:
                values = [v.strip() for v in line.split(',')]
                if len(values) == len(attributes):
                    data_rows.append(values)
    df = pd.DataFrame(data_rows, columns=attributes)
    df['class'] = df['class'].astype(str).str.strip("'\"")
    feature_cols = [c for c in df.columns if c != 'class']
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    return df


def remove_zero_variance(df, project_name):
    """Uklanja feature-e koji imaju istu vrijednost u svim instancama."""
    feature_cols = [c for c in df.columns if c != 'class']
    zero_var = [c for c in feature_cols if df[c].nunique() <= 1]
    if zero_var:
        print(f"  [{project_name}] Uklonjeni zero-variance feature-i: {zero_var}")
        df = df.drop(columns=zero_var)
    else:
        print(f"  [{project_name}] Nema zero-variance feature-a.")
    return df, zero_var


def handle_duplicates(df, project_name):
    """
    Duplicate instance s ISTIM labelama → zadržavamo jednu kopiju.
    Konfliktne duplikate (isti feature-i, različite labele) → zadržavamo obje
    jer nose stvarnu informaciju o neodređenosti.
    """
    feature_cols = [c for c in df.columns if c != 'class']
    
    total_before = len(df)
    
    # Pronađi grupe duplikata
    duplicated_mask = df.duplicated(subset=feature_cols, keep=False)
    dup_groups = df[duplicated_mask].groupby(feature_cols, dropna=False)
    
    konfliktni = 0
    obicni_dup = 0
    
    rows_to_keep = []
    processed_indices = set()
    
    for _, group in dup_groups:
        unique_labels = group['class'].unique()
        if len(unique_labels) > 1:
            # Konfliktni duplikat — zadržavamo sve
            konfliktni += len(group)
            rows_to_keep.extend(group.index.tolist())
        else:
            # Obični duplikat — zadržavamo samo prvu
            obicni_dup += len(group) - 1
            rows_to_keep.append(group.index[0])
        processed_indices.update(group.index.tolist())
    
    # Dodaj instance koje nisu duplikati
    non_dup_indices = [i for i in df.index if i not in processed_indices]
    rows_to_keep.extend(non_dup_indices)
    
    df_clean = df.loc[sorted(set(rows_to_keep))].reset_index(drop=True)
    
    print(f"  [{project_name}] Instanci prije: {total_before}, "
          f"uklonjeno duplikata: {obicni_dup}, "
          f"konfliktnih (zadržano): {konfliktni}, "
          f"instanci nakon: {len(df_clean)}")
    
    return df_clean


def preprocess_project(project_name):
    path = os.path.join(DATA_DIR, f"{project_name}.arff")
    df = load_arff_manual(path)
    
    print(f"\n{'='*50}")
    print(f"  Projekt: {project_name}  ({len(df)} instanci)")
    print(f"{'='*50}")
    
    # Korak 1: Zero-variance
    df, removed_features = remove_zero_variance(df, project_name)
    
    # Korak 2: Duplikati
    df = handle_duplicates(df, project_name)
    
    # Korak 3: Labele u brojeve (buggy=1, clean=0)
    df['label'] = (df['class'] == 'buggy').astype(int)
    
    print(f"  Distribucija klasa: "
          f"buggy={df['label'].sum()} ({df['label'].mean()*100:.1f}%), "
          f"clean={len(df)-df['label'].sum()}")
    
    return df, removed_features


def prepare_experiment(df, experiment_name, removed_features):
    """Vraća X i y za dati eksperiment, preskačući uklonjene feature-e."""
    wanted_cols = EXPERIMENT_FEATURES[experiment_name]
    # Koristi samo feature-e koji postoje u df (nisu uklonjeni)
    available_cols = [c for c in wanted_cols if c in df.columns]
    missing = [c for c in wanted_cols if c not in df.columns]
    if missing:
        print(f"    Preskočeni (uklonjeni u preprocessing): {missing}")
    
    X = df[available_cols].values
    y = df['label'].values
    return X, y, available_cols


def main():
    all_data = {}
    
    for project in PROJECTS:
        df, removed = preprocess_project(project)
        all_data[project] = {
            'df': df,
            'removed_features': removed
        }
    
    print("\n\n" + "="*50)
    print("  Provjera feature-a po eksperimentu")
    print("="*50)
    
    # Provjeri za svaki projekt i eksperiment koliko feature-a je dostupno
    for project in PROJECTS:
        df = all_data[project]['df']
        removed = all_data[project]['removed_features']
        print(f"\n  {project}:")
        for exp in ['E1', 'E2', 'E3']:
            X, y, cols = prepare_experiment(df, exp, removed)
            print(f"    {exp}: {X.shape[1]} feature-a, {len(y)} instanci")
    
    print("\n✓ Preprocessing završen.")
    return all_data


if __name__ == "__main__":
    main()
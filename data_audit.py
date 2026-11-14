import os
import re
import numpy as np
import pandas as pd

DATA_DIR = "."
PROJECTS = ["EQ", "JDT", "LC", "ML", "PDE"]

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
                attr_name = parts[1]
                attributes.append(attr_name)
            elif line.upper().startswith('@DATA'):
                in_data = True
            elif in_data:
                if not line or line.startswith('%') or line.startswith('#'):
                    continue
                values = [v.strip() for v in line.split(',')]
                if len(values) == len(attributes):
                    data_rows.append(values)

    df = pd.DataFrame(data_rows, columns=attributes)
    df['class'] = df['class'].astype(str).str.strip("'\"")
    feature_cols = [c for c in df.columns if c != 'class']
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce')
    return df

print("AEEEM DATA AUDIT")

all_results = []

for project in PROJECTS:
    path = os.path.join(DATA_DIR, f"{project}.arff")
    df = load_arff_manual(path)

    total = len(df)
    buggy = (df['class'] == 'buggy').sum()
    clean = (df['class'] == 'clean').sum()
    buggy_pct = buggy / total * 100

    missing = df.drop(columns=['class']).isnull().sum().sum()

    feature_cols = [c for c in df.columns if c != 'class']
    dup_mask = df.duplicated(subset=feature_cols, keep=False)
    dup_groups = df[dup_mask].groupby(feature_cols, sort=False)

    extra_dups = dup_mask.sum() - dup_groups.ngroups if dup_mask.sum() > 0 else 0

    conflicting = 0
    for _, group in dup_groups:
        if group['class'].nunique() > 1:
            conflicting += len(group)

    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns
    zero_var = (df[numeric_cols].std() == 0).sum()

    print(f"\n{'─'*40}")
    print(f"  {project}")
    print(f"{'─'*40}")
    print(f"  Instance:            {total}")
    print(f"  Features:            {len(feature_cols)}")
    print(f"  Buggy:               {buggy} ({buggy_pct:.2f}%)")
    print(f"  Clean:               {clean} ({100-buggy_pct:.2f}%)")
    print(f"  Missing vrijednosti: {missing}")
    print(f"  Duplikatne instance: {extra_dups} extra")
    print(f"  Conflicting dup.:    {conflicting} instanci")
    print(f"  Zero-variance feat.: {zero_var}")

    all_results.append({
        'Project': project,
        'Total': total,
        'Buggy': buggy,
        'Buggy%': round(buggy_pct, 2),
        'Missing': missing,
        'Extra_dups': int(extra_dups),
        'Conflicting': conflicting,
        'Zero_var': int(zero_var)
    })

print("UKUPNO: ")
summary = pd.DataFrame(all_results)
total_inst = summary['Total'].sum()
total_buggy = summary['Buggy'].sum()
print(f"  Instance ukupno: {total_inst}")
print(f"  Buggy ukupno:    {total_buggy} ({total_buggy/total_inst*100:.2f}%)")
print(f"  Clean ukupno:    {total_inst - total_buggy}")
print(f"\n{summary.to_string(index=False)}")
print("Audit završen.")
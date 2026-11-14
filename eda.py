import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "."
PROJECTS = ["EQ", "JDT", "LC", "ML", "PDE"]
OUTPUT_DIR = "eda_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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

dfs = {}
for p in PROJECTS:
    dfs[p] = load_arff_manual(os.path.join(DATA_DIR, f"{p}.arff"))

all_df = pd.concat(dfs.values(), ignore_index=True)
print("Svi fajlovi učitani.")

FEATURE_GROUPS = {
    'Source-code': [c for c in all_df.columns if c.startswith('ck_oo_')],
    'LDHH': [c for c in all_df.columns if c.startswith('LDHH_')],
    'WCHU': [c for c in all_df.columns if c.startswith('WCHU_')],
    'Cvs': [c for c in all_df.columns if c.startswith('Cvs')],
    'PrevDefects': [c for c in all_df.columns if 'BugsFoundUntil' in c]
}
print({k: len(v) for k, v in FEATURE_GROUPS.items()})

fig, axes = plt.subplots(1, 5, figsize=(16, 5))
fig.suptitle('Class distribucija po projektu', fontsize=14, fontweight='bold')

for i, (proj, df) in enumerate(dfs.items()):
    counts = df['class'].value_counts()
    buggy_pct = counts.get('buggy', 0) / len(df) * 100
    bars = axes[i].bar(['clean', 'buggy'],
                       [counts.get('clean', 0), counts.get('buggy', 0)],
                       color=['#4CAF50', '#F44336'])
    axes[i].set_title(f'{proj}\n({buggy_pct:.1f}% buggy)')
    axes[i].set_ylabel('Broj instanci' if i == 0 else '')
    for bar in bars:
        axes[i].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 5,
                     str(int(bar.get_height())), ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_class_distribucija.png", dpi=150)
plt.close()
print("Grafikon 1")

counts_all = all_df['class'].value_counts()
fig, ax = plt.subplots(figsize=(6, 6))
ax.pie([counts_all.get('clean', 0), counts_all.get('buggy', 0)],
       labels=[f"clean\n({counts_all.get('clean',0)})",
               f"buggy\n({counts_all.get('buggy',0)})"],
       colors=['#4CAF50', '#F44336'],
       autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
ax.set_title('Ukupna distribucija klasa — AEEEM', fontsize=13, fontweight='bold')
plt.savefig(f"{OUTPUT_DIR}/02_ukupni_imbalance.png", dpi=150)
plt.close()
print("Grafikon 2")

sc_features = [
    'ck_oo_wmc', 'ck_oo_numberOfLinesOfCode', 'ck_oo_cbo',
    'ck_oo_rfc', 'ck_oo_dit', 'ck_oo_lcom'
]
sc_labels = ['WMC', 'LOC', 'CBO', 'RFC', 'DIT', 'LCOM']

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('Distribucija source-code metrika (log skala)', fontsize=13, fontweight='bold')
axes = axes.flatten()

for i, (feat, label) in enumerate(zip(sc_features, sc_labels)):
    data_log = np.log1p(all_df[feat].dropna())
    axes[i].hist(data_log, bins=50, color='#2196F3', alpha=0.8, edgecolor='white')
    axes[i].set_title(label)
    axes[i].set_xlabel('log(1 + vrijednost)')
    axes[i].set_ylabel('Broj klasa')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/03_distribucija_sc_metrika.png", dpi=150)
plt.close()
print("Grafikon 3")

sc_cols = FEATURE_GROUPS['Source-code']
corr = all_df[sc_cols].corr()
# Skrati imena za prikaz
short_names = [c.replace('ck_oo_', '').replace('numberOfL', 'nL')
                .replace('number', 'n').replace('Of', '') for c in sc_cols]
corr.index = short_names
corr.columns = short_names

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, annot=True, fmt='.1f', cmap='coolwarm', center=0,
            vmin=-1, vmax=1, ax=ax, linewidths=0.3, annot_kws={'size': 7})
ax.set_title('Korelacijska matrica — source-code metrike', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/04_korelacija_sc.png", dpi=150)
plt.close()
print("✓ Grafikon 4")

plot_features = [
    ('ck_oo_wmc',              'WMC (source-code)'),
    ('ck_oo_numberOfLinesOfCode', 'LOC (source-code)'),
    ('CvsEntropy',             'CvsEntropy (change)'),
    ('LDHH_numberOfLinesOfCode', 'LDHH LOC (evolution)'),
    ('WCHU_numberOfLinesOfCode', 'WCHU LOC (churn)'),
    ('numberOfBugsFoundUntil:', 'Prev. Bugs'),
]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('Buggy vs Clean — po kategorijama feature-a', fontsize=13, fontweight='bold')
axes = axes.flatten()

for i, (feat, label) in enumerate(plot_features):
    if feat not in all_df.columns:
        print(f"  UPOZORENJE: {feat} nije pronađen")
        continue
    buggy_data = np.log1p(all_df[all_df['class'] == 'buggy'][feat].dropna())
    clean_data = np.log1p(all_df[all_df['class'] == 'clean'][feat].dropna())
    axes[i].boxplot([clean_data, buggy_data],
                    tick_labels=['clean', 'buggy'],
                    patch_artist=True,
                    boxprops=dict(facecolor='#E3F2FD'),
                    medianprops=dict(color='red', linewidth=2))
    axes[i].set_title(label, fontsize=10)
    axes[i].set_ylabel('log(1 + vrijednost)')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/05_buggy_vs_clean.png", dpi=150)
plt.close()
print("Grafikon 5")

print(f"\nSvi grafikoni sačuvani u: {OUTPUT_DIR}/")
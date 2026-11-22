"""
category_importance.py - doprinos kategorija metrika predikciji (Random Forest, skup E3)

Odgovara na pitanje: koje KATEGORIJE metrika (izvorni kod, evolucija, historija
defekata) najviše doprinose predikciji, a ne samo koje pojedinačne metrike.

Dvije mjere (obje za RF s istim parametrima kao u aplikaciji):

1. Impurity importance po kategoriji.
   Konačni RF model (E3, svih 5 projekata spojeno, kao u train_model.py) daje
   važnost svake metrike; zbrajaju se važnosti metrika iste kategorije. Zbir
   svih kategorija je 100%. Kategorija s više metrika ima prirodno veći zbir,
   zato se prikazuje i prosjek po metrici.

2. Grupna permutacijska važnost (pad ROC-AUC).
   Isti within-project 10-fold CV kao u experiments.py. Na testnom foldu se sve
   kolone jedne kategorije zajedno promiješaju (isti redoslijed redova za sve
   kolone kategorije, pa se veze unutar kategorije ne kvare) i mjeri se za
   koliko ROC-AUC padne. Veći pad = model se više oslanja na tu kategoriju.
   Prikazuje se prosjek preko 5 projekata i std između projekata.

Ograničenje: ako dvije kategorije nose sličnu informaciju (npr. historija
defekata i evolucija), miješanje samo jedne od njih ne pokvari model mnogo jer
druga nadoknadi. Zato je mali pad kategorije znak "model je može zamijeniti",
a ne nužno "kategorija je beskorisna". Dopunski odgovor daju eksperimenti
E1, E2 i E3 (koliko F1 poraste kad se kategorija doda).

Rezultati: results_output/category_importance.csv i dva grafikona
(06_doprinos_kategorija.png, 07_doprinos_grupa_metrika.png).

Pokretanje (iz foldera projekta, kao i ostali skripti):  python category_importance.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from preprocessing import (load_arff_manual, remove_zero_variance,
                           handle_duplicates, PROJECTS,
                           SC_COLS, EVOLUTION_COLS, PREV_DEFECT_COLS)

OUTPUT_DIR = "results_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Isti RF parametri kao u train_model.py, experiments.py i aplikaciji
RF_PARAMS = dict(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',
    max_depth=10,
    min_samples_leaf=5,
    max_features='sqrt',
)

N_SPLITS = 10      # isto kao u experiments.py
N_REPEATS = 10     # koliko puta se svaka kategorija miješa na jednom foldu
E3_COLS = SC_COLS + EVOLUTION_COLS + PREV_DEFECT_COLS

# Tri kategorije iz prijave
GROUPS_CATEGORY = {
    'Izvorni kod (17)':      SC_COLS,
    'Evolucija (39)':        EVOLUTION_COLS,
    'Historija defekata (5)': PREV_DEFECT_COLS,
}
# Evolucija razložena na tri podgrupe
GROUPS_DETAIL = {
    'Izvorni kod (17)':       SC_COLS,
    'LDHH (17)':              [c for c in EVOLUTION_COLS if c.startswith('LDHH_')],
    'WCHU (17)':              [c for c in EVOLUTION_COLS if c.startswith('WCHU_')],
    'CVS entropija (5)':      [c for c in EVOLUTION_COLS if c.startswith('Cvs')],
    'Historija defekata (5)': PREV_DEFECT_COLS,
}
for _groups in (GROUPS_CATEGORY, GROUPS_DETAIL):
    assert sorted(sum(_groups.values(), [])) == sorted(E3_COLS), "grupe moraju pokriti svih 61 metriku"


def load_project(project):
    """Isto čišćenje kao u experiments.py i cross_project.py."""
    df = load_arff_manual(f"{project}.arff")
    df, _ = remove_zero_variance(df, project)
    df = handle_duplicates(df, project)
    df['label'] = (df['class'] == 'buggy').astype(int)
    for col in E3_COLS:
        if col not in df.columns:
            df[col] = 0.0      # konstantno 0 u tom projektu (zero-variance)
    return df[E3_COLS].values, df['label'].values


def impurity_by_group(groups, importance):
    """Zbir RF importance vrijednosti po grupama (zbir svih grupa = 1)."""
    out = {}
    for name, cols in groups.items():
        out[name] = float(sum(importance[c] for c in cols))
    return out


def permutation_drop(model, X_test, y_test, base_auc, idx, rng):
    """Prosječni pad ROC-AUC kad se kolone na pozicijama idx promiješaju zajedno."""
    drops = []
    for _ in range(N_REPEATS):
        perm = rng.permutation(len(X_test))
        Xp = X_test.copy()
        Xp[:, idx] = X_test[perm][:, idx]
        drops.append(base_auc - roc_auc_score(y_test, model.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops))


def run_permutation(all_data):
    """Vraća DataFrame: projekt x grupa (obje podjele) s prosječnim padom ROC-AUC po foldovima."""
    col_pos = {c: i for i, c in enumerate(E3_COLS)}
    rows = []
    for project, (X, y) in all_data.items():
        if len(np.bincount(y)) < 2 or int(np.bincount(y).min()) < N_SPLITS:
            print(f"  [{project}] premalo instanci jedne klase, preskačem.")
            continue
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
        # Pad po foldu za svaku grupu i za provjeru "sve kolone zajedno"
        all_groups = {('category', n): c for n, c in GROUPS_CATEGORY.items()}
        all_groups.update({('detail', n): c for n, c in GROUPS_DETAIL.items()})
        all_groups[('check', 'Sve metrike (provjera)')] = E3_COLS
        fold_drops = {k: [] for k in all_groups}
        base_aucs = []
        rng = np.random.default_rng(42)

        for train_idx, test_idx in skf.split(X, y):
            X_tr, X_te, y_tr, y_te = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
            if len(np.unique(y_te)) < 2:
                continue
            model = clone(RandomForestClassifier(**RF_PARAMS)).fit(X_tr, y_tr)
            base = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
            base_aucs.append(base)
            for key, cols in all_groups.items():
                idx = [col_pos[c] for c in cols]
                fold_drops[key].append(permutation_drop(model, X_te, y_te, base, idx, rng))

        print(f"  {project}: ROC-AUC bez miješanja = {np.mean(base_aucs):.3f}")
        for (level, name), drops in fold_drops.items():
            rows.append({'project': project, 'level': level, 'group': name,
                         'auc_drop': float(np.mean(drops))})
    return pd.DataFrame(rows)


def plot_level(table, title, filename, colors):
    """Dva panela: udio importance (%) i pad ROC-AUC, jedna traka po grupi."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    names = list(table['group'])
    cols = [colors[n] for n in names]
    y = np.arange(len(names))[::-1]

    ax = axes[0]
    ax.barh(y, table['impurity_share'] * 100, color=cols)
    for yi, v in zip(y, table['impurity_share'] * 100):
        ax.text(v + 0.8, yi, f"{v:.1f}%", va='center', fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlim(0, max(table['impurity_share'] * 100) * 1.2)
    ax.set_title("Udio u važnosti metrika modela (%)", fontsize=10, fontweight='bold')
    ax.set_xlabel("Zbir RF važnosti metrika u kategoriji (ukupno 100%)")

    ax = axes[1]
    ax.barh(y, table['perm_auc_drop_mean'], xerr=table['perm_auc_drop_std'],
            color=cols, error_kw=dict(ecolor='#5B6772', capsize=3, lw=1))
    for yi, v, s in zip(y, table['perm_auc_drop_mean'], table['perm_auc_drop_std']):
        ax.text(max(v, 0) + s + 0.003, yi, f"{v:.3f}", va='center', fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.axvline(0, color='#8A949C', lw=0.8)
    ax.set_title("Pad ROC-AUC kad se kategorija promiješa", fontsize=10, fontweight='bold')
    ax.set_xlabel("Prosjek preko 5 projekata (crta = std između projekata)")

    for a in axes:
        a.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, fontsize=11, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Sačuvano: {path}")


def main():
    print("Učitavam i čistim projekte ...")
    data = {p: load_project(p) for p in PROJECTS}

    # 1) Impurity importance konačnog E3 modela (svi projekti spojeni)
    X_all = np.vstack([data[p][0] for p in PROJECTS])
    y_all = np.concatenate([data[p][1] for p in PROJECTS])
    final = RandomForestClassifier(**RF_PARAMS).fit(X_all, y_all)
    importance = dict(zip(E3_COLS, final.feature_importances_))
    print(f"\nKonačni E3 model: {len(y_all)} instanci, zbir važnosti = {sum(importance.values()):.3f}")

    # 2) Permutacijska važnost po projektu
    print("\nGrupna permutacijska važnost (10-fold CV po projektu):")
    perm = run_permutation(data)

    out_tables = {}
    for level, groups in (('category', GROUPS_CATEGORY), ('detail', GROUPS_DETAIL)):
        imp = impurity_by_group(groups, importance)
        sub = perm[perm['level'] == level]
        wide = sub.pivot(index='group', columns='project', values='auc_drop').reindex(list(groups))
        table = pd.DataFrame({
            'level':                  level,
            'group':                  list(groups),
            'n_features':             [len(c) for c in groups.values()],
            'impurity_share':         [imp[g] for g in groups],
        })
        table['impurity_share_per_metric'] = table['impurity_share'] / table['n_features']
        table['perm_auc_drop_mean'] = wide.mean(axis=1).values
        table['perm_auc_drop_std'] = wide.std(axis=1, ddof=1).values
        for p in PROJECTS:
            table[f'drop_{p}'] = wide[p].values
        out_tables[level] = table

    result = pd.concat(out_tables.values(), ignore_index=True).round(4)
    csv_path = os.path.join(OUTPUT_DIR, "category_importance.csv")
    result.to_csv(csv_path, index=False)
    print(f"\nSačuvano: {csv_path}")

    for level, label in (('category', 'KATEGORIJE'), ('detail', 'GRUPE (evolucija razložena)')):
        t = out_tables[level]
        print(f"\n{label}")
        print(t[['group', 'n_features', 'impurity_share', 'impurity_share_per_metric',
                 'perm_auc_drop_mean', 'perm_auc_drop_std']].round(4).to_string(index=False))

    chk = perm[perm['level'] == 'check']['auc_drop']
    print(f"\nProvjera: miješanje svih metrika odjednom spušta ROC-AUC za {chk.mean():.3f} "
          f"(očekivano oko prosječnog ROC-AUC minus 0.5)")

    print("\nGrafikoni:")
    plot_level(out_tables['category'],
               "Doprinos kategorija metrika (Random Forest, skup E3)",
               "06_doprinos_kategorija.png",
               {'Izvorni kod (17)': '#A9B6BF', 'Evolucija (39)': '#6F8190',
                'Historija defekata (5)': '#1A232C'})
    plot_level(out_tables['detail'],
               "Doprinos grupa metrika (Random Forest, skup E3)",
               "07_doprinos_grupa_metrika.png",
               {'Izvorni kod (17)': '#A9B6BF', 'LDHH (17)': '#6F8190',
                'WCHU (17)': '#8FA0AD', 'CVS entropija (5)': '#4A5D6C',
                'Historija defekata (5)': '#1A232C'})


if __name__ == "__main__":
    main()
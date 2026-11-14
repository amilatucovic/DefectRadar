import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

OUTPUT_DIR = "results_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv("results.csv")

PROJECTS = ["EQ", "JDT", "LC", "ML", "PDE"]
EXPERIMENTS = ["E1", "E2", "E3"]
MODELS = ["LR", "RF", "NB"]
MODEL_LABELS = {"LR": "LR", "RF": "RF", "NB": "NB"}
COLORS = {"E1": "#A9B6BF", "E2": "#6F8190", "E3": "#1A232C"}

# ── Grafikon 1: F1 po projektu i eksperimentu (grouped bar) ─────────────
fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=True)
fig.suptitle("F1-score po projektu i eksperimentu (prosjek modela)",
             fontsize=13, fontweight='bold', y=1.02)

for ax, project in zip(axes, PROJECTS):
    sub = df[df['project'] == project].groupby('experiment')['f1'].mean()
    vals = [sub.get(e, 0) for e in EXPERIMENTS]
    bars = ax.bar(EXPERIMENTS, vals, color=[COLORS[e] for e in EXPERIMENTS],
                  width=0.5, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.3f}", ha='center', va='bottom', fontsize=8)
    ax.set_title(project, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 0.95)
    ax.set_xlabel("Eksperiment")
    ax.grid(axis='y', alpha=0.3)

axes[0].set_ylabel("F1-score")
legend = [mpatches.Patch(color=COLORS[e], label=e) for e in EXPERIMENTS]
fig.legend(handles=legend, loc='lower center', ncol=3,
           bbox_to_anchor=(0.5, -0.05), fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/01_f1_po_projektu.png", dpi=150, bbox_inches='tight')
plt.close()
print("Grafikon 1 sačuvan.")

# ── Grafikon 2: Heatmapa F1 (model x projekt, po eksperimentu) ──────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Heatmapa F1-score po modelu i projektu",
             fontsize=13, fontweight='bold')

for ax, exp in zip(axes, EXPERIMENTS):
    pivot = df[df['experiment'] == exp].pivot(
        index='classifier', columns='project', values='f1'
    ).reindex(index=MODELS, columns=PROJECTS)
    pivot.index = [MODEL_LABELS[m] for m in pivot.index]

    im = ax.imshow(pivot.values, cmap='Blues', vmin=0.1, vmax=0.85)
    ax.set_xticks(range(len(PROJECTS)))
    ax.set_yticks(range(len(MODELS)))
    ax.set_xticklabels(PROJECTS)
    ax.set_yticklabels(list(MODEL_LABELS.values()))
    ax.set_title(f"Eksperiment {exp}", fontsize=11, fontweight='bold')

    for i in range(len(MODELS)):
        for j in range(len(PROJECTS)):
            val = pivot.values[i, j]
            color = 'white' if val > 0.6 else 'black'
            ax.text(j, i, f"{val:.3f}", ha='center', va='center',
                    fontsize=9, color=color, fontweight='bold')

    plt.colorbar(im, ax=ax, shrink=0.8)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/02_heatmapa_f1.png", dpi=150, bbox_inches='tight')
plt.close()
print("Grafikon 2 sačuvan.")

# ── Grafikon 3: PR-AUC po eksperimentu i projektu ───────────────────────
fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=True)
fig.suptitle("PR-AUC po projektu i eksperimentu (prosjek modela)",
             fontsize=13, fontweight='bold', y=1.02)

for ax, project in zip(axes, PROJECTS):
    sub = df[df['project'] == project].groupby('experiment')['pr_auc'].mean()
    vals = [sub.get(e, 0) for e in EXPERIMENTS]
    bars = ax.bar(EXPERIMENTS, vals, color=[COLORS[e] for e in EXPERIMENTS],
                  width=0.5, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.3f}", ha='center', va='bottom', fontsize=8)
    ax.set_title(project, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 0.95)
    ax.set_xlabel("Eksperiment")
    ax.grid(axis='y', alpha=0.3)

axes[0].set_ylabel("PR-AUC")
fig.legend(handles=legend, loc='lower center', ncol=3,
           bbox_to_anchor=(0.5, -0.05), fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/03_prauc_po_projektu.png", dpi=150, bbox_inches='tight')
plt.close()
print("Grafikon 3 sačuvan.")

# ── Grafikon 4: Poboljšanje E1→E2 po projektu i modelu ──────────────────
fig, ax = plt.subplots(figsize=(12, 5))

x = np.arange(len(PROJECTS))
width = 0.25
for i, model in enumerate(MODELS):
    e1 = df[(df['classifier'] == model) & (df['experiment'] == 'E1')].set_index('project')['f1']
    e2 = df[(df['classifier'] == model) & (df['experiment'] == 'E2')].set_index('project')['f1']
    delta = (e2 - e1).reindex(PROJECTS).fillna(0)
    bars = ax.bar(x + i*width, delta.values, width,
                  label=MODEL_LABELS[model],
                  color=['#A9B6BF', '#1A232C', '#6F8190'][i],
                  edgecolor='white')
    for bar, v in zip(bars, delta.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.003 if v >= 0 else -0.015),
                f"{v:+.3f}", ha='center', va='bottom', fontsize=7.5)

ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax.set_xticks(x + width)
ax.set_xticklabels(PROJECTS)
ax.set_ylabel("ΔF1 (E2 − E1)")
ax.set_title("Poboljšanje F1-score dodavanjem evolucijskih metrika (E1 → E2)",
             fontsize=12, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/04_delta_f1_e1_e2.png", dpi=150, bbox_inches='tight')
plt.close()
print("Grafikon 4 sačuvan.")

# ── Grafikon 5: Precision vs Recall scatter ──────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Precision vs Recall po modelu i eksperimentu",
             fontsize=13, fontweight='bold')

markers = {"EQ": "o", "JDT": "s", "LC": "^", "ML": "D", "PDE": "P"}
exp_colors = COLORS

for ax, model in zip(axes, MODELS):
    sub = df[df['classifier'] == model]
    for exp in EXPERIMENTS:
        for proj in PROJECTS:
            row = sub[(sub['experiment'] == exp) & (sub['project'] == proj)]
            if not row.empty:
                ax.scatter(row['recall'].values[0], row['precision'].values[0],
                           color=exp_colors[exp], marker=markers[proj],
                           s=80, alpha=0.85, zorder=3)
    ax.set_title(MODEL_LABELS[model], fontsize=11, fontweight='bold')
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)

# Legenda
exp_handles = [mpatches.Patch(color=COLORS[e], label=f"Eksperiment {e}") for e in EXPERIMENTS]
proj_handles = [plt.Line2D([0], [0], marker=markers[p], color='gray',
                linestyle='None', markersize=8, label=p) for p in PROJECTS]
fig.legend(handles=exp_handles + proj_handles,
           loc='lower center', ncol=8, bbox_to_anchor=(0.5, -0.08), fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/05_precision_recall_scatter.png", dpi=150, bbox_inches='tight')
plt.close()
print("Grafikon 5 sačuvan.")

# ── Sumarni CSV po eksperimentu ──────────────────────────────────────────
summary = df.groupby(['experiment', 'classifier'])[['precision','recall','f1','roc_auc','pr_auc']].mean().round(4)
summary.to_csv(f"{OUTPUT_DIR}/summary_by_experiment.csv")
print("\nSumarni CSV sačuvan.")
print("\nProsjek F1 po eksperimentu (svi projekti i modeli):")
print(df.groupby('experiment')['f1'].mean().round(4))
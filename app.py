from flask import Flask, render_template, request, jsonify, send_from_directory
import joblib
import numpy as np
import pandas as pd
import io
import math
import os
import shap

app = Flask(__name__)


# ── Serviranje slika iz results_output/ foldera ──────────────────────────────
@app.route('/static/results_output/<path:filename>')
def results_output(filename):
    """Omogućava results_page.html da učita PNG grafikone iz results_output/."""
    return send_from_directory('results_output', filename)

# ── Učitaj sva tri modela pri pokretanju ────────────────────────────────────
EXPERIMENTS = {
    'E1': {
        'model':       joblib.load("models/rf_e1.pkl"),
        'features':    joblib.load("models/feature_names_e1.pkl"),
        'importances': joblib.load("models/feature_importance_e1.pkl"),
    },
    'E2': {
        'model':       joblib.load("models/rf_e2.pkl"),
        'features':    joblib.load("models/feature_names_e2.pkl"),
        'importances': joblib.load("models/feature_importance_e2.pkl"),
    },
    'E3': {
        'model':       joblib.load("models/rf_e3.pkl"),
        'features':    joblib.load("models/feature_names_e3.pkl"),
        'importances': joblib.load("models/feature_importance_e3.pkl"),
    },
}

# ── SHAP explainer za svaki model (kreira se jednom pri pokretanju) ─────────
for _exp in EXPERIMENTS.values():
    _exp['explainer'] = shap.TreeExplainer(_exp['model'])


def explain_rows(exp, X, top_n=6):
    """Lokalna SHAP objašnjenja za sve redove matrice X odjednom.

    Za RandomForest TreeExplainer radi u prostoru vjerovatnoće, pa je
    base_value + suma doprinosa = vjerovatnoća klase BUGGY.
    Doprinosi su u procentnim bodovima (pozitivno = povećava rizik).
    'others' je zbir doprinosa metrika koje nisu u top_n, pa se zbir uvijek slaže.
    Vraća listu dict-ova, po jedan za svaki red.
    """
    explainer = exp['explainer']
    sv = explainer.shap_values(X)

    # Različite verzije shap-a vraćaju različite oblike
    if isinstance(sv, list):            # starije verzije: [clean, buggy]
        contrib_all = np.asarray(sv[1])
    else:
        sv = np.asarray(sv)
        contrib_all = sv[:, :, 1] if sv.ndim == 3 else sv

    ev = np.atleast_1d(explainer.expected_value)
    base = float(ev[1]) if len(ev) > 1 else float(ev[0])

    result = []
    for r in range(X.shape[0]):
        contrib = contrib_all[r]
        order = np.argsort(np.abs(contrib))[::-1][:top_n]
        items = [{
            'name':         get_friendly(exp['features'][i]),
            'value':        round(float(X[r][i]), 2),
            'contribution': round(float(contrib[i]) * 100, 1),
        } for i in order]
        others = float(contrib.sum() - contrib[order].sum()) * 100
        result.append({
            'base_value':    round(base * 100, 1),
            'items':         items,
            'others':        round(others, 1),
            'others_count':  int(len(contrib) - len(order)),
        })
    return result


def explain_prediction(exp, x_row, top_n=6):
    """Objašnjenje za jednu predikciju (ručni unos)."""
    return explain_rows(exp, x_row, top_n)[0]


def resolve_experiment(raw):
    """Vraća (exp_key, None) ili (None, poruka_greške).

    Naziv eksperimenta se ne zamjenjuje tiho zadanom vrijednošću: ako je
    nepoznat ili nedostaje, korisnik dobija grešku umjesto predikcije
    drugog modela od onog koji je odabrao.
    """
    if raw is None or str(raw).strip() == '':
        return None, 'Nije odabran skup metrika. Dozvoljene vrijednosti: ' + ', '.join(EXPERIMENTS) + '.'
    exp_key = str(raw).strip().upper()
    if exp_key not in EXPERIMENTS:
        return None, (f"Nepoznat skup metrika '{raw}'. "
                      f"Dozvoljene vrijednosti: {', '.join(EXPERIMENTS)}.")
    return exp_key, None


# ── Kategorije za UI grupiranje ──────────────────────────────────────────────
_all_features = EXPERIMENTS['E3']['features']
CATEGORIES = {
    'Source-code metrike':       [f for f in _all_features if f.startswith('ck_oo_')],
    'Evolucione metrike (LDHH)': [f for f in _all_features if f.startswith('LDHH_')],
    'Evolucione metrike (WCHU)': [f for f in _all_features if f.startswith('WCHU_')],
    'CVS entropija':             [f for f in _all_features if f.startswith('Cvs')],
    'Historija defekata':        [f for f in _all_features if 'BugsFoundUntil' in f],
}

FRIENDLY_NAMES = {
    'ck_oo_wmc':                          'WMC - Weighted Methods per Class',
    'ck_oo_dit':                          'DIT - Depth of Inheritance Tree',
    'ck_oo_noc':                          'NOC - Number of Children',
    'ck_oo_cbo':                          'CBO - Coupling Between Objects',
    'ck_oo_rfc':                          'RFC - Response for Class',
    'ck_oo_lcom':                         'LCOM - Lack of Cohesion',
    'ck_oo_fanIn':                        'Fan-In',
    'ck_oo_fanOut':                       'Fan-Out',
    'ck_oo_numberOfLinesOfCode':          'Broj linija koda (LOC)',
    'ck_oo_numberOfMethods':              'Broj metoda',
    'ck_oo_numberOfPublicMethods':        'Broj javnih metoda',
    'ck_oo_numberOfPrivateMethods':       'Broj privatnih metoda',
    'ck_oo_numberOfAttributes':           'Broj atributa',
    'ck_oo_numberOfPublicAttributes':     'Broj javnih atributa',
    'ck_oo_numberOfPrivateAttributes':    'Broj privatnih atributa',
    'ck_oo_numberOfAttributesInherited':  'Broj naslijeđenih atributa',
    'ck_oo_numberOfMethodsInherited':     'Broj naslijeđenih metoda',
    'CvsEntropy':                         'CVS entropija',
    'CvsWEntropy':                        'CVS ponderisana entropija',
    'CvsLinEntropy':                      'CVS linearna entropija',
    'CvsLogEntropy':                      'CVS logaritamska entropija',
    'CvsExpEntropy':                      'CVS eksponencijalna entropija',
    'numberOfBugsFoundUntil:':            'Ukupan broj prethodno pronađenih bugova',
    'numberOfNonTrivialBugsFoundUntil:':  'Broj netrivijalnih bugova',
    'numberOfCriticalBugsFoundUntil:':    'Broj kritičnih bugova',
    'numberOfMajorBugsFoundUntil:':       'Broj major bugova',
    'numberOfHighPriorityBugsFoundUntil:':'Broj high-priority bugova',
}


def get_friendly(name):
    if name in FRIENDLY_NAMES:
        return FRIENDLY_NAMES[name]
    for prefix in ['LDHH_', 'WCHU_']:
        if name.startswith(prefix):
            base = name[len(prefix):]
            return f"{prefix.strip('_')} - {base}"
    return name


def load_results_stats():
    """Čita results.csv i vraća statistike za results_page.html.

    Podržava i stari format (samo mean kolone) i novi format (mean + std).
    Ako results.csv ne postoji, vraća None.
    """
    csv_path = "results.csv"
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)

    # Kolona za F1 prosjek
    f1_col = 'f1' if 'f1' in df.columns else None
    if f1_col is None:
        return None

    # Std kolona ako postoji (novi format)
    has_std = 'f1_std' in df.columns
    has_accuracy = 'accuracy' in df.columns

    # ── Statistike za stat tiles ─────────────────────────────────────────
    # Najbolji prosječni F1 (RF, E3, prosjek svih projekata)
    rf_e3 = df[(df['classifier'] == 'RF') & (df['experiment'] == 'E3')]
    best_f1 = round(rf_e3[f1_col].mean(), 3) if not rf_e3.empty else None
    best_f1_std = round(rf_e3['f1_std'].mean(), 3) if (has_std and not rf_e3.empty) else None

    # Poboljšanje E1→E2 za RF
    rf_e1 = df[(df['classifier'] == 'RF') & (df['experiment'] == 'E1')][f1_col].mean()
    rf_e2 = df[(df['classifier'] == 'RF') & (df['experiment'] == 'E2')][f1_col].mean()
    delta_e1_e2 = round(rf_e2 - rf_e1, 3) if (rf_e1 and rf_e2) else None

    # ── Tabela: svi redovi ───────────────────────────────────────────────
    rows = []
    for _, row in df.iterrows():
        r = {
            'project':    row['project'],
            'experiment': row['experiment'],
            'classifier': row['classifier'],
            'precision':  round(row['precision'], 3),
            'recall':     round(row['recall'], 3),
            'f1':         round(row['f1'], 3),
            'roc_auc':    round(row['roc_auc'], 3),
            'pr_auc':     round(row['pr_auc'], 3),
        }
        # Std kolone - ako postoje
        if has_std:
            r['f1_std']      = round(row['f1_std'], 3)
            r['roc_auc_std'] = round(row['roc_auc_std'], 3)
        # Accuracy - ako je results.csv generisan novijom verzijom experiments.py
        if has_accuracy:
            r['accuracy'] = round(row['accuracy'], 3)
            if has_std and 'accuracy_std' in df.columns:
                r['accuracy_std'] = round(row['accuracy_std'], 3)
        rows.append(r)

    # ── Označi redove s najboljim F1 po projektu ─────────────────────────
    best_per_project = (
        df.groupby('project')[f1_col].max().to_dict()
    )
    for r in rows:
        r['is_best'] = (r['f1'] == best_per_project.get(r['project']))

    return {
        'best_f1':       best_f1,
        'best_f1_std':   best_f1_std,
        'delta_e1_e2':   delta_e1_e2,
        'has_std':       has_std,
        'has_accuracy':  has_accuracy,
        'rows':          rows,
        'n_projects':    df['project'].nunique(),
    }


def load_cross_project_stats():
    """Čita cross_project_results.csv (LOPO evaluacija) za stranicu /cross_project.

    Ako postoji i results.csv, dodaje poređenje s within-project evaluacijom
    za Random Forest. Ako cross_project_results.csv ne postoji, vraća None.
    """
    path = "cross_project_results.csv"
    if not os.path.exists(path):
        return None

    df = pd.read_csv(path)
    metrics = ['precision', 'recall', 'f1', 'roc_auc', 'pr_auc']

    rows = []
    best_f1 = df.groupby('test_project')['f1'].max().to_dict()
    for _, r in df.iterrows():
        row = {k: r[k] for k in ['test_project', 'experiment', 'classifier']}
        row.update({k: round(float(r[k]), 3) for k in metrics})
        row['n_train'] = int(r['n_train'])
        row['n_test'] = int(r['n_test'])
        row['buggy_test_pct'] = float(r['buggy_test_pct'])
        row['is_best'] = (row['f1'] == best_f1.get(r['test_project']))
        rows.append(row)

    summary = (df.groupby(['experiment', 'classifier'])[['f1', 'roc_auc', 'pr_auc']]
               .mean().round(3).reset_index())
    summary_rows = summary.to_dict('records')

    # Poređenje RF: within-project (results.csv) i LOPO
    comparison = []
    within = None
    if os.path.exists("results.csv"):
        within = pd.read_csv("results.csv")
    for exp in ['E1', 'E2', 'E3']:
        lopo = df[(df['classifier'] == 'RF') & (df['experiment'] == exp)]
        item = {
            'experiment': exp,
            'lopo_f1': round(lopo['f1'].mean(), 3),
            'lopo_auc': round(lopo['roc_auc'].mean(), 3),
            'within_f1': None, 'within_auc': None,
        }
        if within is not None:
            w = within[(within['classifier'] == 'RF') & (within['experiment'] == exp)]
            if not w.empty:
                item['within_f1'] = round(w['f1'].mean(), 3)
                item['within_auc'] = round(w['roc_auc'].mean(), 3)
        comparison.append(item)

    # Podaci za grafikone: RF, E3, po testnom projektu (LOPO naspram istog projekta)
    per_project = []
    for proj in df['test_project'].unique():
        l = df[(df['classifier'] == 'RF') & (df['experiment'] == 'E3')
               & (df['test_project'] == proj)]
        if l.empty:
            continue
        item = {
            'project': str(proj),
            'lopo_f1': round(float(l['f1'].iloc[0]), 3),
            'lopo_auc': round(float(l['roc_auc'].iloc[0]), 3),
            'buggy_pct': float(l['buggy_test_pct'].iloc[0]),
            'within_f1': None,
        }
        if within is not None:
            w = within[(within['classifier'] == 'RF') & (within['experiment'] == 'E3')
                       & (within['project'] == proj)]
            if not w.empty:
                item['within_f1'] = round(float(w['f1'].iloc[0]), 3)
        per_project.append(item)

    rf = {c['experiment']: c for c in comparison}
    return {
        'chart': {'comparison': comparison, 'per_project': per_project},
        'rows': rows,
        'summary': summary_rows,
        'comparison': comparison,
        'rf_e3_f1': rf['E3']['lopo_f1'],
        'rf_e3_auc': rf['E3']['lopo_auc'],
        'drop_f1': (round(rf['E3']['lopo_f1'] - rf['E3']['within_f1'], 3)
                    if rf['E3']['within_f1'] is not None else None),
        'n_projects': df['test_project'].nunique(),
    }


@app.route('/')
def index():
    cats = {cat: [(f, get_friendly(f)) for f in feats]
            for cat, feats in CATEGORIES.items()}
    return render_template('index.html', categories=cats)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': True, 'message': 'Zahtjev mora biti JSON objekt s vrijednostima metrika.'}), 400

    exp_key, err = resolve_experiment(data.get('experiment'))
    if err:
        return jsonify({'error': True, 'message': err}), 400

    exp = EXPERIMENTS[exp_key]
    feature_names   = exp['features']
    model           = exp['model']
    importance_dict = exp['importances']

    # Validacija - svako polje mora biti konačan broj
    # (ne prazno, ne tekst, ne NaN i ne beskonačno, npr. 'nan', 'inf' ili 1e999)
    missing, non_finite, values = [], [], []
    for feat in feature_names:
        val = data.get(feat, '')
        try:
            num = float(val)
        except (ValueError, TypeError):
            missing.append(get_friendly(feat))
            values.append(0.0)
            continue
        if not math.isfinite(num):
            non_finite.append(get_friendly(feat))
        values.append(num)

    if missing or non_finite:
        parts = []
        if missing:
            parts.append(f'{len(missing)} polje(a) je prazno ili nije broj '
                         f'(npr. {", ".join(missing[:3])})')
        if non_finite:
            parts.append(f'{len(non_finite)} polje(a) sadrži NaN ili beskonačnu vrijednost '
                         f'(npr. {", ".join(non_finite[:3])})')
        return jsonify({
            'error': True,
            'missing': missing[:5],   # prvih 5 da ne preplavi UI
            'missing_count': len(missing),
            'non_finite': non_finite[:5],
            'non_finite_count': len(non_finite),
            'message': 'Ručni unos zahtijeva konačan broj u svakom polju odabranog skupa metrika. '
                       + '; '.join(parts) + '.',
        }), 400

    X = np.array(values).reshape(1, -1)
    prob = model.predict_proba(X)[0][1]
    pred = int(prob >= 0.5)

    top_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:8]
    top_display = [
        {
            'name':       get_friendly(f),
            'importance': round(imp * 100, 1),
            'value':      round(float(data.get(f, 0) or 0), 2),
        }
        for f, imp in top_features
    ]

    return jsonify({
        'probability':  round(prob * 100, 1),
        'prediction':   pred,
        'label':        'BUGGY' if pred else 'CLEAN',
        'experiment':   exp_key,
        'n_features':   len(feature_names),
        'top_features': top_display,
        'explanation':  explain_prediction(exp, X),
    })


@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    """CSV upload - predikcija za više redova odjednom.

    Očekuje multipart/form-data s poljem 'file' (CSV) i 'experiment' (E1/E2/E3).
    CSV mora imati header red s imenima feature-a. Redosljed kolona nije bitan.
    Kolone koje nisu feature nisu greška - ignorišu se.
    """
    if 'file' not in request.files:
        return jsonify({'error': True, 'message': 'Nema fajla u zahtevu.'}), 400

    exp_key, err = resolve_experiment(request.form.get('experiment'))
    if err:
        return jsonify({'error': True, 'message': err}), 400

    exp           = EXPERIMENTS[exp_key]
    feature_names = exp['features']
    model         = exp['model']
    importance_dict = exp['importances']

    raw = request.files['file'].read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        return jsonify({'error': True, 'message': f'Greška pri čitanju CSV-a: {e}'}), 400

    # Prazan CSV (npr. neispunjen predložak - samo header, bez redova)
    if df.empty:
        return jsonify({
            'error': True,
            'message': 'CSV ne sadrži nijedan red s podacima. Ako ste preuzeli predložak, '
                       'popunite barem jedan red vrijednostima metrika prije učitavanja.',
        }), 400

    # Provjeri koje kolone nedostaju
    missing_cols = [f for f in feature_names if f not in df.columns]
    if missing_cols:
        friendly_missing = [get_friendly(f) for f in missing_cols[:5]]
        return jsonify({
            'error': True,
            'message': (f'CSV ne sadrži {len(missing_cols)} potrebnih kolona za {exp_key}. '
                        f'Prvih 5: {", ".join(friendly_missing)}. '
                        f'Preuzmite predložak ispod.'),
            'missing_cols': missing_cols,
        }), 400

    # Izgradi matricu samo od feature kolona, u ispravnom redoslijedu
    try:
        X = df[feature_names].astype(float).values
    except Exception as e:
        return jsonify({'error': True, 'message': f'Kolona sadrži nenumeričke vrijednosti: {e}'}), 400

    # Prazne ćelije (NaN) i inf ne smiju do modela: Random Forest bi ih tiho
    # obradio i vratio predikciju koja ne odgovara stvarnim podacima.
    finite = np.isfinite(X)
    if not finite.all():
        bad_rows = np.where(~finite.all(axis=1))[0]
        first_row = int(bad_rows[0])
        first_col = int(np.where(~finite[first_row])[0][0])
        shown = ', '.join(str(int(i) + 1) for i in bad_rows[:5])
        more = f' i još {len(bad_rows) - 5}' if len(bad_rows) > 5 else ''
        return jsonify({
            'error': True,
            'message': (f'CSV sadrži prazne, NaN ili beskonačne vrijednosti u {len(bad_rows)} red(ova): '
                        f'{shown}{more} (brojanje bez headera). Prvi problem: red {first_row + 1}, '
                        f'kolona "{feature_names[first_col]}". Svaka metrika mora imati konačan broj.'),
            'bad_rows': [int(i) + 1 for i in bad_rows[:50]],
        }), 400

    probs = model.predict_proba(X)[:, 1]

    # Globalna važnost metrika (ista za sve redove)
    top_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:8]
    top_display  = [{'name': get_friendly(f), 'importance': round(imp * 100, 1)}
                    for f, imp in top_features]

    explanations = explain_rows(exp, X)

    rows = []
    for i, (prob, row_data) in enumerate(zip(probs, df.itertuples(index=False))):
        prob_pct = round(float(prob) * 100, 1)
        # Pokušaj dohvatiti ime klase/fajla iz CSV-a ako postoji
        label_col = next((c for c in df.columns if c.lower() in ('class', 'name', 'component', 'file')), None)
        name = getattr(row_data, label_col, f'Klasa {i+1}') if label_col else f'Klasa {i+1}'
        rows.append({
            'row':         i + 1,
            'name':        str(name),
            'probability': prob_pct,
            'label':       'BUGGY' if prob >= 0.5 else 'CLEAN',
            'explanation': explanations[i],
        })

    return jsonify({
        'experiment':   exp_key,
        'n_rows':       len(rows),
        'n_features':   len(feature_names),
        'rows':         rows,
        'top_features': top_display,
    })


@app.route('/csv_template/<exp_key>')
def csv_template(exp_key):
    """Vraća prazan CSV predložak s ispravnim kolonama za odabrani eksperiment."""
    exp_key = exp_key.upper()
    if exp_key not in EXPERIMENTS:
        return 'Nepoznat eksperiment', 404
    feature_names = EXPERIMENTS[exp_key]['features']
    # Jedna prazna linija s headerom
    content = ','.join(feature_names) + '\n'
    return content, 200, {
        'Content-Type': 'text/csv',
        'Content-Disposition': f'attachment; filename="predlozak_{exp_key}.csv"',
    }


@app.route('/results')
def results():
    stats = load_results_stats()
    return render_template('results_page.html', stats=stats)


@app.route('/cross_project')
def cross_project():
    stats = load_cross_project_stats()
    return render_template('cross_project_page.html', stats=stats)


if __name__ == '__main__':
    app.run(debug=True)
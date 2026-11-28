"""
test_defectradar.py - automatizovani testovi aplikacije DefectRadar (33 testna slucaja)

Testovi se salju Flask test klijentom (bez pokretanja web servera) na stvarni kod
aplikacije app.py s ucitanim modelima. Testni ulazi su RUCNO SASTAVLJENI ilustrativni
primjeri (velika i slozena klasa: WMC 52, 1100 linija koda; mala i jednostavna klasa:
WMC 4, 55 linija koda), a ne klase iz AEEEM skupa.

Pokretanje (iz foldera projekta, gdje se nalazi app.py):
    python test_defectradar.py

Rezultati se ispisuju u terminal i spremaju u qa_results.json (osnova za Prilog A).
"""
import sys, os
sys.path.insert(0, os.getcwd())
import io, json, math, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from app import app, EXPERIMENTS

c = app.test_client()
ex = json.loads(r'''{"buggy": {"ck_oo_wmc": 52.0, "ck_oo_dit": 4.0, "ck_oo_noc": 0.0, "ck_oo_cbo": 32.0, "ck_oo_rfc": 98.0, "ck_oo_lcom": 145.0, "ck_oo_fanIn": 3.0, "ck_oo_fanOut": 28.0, "ck_oo_numberOfLinesOfCode": 1100.0, "ck_oo_numberOfMethods": 22.0, "ck_oo_numberOfPublicMethods": 15.0, "ck_oo_numberOfPrivateMethods": 7.0, "ck_oo_numberOfAttributes": 18.0, "ck_oo_numberOfPublicAttributes": 4.0, "ck_oo_numberOfPrivateAttributes": 14.0, "ck_oo_numberOfAttributesInherited": 3.0, "ck_oo_numberOfMethodsInherited": 5.0, "LDHH_wmc": 48.0, "LDHH_dit": 4.0, "LDHH_noc": 0.0, "LDHH_cbo": 29.0, "LDHH_rfc": 280.0, "LDHH_lcom": 130.0, "LDHH_fanIn": 3.0, "LDHH_fanOut": 25.0, "LDHH_numberOfLinesOfCode": 1050.0, "LDHH_numberOfMethods": 21.0, "LDHH_numberOfPublicMethods": 14.0, "LDHH_numberOfPrivateMethods": 7.0, "LDHH_numberOfAttributes": 17.0, "LDHH_numberOfPublicAttributes": 4.0, "LDHH_numberOfPrivateAttributes": 13.0, "LDHH_numberOfAttributesInherited": 3.0, "LDHH_numberOfMethodsInherited": 6.0, "WCHU_wmc": 50.0, "WCHU_dit": 4.0, "WCHU_noc": 0.0, "WCHU_cbo": 30.0, "WCHU_rfc": 250.0, "WCHU_lcom": 138.0, "WCHU_fanIn": 3.0, "WCHU_fanOut": 26.0, "WCHU_numberOfLinesOfCode": 1080.0, "WCHU_numberOfMethods": 22.0, "WCHU_numberOfPublicMethods": 15.0, "WCHU_numberOfPrivateMethods": 7.0, "WCHU_numberOfAttributes": 17.0, "WCHU_numberOfPublicAttributes": 4.0, "WCHU_numberOfPrivateAttributes": 13.0, "WCHU_numberOfAttributesInherited": 3.0, "WCHU_numberOfMethodsInherited": 5.0, "CvsEntropy": 0.95, "CvsWEntropy": 0.97, "CvsLinEntropy": 0.96, "CvsLogEntropy": 0.94, "CvsExpEntropy": 0.98, "numberOfBugsFoundUntil:": 9.0, "numberOfNonTrivialBugsFoundUntil:": 6.0, "numberOfCriticalBugsFoundUntil:": 2.0, "numberOfMajorBugsFoundUntil:": 4.0, "numberOfHighPriorityBugsFoundUntil:": 5.0}, "clean": {"ck_oo_wmc": 4.0, "ck_oo_dit": 1.0, "ck_oo_noc": 0.0, "ck_oo_cbo": 3.0, "ck_oo_rfc": 9.0, "ck_oo_lcom": 2.0, "ck_oo_fanIn": 2.0, "ck_oo_fanOut": 2.0, "ck_oo_numberOfLinesOfCode": 55.0, "ck_oo_numberOfMethods": 4.0, "ck_oo_numberOfPublicMethods": 3.0, "ck_oo_numberOfPrivateMethods": 1.0, "ck_oo_numberOfAttributes": 3.0, "ck_oo_numberOfPublicAttributes": 1.0, "ck_oo_numberOfPrivateAttributes": 2.0, "ck_oo_numberOfAttributesInherited": 0.0, "ck_oo_numberOfMethodsInherited": 1.0, "LDHH_wmc": 4.0, "LDHH_dit": 1.0, "LDHH_noc": 0.0, "LDHH_cbo": 3.0, "LDHH_rfc": 9.0, "LDHH_lcom": 2.0, "LDHH_fanIn": 2.0, "LDHH_fanOut": 2.0, "LDHH_numberOfLinesOfCode": 52.0, "LDHH_numberOfMethods": 4.0, "LDHH_numberOfPublicMethods": 3.0, "LDHH_numberOfPrivateMethods": 1.0, "LDHH_numberOfAttributes": 3.0, "LDHH_numberOfPublicAttributes": 1.0, "LDHH_numberOfPrivateAttributes": 2.0, "LDHH_numberOfAttributesInherited": 0.0, "LDHH_numberOfMethodsInherited": 1.0, "WCHU_wmc": 4.0, "WCHU_dit": 1.0, "WCHU_noc": 0.0, "WCHU_cbo": 3.0, "WCHU_rfc": 9.0, "WCHU_lcom": 2.0, "WCHU_fanIn": 2.0, "WCHU_fanOut": 2.0, "WCHU_numberOfLinesOfCode": 53.0, "WCHU_numberOfMethods": 4.0, "WCHU_numberOfPublicMethods": 3.0, "WCHU_numberOfPrivateMethods": 1.0, "WCHU_numberOfAttributes": 3.0, "WCHU_numberOfPublicAttributes": 1.0, "WCHU_numberOfPrivateAttributes": 2.0, "WCHU_numberOfAttributesInherited": 0.0, "WCHU_numberOfMethodsInherited": 1.0, "CvsEntropy": 0.12, "CvsWEntropy": 0.08, "CvsLinEntropy": 0.1, "CvsLogEntropy": 0.09, "CvsExpEntropy": 0.11, "numberOfBugsFoundUntil:": 0.0, "numberOfNonTrivialBugsFoundUntil:": 0.0, "numberOfCriticalBugsFoundUntil:": 0.0, "numberOfMajorBugsFoundUntil:": 0.0, "numberOfHighPriorityBugsFoundUntil:": 0.0}}''')
res = []
def rec(i, desc, expected, ok, actual):
    res.append(dict(id=i, desc=desc, expected=expected, actual=actual, status='Prošao' if ok else 'PAO'))
def feats(exp): return EXPERIMENTS[exp]['features']
def payload(exp, kind='buggy', **over):
    d = {'experiment': exp}
    for f in feats(exp): d[f] = ex[kind].get(f, 0)
    d.update(over); return d
def post(p): 
    r = c.post('/predict', json=p); return r.status_code, r.get_json()

# T01-03 stranice
for i,(u,n) in enumerate([('/','početna stranica'),('/results','stranica Rezultati eksperimenata'),('/cross_project','stranica Evaluacija na novom projektu')],1):
    r = c.get(u); rec(f'T{i:02d}', f'Otvaranje: {n}', 'HTTP 200', r.status_code==200, f'HTTP {r.status_code}')
# T04-06 predikcija po eksperimentu
for k,e in enumerate(['E1','E2','E3'],4):
    s,j = post(payload(e)); ok = s==200 and 0<=j['probability']<=100 and j['label'] in('BUGGY','CLEAN') and j['n_features']==len(feats(e))
    rec(f'T{k:02d}', f'Ručni unos, skup {e} ({len(feats(e))} metrika), primjer buggy klase', 'HTTP 200, vjerovatnoća 0-100%, oznaka BUGGY ili CLEAN', ok, f"HTTP {s}, {j.get('probability')}%, {j.get('label')}")
# T07 buggy > clean
sb,jb = post(payload('E3','buggy')); sc,jc = post(payload('E3','clean'))
rec('T07','Primjer buggy klase ima veću vjerovatnoću od primjera clean klase (E3)','buggy > clean', jb['probability']>jc['probability'], f"buggy {jb['probability']}%, clean {jc['probability']}%")
# T08 determinizam
s1,j1 = post(payload('E3')); s2,j2 = post(payload('E3'))
rec('T08','Isti ulaz daje isti izlaz (deterministički rezultat)','Identična vjerovatnoća', j1['probability']==j2['probability'], f"{j1['probability']}% i {j2['probability']}%")
# T09 malim slovom
s,j = post(payload('E3')|{'experiment':'e3'})
rec('T09','Naziv skupa metrika malim slovom ("e3")','HTTP 200, odabran model E3', s==200 and j['experiment']=='E3', f"HTTP {s}, model {j.get('experiment')}")
# T10 nepoznat
s,j = post(payload('E3')|{'experiment':'E9'})
rec('T10','Nepoznat naziv skupa metrika ("E9")','HTTP 400 s porukom o grešci, bez tihe zamjene modela', s==400 and j.get('error'), f"HTTP {s}, poruka: {j.get('message','')[:60]}...")
# T11 nedostaje
p = payload('E3'); del p['experiment']; s,j = post(p)
rec('T11','Zahtjev bez naziva skupa metrika','HTTP 400', s==400, f'HTTP {s}')
# T12 prazno polje
f0 = feats('E3')[0]; s,j = post(payload('E3')|{f0:''})
rec('T12','Prazno polje metrike','HTTP 400, polje navedeno u poruci', s==400 and j.get('missing_count')==1, f"HTTP {s}, nedostaje: {j.get('missing_count')}")
# T13 tekst
s,j = post(payload('E3')|{f0:'abc'})
rec('T13','Tekst umjesto broja u polju metrike','HTTP 400', s==400, f'HTTP {s}')
# T14-16 nan, inf, 1e999
for k,(v,n) in enumerate([('nan','NaN'),('inf','beskonačnost ("inf")'),('1e999','prevelik broj (1e999)')],14):
    s,j = post(payload('E3')|{f0:v}); rec(f'T{k}', f'Vrijednost {n} u polju metrike', 'HTTP 400, polje označeno kao nekonačno', s==400 and j.get('non_finite_count')==1, f"HTTP {s}, nekonačnih polja: {j.get('non_finite_count')}")
# T17 SHAP zbir
s,j = post(payload('E3')); e = j['explanation']
tot = e['base_value'] + sum(i['contribution'] for i in e['items']) + e['others']
rec('T17','SHAP objašnjenje: osnovna vrijednost + doprinosi = vjerovatnoća','Razlika manja od 0,5 procentnih bodova', abs(tot-j['probability'])<0.5, f"{tot:.1f}% naspram {j['probability']}%")
# CSV
def csv_post(df, exp, name='t.csv'):
    b = io.BytesIO(df.to_csv(index=False).encode())
    r = c.post('/predict_csv', data={'file':(b,name),'experiment':exp}, content_type='multipart/form-data'); return r.status_code, r.get_json()
rows=[]
for nm,kind in [('DataProcessor','buggy'),('ConfigManager','buggy'),('StringUtils','clean'),('UserDTO','clean'),('ReportBuilder','buggy')]:
    d={'name':nm}; d.update({f:ex[kind].get(f,0) for f in feats('E3')}); rows.append(d)
df3 = pd.DataFrame(rows)
s,j = csv_post(df3,'E3')
rec('T18','CSV s 5 klasa, skup E3','HTTP 200, 5 redova rezultata', s==200 and j['n_rows']==5, f"HTTP {s}, redova: {j.get('n_rows')}")
rec('T19','CSV: kolona "name" koristi se kao oznaka reda','Nazivi klasa u rezultatu', s==200 and [r['name'] for r in j['rows']]==[r['name'] for r in rows], ', '.join(r['name'] for r in j['rows'])[:60])
# T20 isti rezultat kao ručni unos
manual = post(payload('E3','buggy'))[1]['probability']
rec('T20','Predikcija iz CSV-a jednaka je ručnom unosu za iste vrijednosti','Ista vjerovatnoća', j['rows'][0]['probability']==manual, f"CSV {j['rows'][0]['probability']}%, ručno {manual}%")
# T21 redoslijed kolona
sh = df3[['name']+list(reversed(feats('E3')))]
s2,j2 = csv_post(sh,'E3')
rec('T21','Promijenjen redoslijed kolona u CSV-u','Isti rezultati', s2==200 and [r['probability'] for r in j2['rows']]==[r['probability'] for r in j['rows']], f'HTTP {s2}, rezultati identični: {[r["probability"] for r in j2["rows"]]==[r["probability"] for r in j["rows"]]}')
# T22 E3 csv na E1
s3,j3 = csv_post(df3,'E1'); rec('T22','CSV s dodatnim kolonama (E3 fajl, skup E1)','HTTP 200, višak kolona ignorisan', s3==200, f'HTTP {s3}')
# T23 nedostaju kolone
s4,j4 = csv_post(df3[['name']+feats('E1')],'E3'); rec('T23','CSV bez potrebnih kolona (E1 fajl, skup E3)','HTTP 400, broj kolona koje nedostaju', s4==400 and 'missing_cols' in j4, f"HTTP {s4}, nedostaje kolona: {len(j4.get('missing_cols',[]))}")
# T24 prazan
s5,j5 = csv_post(df3.iloc[0:0],'E3'); rec('T24','CSV samo sa zaglavljem (bez redova)','HTTP 400 s uputom', s5==400, f'HTTP {s5}')
# T25 NaN ćelija
bad = df3.copy(); bad.loc[2, feats('E3')[3]] = np.nan
s6,j6 = csv_post(bad,'E3'); rec('T25','CSV s praznom ćelijom','HTTP 400, naveden red i kolona', s6==400 and j6.get('bad_rows')==[3], f"HTTP {s6}, red: {j6.get('bad_rows')}")
# T26 tekst u ćeliji
bad = df3.copy().astype(object); bad.loc[1, feats('E3')[0]] = 'xyz'
s7,j7 = csv_post(bad,'E3'); rec('T26','CSV s tekstom u numeričkoj koloni','HTTP 400', s7==400, f'HTTP {s7}')
# T27 bez fajla
r = c.post('/predict_csv', data={'experiment':'E3'}); rec('T27','Zahtjev bez CSV fajla','HTTP 400', r.status_code==400, f'HTTP {r.status_code}')
# T28 nepoznat eksperiment CSV
s8,j8 = csv_post(df3,'E7'); rec('T28','CSV zahtjev s nepoznatim skupom ("E7")','HTTP 400', s8==400, f'HTTP {s8}')
# T29 predlošci
for k,(e,n) in enumerate([('E1',17),('E2',56),('E3',61)],29):
    r = c.get(f'/csv_template/{e}'); cols = r.data.decode().strip().split(',')
    rec(f'T{k}', f'Preuzimanje CSV predloška za {e}', f'HTTP 200, {n} kolona', r.status_code==200 and len(cols)==n, f'HTTP {r.status_code}, kolona: {len(cols)}')
r = c.get('/csv_template/E9'); rec('T32','Predložak za nepoznat skup ("E9")','HTTP 404', r.status_code==404, f'HTTP {r.status_code}')
# T33 ne-JSON
r = c.post('/predict', data='nije json', content_type='text/plain'); rec('T33','Zahtjev koji nije JSON','HTTP 400', r.status_code==400, f'HTTP {r.status_code}')
json.dump(res, open('qa_results.json','w', encoding='utf-8'), ensure_ascii=False, indent=1)

n_ok = sum(r['status'] == 'Prošao' for r in res)
print()
for r in res:
    print(f"{r['id']}  {r['status']:<7}  {r['desc']}  ->  {r['actual']}")
print()
print(f"Ukupno: {n_ok} / {len(res)} testova prošlo")
if n_ok != len(res):
    sys.exit(1)
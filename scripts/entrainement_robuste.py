"""
Entraînement robuste XAI-IDS : CIC-IDS2017 + CSE-CIC-IDS2018, sans les caractéristiques liées à l'environnement.

À lancer sur Google Colab (RAM élevée conseillée), après avoir monté Drive :
    !python scripts/entrainement_robuste.py \
        --cic2017 /content/drive/MyDrive/xai_ids/CIC-IDS2017/MachineLearningCVE \
        --cic2018 /content/drive/MyDrive/xai_ids/CSE-CIC-IDS2018 \
        --sortie  /content/drive/MyDrive/xai_ids/modeles_robustes

Ce que fait le script :
  1. Charge et nettoie les deux jeux (mêmes noms de colonnes, cible binaire BENIGN / attaque).
  2. Retire les caractéristiques qui dépendent du réseau de capture plutôt que de l'attaque
     (fenêtres TCP initiales, taille minimale de segment, tailles d'en-têtes).
  3. Évalue la généralisation croisée : entraîné sur 2017 -> testé sur 2018, et l'inverse,
     AVEC et SANS ces caractéristiques, pour mesurer le gain.
  4. Entraîne les modèles finaux sur le mélange des deux jeux et les sauvegarde au format de la plateforme
     (rf.joblib, iso.joblib, config_dashboard.json avec les statistiques de référence pour l'alerte
     « fichier hors domaine »).
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convertir_cic2018 import NOMS  # noqa: E402

# Caractéristiques qui reflètent surtout l'environnement de capture (OS, pile TCP, options d'en-tête)
ENVIRONNEMENT = ['Init_Win_bytes_forward', 'Init_Win_bytes_backward', 'min_seg_size_forward',
                 'Fwd Header Length', 'Bwd Header Length', 'Fwd Header Length.1']
# Identifiants et métadonnées : jamais utilisés pour apprendre
META = ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Timestamp', 'Protocol',
        'Label', 'jeu', 'y', 'fichier']


def charger(dossier, est_2018, max_par_fichier, graine=0):
    """Lit tous les CSV d'un dossier, échantillonne chaque fichier par morceaux, harmonise les colonnes."""
    blocs = []
    for f in sorted(Path(dossier).glob('*.csv')):
        morceaux, lus = [], 0
        for m in pd.read_csv(f, encoding='latin1', low_memory=False, chunksize=200_000):
            m.columns = m.columns.str.strip()
            if est_2018:
                m = m.rename(columns=NOMS)
            m = m[m['Label'].astype(str).str.strip() != 'Label']
            morceaux.append(m)
            lus += len(m)
        d = pd.concat(morceaux, ignore_index=True)
        if len(d) > max_par_fichier:
            d = d.sample(max_par_fichier, random_state=graine)
        d['Label'] = d['Label'].astype(str).str.strip().replace({'Benign': 'BENIGN'})
        d['fichier'] = f.name
        blocs.append(d)
        print(f'  {f.name} : {lus} flux lus, {len(d)} gardés')
    d = pd.concat(blocs, ignore_index=True)
    d['jeu'] = '2018' if est_2018 else '2017'
    d['y'] = (d['Label'] != 'BENIGN').astype(int)
    return d


def nettoyer(d, cols):
    X = d[cols].apply(pd.to_numeric, errors='coerce')
    ok = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    d = d[ok].copy()
    d[cols] = X[ok].astype(float)
    return d.drop_duplicates(subset=cols + ['y'])


def scores(y, p):
    pred = (p >= 0.5).astype(int)
    return dict(rappel=recall_score(y, pred, zero_division=0), precision=precision_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                fausses_alertes=float(((pred == 1) & (y == 0)).sum() / max((y == 0).sum(), 1)))


PROFONDEUR = None  # réglée par --profondeur (None = arbres complets)


def rf(n_arbres=100):
    return RandomForestClassifier(n_estimators=n_arbres, max_depth=PROFONDEUR, min_samples_leaf=1, n_jobs=-1,
                                  random_state=0, class_weight='balanced_subsample')


def rappel_par_attaque(t, p, seuil=0.5):
    """Rappel par étiquette d'origine (BENIGN = taux de bien classés normaux) et probabilité médiane."""
    lignes = []
    for lab, g in t.assign(p=p).groupby('Label'):
        bien = (g.p < seuil).mean() if lab == 'BENIGN' else (g.p >= seuil).mean()
        lignes.append(dict(etiquette=lab, n=len(g), bien_classes=round(float(bien), 4),
                           p_mediane=round(float(g.p.median()), 3)))
    return pd.DataFrame(lignes).sort_values('bien_classes')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cic2017', required=True, help='dossier des CSV CIC-IDS2017')
    ap.add_argument('--cic2018', required=True, help='dossier des CSV CSE-CIC-IDS2018 (ML)')
    ap.add_argument('--sortie', required=True)
    ap.add_argument('--max-par-fichier', type=int, default=150_000)
    ap.add_argument('--toutes-caracteristiques', action='store_true',
                    help="garder aussi les caractéristiques d'environnement (Init_Win_bytes…) dans le modèle final")
    ap.add_argument('--profondeur', type=int, default=0, help='profondeur max des arbres (0 = illimitée)')
    ap.add_argument('--exclure', default='',
                    help="fichier 2018 dont le nom contient ce texte : mis de côté et utilisé comme test « jamais vu »")
    a = ap.parse_args()
    global PROFONDEUR
    PROFONDEUR = a.profondeur or None
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    print('Chargement CIC-IDS2017 …')
    d17 = charger(a.cic2017, False, a.max_par_fichier)
    print('Chargement CSE-CIC-IDS2018 …')
    d18 = charger(a.cic2018, True, a.max_par_fichier)

    communes = [c for c in d17.columns if c in d18.columns and c not in META]
    constantes = [c for c in communes if pd.to_numeric(d17[c], errors='coerce').nunique() <= 1]
    toutes = [c for c in communes if c not in constantes]
    robustes = [c for c in toutes if c not in ENVIRONNEMENT]
    d17, d18 = nettoyer(d17, toutes), nettoyer(d18, toutes)
    jamais_vu = d18[d18['fichier'].str.contains(a.exclure, regex=False)] if a.exclure else d18.iloc[:0]
    d18 = d18.drop(jamais_vu.index)
    if d18.empty:
        sys.exit("Il ne reste aucun flux 2018 pour l'entraînement : téléchargez au moins un autre jour que celui exclu.")
    if len(jamais_vu):
        print(f'Jour mis de côté (jamais vu à l\'entraînement) : {jamais_vu.fichier.iloc[0]} '
              f'({len(jamais_vu)} flux, étiquettes : {dict(jamais_vu.Label.value_counts())})')
    print(f'\n{len(toutes)} caractéristiques communes, dont {len(toutes) - len(robustes)} liées à '
          f'l\'environnement retirées -> {len(robustes)} robustes')
    print(f'2017 : {len(d17)} flux ({d17.y.mean():.1%} attaques) · 2018 : {len(d18)} flux ({d18.y.mean():.1%} attaques)')

    # ---------------- 1. généralisation croisée, avec et sans les caractéristiques d'environnement
    lignes = []
    for nom, cols in [('toutes', toutes), ('robustes', robustes)]:
        for src, dst, ds, dd in [('2017', '2018', d17, d18), ('2018', '2017', d18, d17)]:
            m = rf(60).fit(ds[cols], ds.y)
            lignes.append(dict(caracteristiques=nom, entraine_sur=src, teste_sur=dst,
                               **scores(dd.y.to_numpy(), m.predict_proba(dd[cols])[:, 1])))
            print(f'  [{nom}] {src} -> {dst} : {lignes[-1]}')
    croise = pd.DataFrame(lignes)
    croise.to_csv(sortie / 'resultats_generalisation_croisee.csv', index=False)

    # ---------------- 2. modèle final sur le mélange, évalué sur une partie réservée de CHAQUE jeu
    tout = pd.concat([d17, d18], ignore_index=True)
    app, test = train_test_split(tout, test_size=0.2, stratify=tout['jeu'] + tout['y'].astype(str), random_state=0)
    if a.toutes_caracteristiques:
        robustes = toutes
        print('Modèle final : TOUTES les caractéristiques (environnement inclus)')
    final = rf(100).fit(app[robustes], app.y)
    res = []
    for jeu in ['2017', '2018']:
        t = test[test.jeu == jeu]
        res.append(dict(teste_sur=jeu, **scores(t.y.to_numpy(), final.predict_proba(t[robustes])[:, 1])))
        print(f'  modèle mélangé -> test {jeu} : {res[-1]}')
        detail = rappel_par_attaque(t, final.predict_proba(t[robustes])[:, 1])
        detail.to_csv(sortie / f'rappel_par_attaque_{jeu}.csv', index=False)
        print(f'  détail par attaque (test {jeu}) :')
        print(detail.to_string(index=False))
    if len(jamais_vu):
        res.append(dict(teste_sur='jour jamais vu (2018)',
                        **scores(jamais_vu.y.to_numpy(), final.predict_proba(jamais_vu[robustes])[:, 1])))
        print(f'  modèle mélangé -> jour JAMAIS VU : {res[-1]}')
        demo = pd.concat([g.sample(min(len(g), 30), random_state=0) for _, g in jamais_vu.groupby('Label')])
        demo.drop(columns=['jeu', 'y', 'fichier']).sample(frac=1, random_state=1).to_csv(
            sortie / 'exemple_jamais_vu.csv', index=False)
    pd.DataFrame(res).to_csv(sortie / 'resultats_modele_melange.csv', index=False)

    # ---------------- 3. Isolation Forest sur le trafic normal des DEUX jeux
    normal = app[app.y == 0][robustes]
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1).fit(normal.sample(min(len(normal), 300_000),
                                                                                           random_state=0))
    seuil_if = float(np.percentile(-iso.score_samples(normal.sample(min(len(normal), 100_000), random_state=1)), 95))

    # ---------------- 4. sauvegarde au format de la plateforme (+ référence pour l'alerte hors domaine)
    ref = app[robustes].quantile([0.01, 0.99])
    joblib.dump(final, sortie / 'rf.joblib', compress=3)
    joblib.dump(iso, sortie / 'iso.joblib', compress=3)
    (sortie / 'config_dashboard.json').write_text(json.dumps({
        'cols': robustes, 'seuil_if': seuil_if,
        'reference': {c: [float(ref.loc[0.01, c]), float(ref.loc[0.99, c])] for c in robustes},
        'entrainement': 'CIC-IDS2017 + CSE-CIC-IDS2018, ' + ('toutes caractéristiques' if a.toutes_caracteristiques
                                                              else 'sans caractéristiques d\'environnement'),
        'retirees': [] if a.toutes_caracteristiques else [c for c in toutes if c in ENVIRONNEMENT]}, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'\nModèles et configuration écrits dans {sortie}. Copiez rf.joblib, iso.joblib et '
          'config_dashboard.json dans le dossier data/ du projet local.')


if __name__ == '__main__':
    main()

"""
Crée un PETIT fichier de test (~60 flux réels) tiré de CSE-CIC-IDS2018, donc hors CIC-IDS2017,
au format attendu par la plateforme XAI-IDS.

Seuls quelques morceaux de ~250 Ko sont téléchargés (≈ 5 Mo au total) depuis le dépôt public officiel
du jeu de données sur AWS, puis convertis (noms de colonnes 2018 -> 2017, « Benign » -> « BENIGN »).

Usage (racine du projet, venv activé) :
    python scripts/mini_cic2018.py
    python scripts/mini_cic2018.py --par-classe 10      (encore plus petit)
Résultat : data/exemple_cic2018_mini.csv  (visible dans la liste des exemples du dashboard)
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convertir_cic2018 import NOMS  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
BASE = ('https://cse-cic-ids2018.s3.ca-central-1.amazonaws.com/'
        'Processed%20Traffic%20Data%20for%20ML%20Algorithms/')
FICHIERS = ['Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv',   # force brute FTP et SSH
            'Friday-16-02-2018_TrafficForML_CICFlowMeter.csv']      # DoS Hulk et SlowHTTPTest


def morceaux(url, n=10, taille=256 * 1024):
    """Télécharge n morceaux répartis dans le fichier ; renvoie l'en-tête et les lignes complètes."""
    total = int(requests.head(url, timeout=30).headers['Content-Length'])
    lignes, en_tete = [], None
    for k in range(n):
        debut = int(k * (total - taille) / max(n - 1, 1))
        r = requests.get(url, headers={'Range': f'bytes={debut}-{debut + taille - 1}'}, timeout=120)
        r.raise_for_status()
        parts = r.content.decode('latin1').split('\n')
        if k == 0:
            en_tete = parts[0].strip()
        lignes += [l.strip() for l in parts[1:-1] if l.strip()]   # 1re et dernière lignes souvent coupées
        print(f'  morceau {k + 1}/{n} reçu')
    return en_tete, lignes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--par-classe', type=int, default=15, help='flux gardés par étiquette (défaut 15)')
    ap.add_argument('--morceaux', type=int, default=10, help='morceaux téléchargés par fichier (défaut 10)')
    ap.add_argument('--sortie', default=str(RACINE / 'data' / 'exemple_cic2018_mini.csv'))
    a = ap.parse_args()

    blocs = []
    for nom in FICHIERS:
        print(f'Téléchargement partiel de {nom} …')
        try:
            en_tete, lignes = morceaux(BASE + nom, a.morceaux)
        except Exception as ex:
            print(f'  impossible de joindre ce fichier ({ex}) : il est ignoré')
            continue
        d = pd.read_csv(io.StringIO(en_tete + '\n' + '\n'.join(lignes)), low_memory=False, on_bad_lines='skip')
        d.columns = d.columns.str.strip()
        blocs.append(d[d['Label'] != 'Label'])
    if not blocs:
        sys.exit('Aucun fichier téléchargé : vérifiez votre connexion Internet.')

    d = pd.concat(blocs, ignore_index=True).rename(columns=NOMS)
    d['Label'] = d['Label'].astype(str).str.strip().replace({'Benign': 'BENIGN'})
    cols = json.loads((RACINE / 'data' / 'config_dashboard.json').read_text(encoding='utf-8'))['cols']
    manquantes = [c for c in cols if c not in d.columns]
    if manquantes:
        sys.exit(f'Caractéristiques manquantes après conversion : {manquantes}')
    num = d[cols].apply(pd.to_numeric, errors='coerce')
    d = d[np.isfinite(num.to_numpy(dtype=float)).all(axis=1)].drop_duplicates(subset=cols)

    ech = pd.concat([g.sample(min(len(g), a.par_classe), random_state=0) for _, g in d.groupby('Label')])
    ech = ech.sample(frac=1, random_state=1).reset_index(drop=True)
    ech.to_csv(a.sortie, index=False)
    print(f'\n{len(ech)} flux réels (CSE-CIC-IDS2018) écrits dans {a.sortie}')
    print(ech['Label'].value_counts().to_string())


if __name__ == '__main__':
    main()

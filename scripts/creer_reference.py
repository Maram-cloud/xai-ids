"""
Ajoute à data/config_dashboard.json la « référence » utilisée par l'alerte « fichier hors domaine » :
l'intervalle [1 %, 99 %] de chaque caractéristique sur des flux connus du modèle.

Par défaut, la référence est calculée sur les fichiers d'exemple réels CIC-IDS2017 de data/
(exemple_*.csv, sauf ceux issus de CSE-CIC-IDS2018). Le script entrainement_robuste.py la calcule
lui-même, sur toutes les données d'entraînement : inutile de lancer celui-ci après.

Usage (racine du projet) :  python scripts/creer_reference.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / 'data'
cfg_path = DATA / 'config_dashboard.json'
cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
fichiers = [f for f in sorted(DATA.glob('exemple_*.csv')) if 'cic2018' not in f.name and 'test_mixte' not in f.name]
if not fichiers:
    raise SystemExit('Aucun fichier exemple_*.csv CIC-IDS2017 trouvé dans data/.')
d = pd.concat([pd.read_csv(f, encoding='latin1', low_memory=False) for f in fichiers], ignore_index=True)
d.columns = d.columns.str.strip()
X = d[cfg['cols']].apply(pd.to_numeric, errors='coerce')
X = X[np.isfinite(X.to_numpy(dtype=float)).all(axis=1)]
q = X.quantile([0.01, 0.99])
cfg['reference'] = {c: [float(q.loc[0.01, c]), float(q.loc[0.99, c])] for c in cfg['cols']}
cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding='utf-8')
print(f'Référence calculée sur {len(X)} flux ({", ".join(f.name for f in fichiers)}) et ajoutée à {cfg_path.name}')

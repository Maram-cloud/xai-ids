"""
Lance la v3 (SHAP + Qwen) en local avec Ollama, sans GPU ni Colab.

Prerequis :
  - Ollama installe et le modele telecharge : ollama pull qwen2.5:3b
  - data/demo_local.parquet et data/demo_local.npz (exportes depuis Colab)
Usage (depuis la racine du projet, venv active) :
  python scripts/run_v3_local.py
"""
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from xai_ids import v3 as T

DATA = Path(__file__).resolve().parent.parent / 'data'
MODELE = 'qwen2.5:3b'
URL = 'http://localhost:11434/api/chat'


def expliquer_ollama(prompt, max_new_tokens=260):
    """Meme role que expliquer() dans Colab : greedy (temperature 0), 260 tokens max."""
    corps = json.dumps({'model': MODELE, 'stream': False,
                        'messages': [{'role': 'user', 'content': prompt}],
                        'options': {'temperature': 0, 'num_predict': max_new_tokens}}).encode()
    req = urllib.request.Request(URL, data=corps, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())['message']['content']


def main(expliquer=expliquer_ollama):
    lignes = pd.read_parquet(DATA / 'demo_local.parquet')
    d = np.load(DATA / 'demo_local.npz')
    cols = [str(c) for c in d['cols']]
    seuil_if = float(d['seuil_if'])

    out = []
    t0 = time.time()
    for k in range(len(lignes)):
        ligne = lignes.iloc[k]
        t1 = time.time()
        texte, v, n = T.expliquer_v3(expliquer, ligne, float(d['p'][k]), float(d['s'][k]),
                                     seuil_if, d['sv'][k], cols)
        out.append({'label': str(ligne['Label']), 'texte': texte, 'essais': int(n),
                    'chiffres_inventes': [str(x) for x in v['chiffres_inventes']],
                    'problemes_restants': v['problemes_restants']})
        print(f'[{k + 1}/{len(lignes)}] {ligne["Label"]:<28} essais {n} | {round(time.time() - t1)} s')

    print()
    print('chiffres_inventes :', round(np.mean([bool(o['chiffres_inventes']) for o in out]), 2))
    print('retries_moy       :', round(np.mean([o['essais'] for o in out]), 2))
    print('echec_final       :', round(np.mean([bool(o['problemes_restants']) for o in out]), 2))
    print('temps total       :', round(time.time() - t0), 's')

    (DATA / 'sorties_v3_local.json').write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                                encoding='utf-8')
    print('->', DATA / 'sorties_v3_local.json')
    for o in out[:2]:
        print('\n---', o['label'], '| essais :', o['essais']); print(o['texte'])
    return out


if __name__ == '__main__':
    main()
    
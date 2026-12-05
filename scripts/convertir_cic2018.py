"""
Convertit un fichier CSE-CIC-IDS2018 (CICFlowMeter, noms de colonnes abrégés) au format CIC-IDS2017
attendu par la plateforme XAI-IDS, et en tire un échantillon équilibré pour un test hors CIC-IDS2017.

Usage (racine du projet, venv activé) :
    python scripts/convertir_cic2018.py chemin/vers/Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv
    python scripts/convertir_cic2018.py fichier.csv --par-classe 50 --sortie data/exemple_cic2018.csv

Résultat par défaut : data/exemple_cic2018.csv (apparaît dans la liste des exemples du dashboard).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent

# Noms CSE-CIC-IDS2018  ->  noms CIC-IDS2017
NOMS = {
    'Dst Port': 'Destination Port', 'Tot Fwd Pkts': 'Total Fwd Packets', 'Tot Bwd Pkts': 'Total Backward Packets',
    'TotLen Fwd Pkts': 'Total Length of Fwd Packets', 'TotLen Bwd Pkts': 'Total Length of Bwd Packets',
    'Fwd Pkt Len Max': 'Fwd Packet Length Max', 'Fwd Pkt Len Min': 'Fwd Packet Length Min',
    'Fwd Pkt Len Mean': 'Fwd Packet Length Mean', 'Fwd Pkt Len Std': 'Fwd Packet Length Std',
    'Bwd Pkt Len Max': 'Bwd Packet Length Max', 'Bwd Pkt Len Min': 'Bwd Packet Length Min',
    'Bwd Pkt Len Mean': 'Bwd Packet Length Mean', 'Bwd Pkt Len Std': 'Bwd Packet Length Std',
    'Flow Byts/s': 'Flow Bytes/s', 'Flow Pkts/s': 'Flow Packets/s',
    'Fwd IAT Tot': 'Fwd IAT Total', 'Bwd IAT Tot': 'Bwd IAT Total',
    'Fwd Header Len': 'Fwd Header Length', 'Bwd Header Len': 'Bwd Header Length',
    'Fwd Pkts/s': 'Fwd Packets/s', 'Bwd Pkts/s': 'Bwd Packets/s',
    'Pkt Len Min': 'Min Packet Length', 'Pkt Len Max': 'Max Packet Length', 'Pkt Len Mean': 'Packet Length Mean',
    'Pkt Len Std': 'Packet Length Std', 'Pkt Len Var': 'Packet Length Variance',
    'FIN Flag Cnt': 'FIN Flag Count', 'SYN Flag Cnt': 'SYN Flag Count', 'RST Flag Cnt': 'RST Flag Count',
    'PSH Flag Cnt': 'PSH Flag Count', 'ACK Flag Cnt': 'ACK Flag Count', 'URG Flag Cnt': 'URG Flag Count',
    'CWE Flag Cnt': 'CWE Flag Count', 'ECE Flag Cnt': 'ECE Flag Count',
    'Pkt Size Avg': 'Average Packet Size', 'Fwd Seg Size Avg': 'Avg Fwd Segment Size',
    'Bwd Seg Size Avg': 'Avg Bwd Segment Size',
    'Fwd Byts/b Avg': 'Fwd Avg Bytes/Bulk', 'Fwd Pkts/b Avg': 'Fwd Avg Packets/Bulk', 'Fwd Blk Rate Avg': 'Fwd Avg Bulk Rate',
    'Bwd Byts/b Avg': 'Bwd Avg Bytes/Bulk', 'Bwd Pkts/b Avg': 'Bwd Avg Packets/Bulk', 'Bwd Blk Rate Avg': 'Bwd Avg Bulk Rate',
    'Subflow Fwd Pkts': 'Subflow Fwd Packets', 'Subflow Fwd Byts': 'Subflow Fwd Bytes',
    'Subflow Bwd Pkts': 'Subflow Bwd Packets', 'Subflow Bwd Byts': 'Subflow Bwd Bytes',
    'Init Fwd Win Byts': 'Init_Win_bytes_forward', 'Init Bwd Win Byts': 'Init_Win_bytes_backward',
    'Fwd Act Data Pkts': 'act_data_pkt_fwd', 'Fwd Seg Size Min': 'min_seg_size_forward',
    'Src IP': 'Source IP', 'Dst IP': 'Destination IP', 'Src Port': 'Source Port', 'Flow ID': 'Flow ID',
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fichier', help='CSV CSE-CIC-IDS2018 (un fichier par jour, format CICFlowMeter)')
    ap.add_argument('--par-classe', type=int, default=40, help='flux tirés par étiquette (défaut 40)')
    ap.add_argument('--sortie', default=str(RACINE / 'data' / 'exemple_cic2018.csv'))
    ap.add_argument('--lignes-max', type=int, default=None, help='lire seulement les N premières lignes (gros fichiers)')
    a = ap.parse_args()

    print(f'Lecture de {a.fichier} …')
    d = pd.read_csv(a.fichier, encoding='latin1', low_memory=False, nrows=a.lignes_max)
    d.columns = d.columns.str.strip()
    d = d[d['Label'] != 'Label']                     # certains fichiers 2018 répètent l'en-tête au milieu
    d = d.rename(columns=NOMS)
    d['Label'] = d['Label'].astype(str).str.strip().replace({'Benign': 'BENIGN'})

    # contrôle : toutes les caractéristiques attendues par le modèle sont-elles là ?
    cfg = json.loads((RACINE / 'data' / 'config_dashboard.json').read_text(encoding='utf-8'))
    manquantes = [c for c in cfg['cols'] if c not in d.columns]
    if manquantes:
        print(f'\nATTENTION : {len(manquantes)} caractéristique(s) toujours manquante(s) : {manquantes}')
        print('Ajoutez leur correspondance dans le dictionnaire NOMS du script.')
        sys.exit(1)

    num = d[cfg['cols']].apply(pd.to_numeric, errors='coerce')
    d = d[np.isfinite(num.to_numpy(dtype=float)).all(axis=1)]
    ech = pd.concat([g.sample(min(len(g), a.par_classe), random_state=0) for _, g in d.groupby('Label')])
    ech = ech.sample(frac=1, random_state=1).reset_index(drop=True)
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    ech.to_csv(a.sortie, index=False)
    print(f'\n{len(ech)} flux écrits dans {a.sortie}')
    print(ech['Label'].value_counts().to_string())


if __name__ == '__main__':
    main()

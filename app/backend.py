"""
Backend XAI-IDS : tout le calcul, sans interface.
  - chargement des modèles (RF, IF, SHAP)
  - lecture et nettoyage d'un CSV CICFlowMeter
  - prédiction RF + second avis IF + contexte v3 (confiance, cas limite)
  - valeurs SHAP d'un flux
  - explication Qwen v3 (prompt -> Qwen -> assemblage -> vérification -> régénération)
  - chat libre avec Qwen (questions de l'analyste)

Utilisé par app/dashboard.py (le front) et app/test_backend.py (page de test).
"""
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import shap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from xai_ids import v3 as T  # noqa: E402

DATA = ROOT / 'data'
OLLAMA_URL = 'http://127.0.0.1:11434'
MODELE = 'qwen2.5:3b'
SEUIL_RF = float(getattr(T, 'SEUIL', 0.5))
META = {'Source IP': '?', 'Source Port': 0, 'Destination IP': '?',
        'Destination Port': 0, 'Timestamp': '?', 'Protocol': 6}


# ---------------------------------------------------------------- Ollama
def ollama_statut(url=OLLAMA_URL, modele=MODELE):
    """(True, liste des modèles) si Ollama répond ET que le modèle est installé, sinon (False, raison)."""
    try:
        r = requests.get(f'{url.rstrip("/")}/api/tags', timeout=3)
        r.raise_for_status()
        modeles = [m.get('name', '') for m in r.json().get('models', [])]
    except Exception as ex:
        return False, f'Ollama ne répond pas sur {url} ({ex.__class__.__name__})'
    if modeles and not any(m.split(':')[0] == modele.split(':')[0] for m in modeles):
        return False, f'Modèle {modele} absent : lancez `ollama pull {modele}`'
    return True, modeles


def appeler_qwen(prompt, modele=MODELE, url=OLLAMA_URL, temperature=0.0, max_tokens=260):
    """Une génération (non streamée). temperature=0 -> décodage déterministe, comme la v3 sur Colab."""
    r = requests.post(f'{url.rstrip("/")}/api/generate', timeout=300, json={
        'model': modele, 'prompt': prompt, 'stream': False,
        'options': {'temperature': temperature, 'num_predict': max_tokens}})
    r.raise_for_status()
    rep = r.json()
    if 'response' not in rep:
        raise RuntimeError(f"Réponse Ollama sans champ 'response' : {rep}")
    return str(rep['response']).strip()


def discuter(messages, modele=MODELE, url=OLLAMA_URL, temperature=0.2, max_tokens=1200, relances=2):
    """
    Chat streamé (générateur de morceaux de texte) pour l'assistant.
    Si la réponse est coupée par la limite de longueur, Qwen est relancé pour terminer sa phrase.
    """
    messages, total = list(messages), ''
    try:
        for tour in range(relances + 1):
            coupee = False
            with requests.post(f'{url.rstrip("/")}/api/chat', stream=True, timeout=300, json={
                    'model': modele, 'messages': messages, 'stream': True,
                    'options': {'temperature': temperature, 'num_predict': max_tokens, 'num_ctx': 8192}}) as r:
                r.raise_for_status()
                for brut in r.iter_lines():
                    if brut:
                        m = json.loads(brut)
                        morceau = m.get('message', {}).get('content', '')
                        total += morceau
                        yield morceau
                        if m.get('done'):
                            coupee = m.get('done_reason') == 'length'
                            break
            if not coupee:
                return
            messages = messages + [{'role': 'assistant', 'content': total},
                                   {'role': 'user', 'content': "Termine ta réponse exactement là où tu t'es arrêté, "
                                                               "sans répéter ce qui précède."}]
    except Exception:
        yield "\n\nL'assistant est momentanément indisponible. Veuillez réessayer dans quelques instants."


# ---------------------------------------------------------------- modèles et données
def charger_modeles():
    cfg = json.loads((DATA / 'config_dashboard.json').read_text(encoding='utf-8'))
    rf = joblib.load(DATA / 'rf.joblib')
    iso = joblib.load(DATA / 'iso.joblib')
    return rf, iso, shap.TreeExplainer(rf), list(cfg['cols']), float(cfg['seuil_if'])


NOMS_2018 = {  # noms CSE-CIC-IDS2018 -> noms CIC-IDS2017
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


def lire_csv(fichier):
    if hasattr(fichier, 'seek'):
        fichier.seek(0)          # un fichier téléversé peut être relu à chaque rerun
    d = pd.read_csv(fichier, encoding='latin1', low_memory=False)
    d.columns = d.columns.str.strip()          # les CSV CIC-IDS2017 ont des espaces : " Flow Duration"
    d = d.rename(columns={k: v for k, v in NOMS_2018.items() if k in d.columns and v not in d.columns})
    if 'Label' in d.columns:
        d = d[d['Label'].astype(str).str.strip() != 'Label']      # en-tête répété (fichiers 2018)
        d['Label'] = d['Label'].astype(str).str.strip().str.replace('[^ -~]', '-', regex=True)
        d.loc[d['Label'].str.lower().isin(['benign', 'normal']), 'Label'] = 'BENIGN'
    return d


def analyser(d, rf, iso, cols, seuil_if):
    """Renvoie (DataFrame avec les résultats, message). Lève ValueError si le fichier est incompatible."""
    manquantes = [c for c in cols if c not in d.columns]
    if manquantes:
        raise ValueError(f'{len(manquantes)} colonne(s) manquante(s), ex. : {manquantes[:5]}')
    d = d.copy()
    for c, defaut in META.items():
        if c not in d.columns:
            d[c] = defaut
    X = d[cols].apply(pd.to_numeric, errors='coerce').astype(float)
    ok = np.isfinite(X.to_numpy()).all(axis=1)
    d, X = d[ok].reset_index(drop=True), X[ok].reset_index(drop=True)
    if d.empty:
        raise ValueError('aucun flux exploitable (valeurs manquantes ou infinies partout)')
    d[cols] = X

    d['proba'] = rf.predict_proba(X)[:, 1]
    # Score IF = -score_samples : plus il est GRAND, plus le flux est anormal.
    # C'est l'échelle du seuil (95e percentile du trafic normal, ~0.545).
    # decision_function() est une autre échelle (signe inversé, centrée sur 0) : ne pas l'utiliser ici.
    d['score_if'] = -iso.score_samples(X)
    ctx = [T.contexte(p, s, seuil_if) for p, s in zip(d['proba'], d['score_if'])]
    d['verdict'] = [c['verdict'] for c in ctx]
    d['IF'] = [c['flag'] for c in ctx]
    d['accord RF/IF'] = ['oui' if c['accord'] else 'non' for c in ctx]
    d['confiance'] = [c['niveau'] for c in ctx]
    d['limite'] = [bool(c['limite']) for c in ctx]
    ignores = int((~ok).sum())
    return d, (f'{ignores} flux ignoré(s) (valeurs manquantes ou infinies)' if ignores else '')


def calcul_shap(explainer, x):
    """Valeurs SHAP de la classe Attack pour UNE ligne (DataFrame 1 x n)."""
    v = explainer.shap_values(x, check_additivity=False)
    if isinstance(v, list):
        v = v[-1]
    v = np.asarray(v)
    if v.ndim == 3:
        v = v[:, :, -1]
    if v.ndim == 2:
        v = v[0]
    return v


def valeur_base(explainer):
    ev = np.ravel(explainer.expected_value)
    return float(ev[-1])


# ---------------------------------------------------------------- explication v3
def expliquer_flux(ligne, sv, cols, seuil_if, k=5, modele=MODELE, url=OLLAMA_URL, essais_max=3):
    """
    Pipeline v3 complet pour un flux :
    prompt v3 -> Qwen -> assemblage (parties 1 et 3 écrites par le code) -> vérification,
    régénération jusqu'à 2 fois si un contrôle échoue.
    """
    proba, score_if = float(ligne['proba']), float(ligne['score_if'])
    prompt = T.construire_prompt_v3(ligne, proba, score_if, seuil_if, sv, cols, k=k)
    debut = time.time()
    for essai in range(essais_max):
        brut = appeler_qwen(prompt, modele, url, temperature=0.0 if essai == 0 else 0.3)
        texte = T.assembler(brut, proba, score_if, seuil_if)
        verification = T.verifier_v3(texte, prompt, proba, score_if, seuil_if)
        problemes = list(T.problemes(verification))
        if not problemes:
            break
    return {'texte': texte, 'brut': brut, 'prompt': prompt, 'verification': verification,
            'problemes': problemes, 'essais': essai + 1, 'duree': time.time() - debut}


# ---------------------------------------------------------------- explication de l'anomalie (Isolation Forest)
def creer_explainer_if(iso):
    return shap.TreeExplainer(iso)


def calcul_shap_if(explainer_if, x):
    """
    Contributions de chaque feature à l'anomalie IF pour UNE ligne.
    SHAP explique la profondeur moyenne d'isolation (plus elle est courte, plus le flux est anormal).
    On inverse le signe : valeur POSITIVE = pousse vers « anomalie ».
    """
    v = np.asarray(explainer_if.shap_values(x, check_additivity=False))
    return -(v[0] if v.ndim == 2 else v)


# ---------------------------------------------------------------- explication rédigée (reformulation en langage naturel)
GLOSSAIRE = {
    'Flow Duration': 'la durée de la connexion',
    'Total Fwd Packets': "le nombre de paquets envoyés par la source",
    'Total Backward Packets': 'le nombre de paquets renvoyés par la destination',
    'Total Length of Fwd Packets': 'le volume de données envoyé par la source',
    'Total Length of Bwd Packets': 'le volume de données renvoyé par la destination',
    'Fwd Packet Length Max': 'la taille du plus gros paquet envoyé par la source',
    'Fwd Packet Length Min': 'la taille du plus petit paquet envoyé par la source',
    'Fwd Packet Length Mean': 'la taille moyenne des paquets envoyés par la source',
    'Fwd Packet Length Std': 'la variabilité de la taille des paquets envoyés par la source',
    'Bwd Packet Length Max': 'la taille du plus gros paquet renvoyé par la destination',
    'Bwd Packet Length Min': 'la taille du plus petit paquet renvoyé par la destination',
    'Bwd Packet Length Mean': 'la taille moyenne des paquets renvoyés par la destination',
    'Bwd Packet Length Std': 'la variabilité de la taille des réponses',
    'Flow Bytes/s': 'le débit de données de la connexion',
    'Flow Packets/s': 'le rythme des paquets dans la connexion',
    'Flow IAT Mean': "l'intervalle moyen entre deux paquets",
    'Flow IAT Std': "l'irrégularité des intervalles entre paquets",
    'Flow IAT Max': "la plus longue pause entre deux paquets",
    'Flow IAT Min': "le plus court intervalle entre deux paquets",
    'Fwd IAT Total': "le temps total entre les paquets envoyés par la source",
    'Fwd IAT Mean': "l'intervalle moyen entre les paquets envoyés par la source",
    'Fwd IAT Std': "l'irrégularité du rythme d'envoi de la source",
    'Fwd IAT Max': "la plus longue pause côté source",
    'Fwd IAT Min': "le plus court intervalle côté source",
    'Bwd IAT Total': "le temps total entre les réponses de la destination",
    'Bwd IAT Mean': "l'intervalle moyen entre les réponses",
    'Bwd IAT Max': "la plus longue pause côté destination",
    'Fwd PSH Flags': 'les paquets marqués « à transmettre immédiatement » côté source',
    'Fwd Header Length': "la taille cumulée des en-têtes envoyés par la source",
    'Bwd Header Length': "la taille cumulée des en-têtes renvoyés par la destination",
    'Fwd Packets/s': "le rythme d'envoi de la source",
    'Bwd Packets/s': 'le rythme de réponse de la destination',
    'Min Packet Length': 'la taille du plus petit paquet',
    'Max Packet Length': 'la taille du plus gros paquet',
    'Packet Length Mean': 'la taille moyenne des paquets',
    'Packet Length Std': 'la variabilité de la taille des paquets',
    'Packet Length Variance': 'la variabilité de la taille des paquets',
    'FIN Flag Count': 'la présence de paquets de fermeture de connexion',
    'SYN Flag Count': "la présence de demandes d'ouverture de connexion",
    'RST Flag Count': 'la présence de réinitialisations de connexion',
    'PSH Flag Count': 'la présence de paquets à transmettre immédiatement',
    'ACK Flag Count': "la présence d'accusés de réception",
    'URG Flag Count': 'la présence de paquets urgents',
    'Down/Up Ratio': 'le rapport entre données reçues et envoyées',
    'Average Packet Size': 'la taille moyenne des paquets',
    'Avg Fwd Segment Size': 'la taille moyenne des segments envoyés par la source',
    'Avg Bwd Segment Size': 'la taille moyenne des segments renvoyés',
    'Subflow Fwd Packets': 'le nombre de paquets envoyés dans le sous-flux',
    'Subflow Fwd Bytes': 'le volume envoyé dans le sous-flux',
    'Subflow Bwd Packets': 'le nombre de paquets renvoyés dans le sous-flux',
    'Subflow Bwd Bytes': 'le volume renvoyé dans le sous-flux',
    'Init_Win_bytes_forward': 'la fenêtre TCP initiale annoncée par la source',
    'Init_Win_bytes_backward': 'la fenêtre TCP initiale annoncée par la destination',
    'act_data_pkt_fwd': 'le nombre de paquets de données utiles envoyés par la source',
    'min_seg_size_forward': 'la taille minimale des segments envoyés par la source',
    'Active Mean': "la durée moyenne des périodes d'activité",
    'Idle Mean': "la durée moyenne des périodes d'inactivité",
    'Idle Max': "la plus longue période d'inactivité",
}
SERVICES = {20: 'FTP', 21: 'FTP', 22: 'SSH', 23: 'Telnet', 25: 'SMTP', 53: 'DNS', 80: 'web (HTTP)',
            110: 'POP3', 135: 'RPC Windows', 139: 'NetBIOS', 143: 'IMAP', 443: 'web sécurisé (HTTPS)',
            445: 'partage de fichiers SMB', 3306: 'MySQL', 3389: 'bureau à distance (RDP)', 8080: 'web (HTTP)'}


def nom_clair(feature):
    return GLOSSAIRE.get(feature, feature)


def _liste(xs):
    xs = list(dict.fromkeys(xs))
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' et ' + xs[-1] if xs else ''


def faits_redaction(ligne, sv_rf, sv_if, cols, k=3):
    """Faits du flux traduits en mots (aucun chiffre, aucun nom de variable)."""
    attaque = ligne['verdict'] == 'Attack'
    ordre = np.argsort(-np.abs(sv_rf))[:8]
    vers_att = [nom_clair(cols[j]) for j in ordre if sv_rf[j] > 0][:k]
    vers_norm = [nom_clair(cols[j]) for j in ordre if sv_rf[j] < 0][:k]
    inhabituel = [nom_clair(cols[j]) for j in np.argsort(-sv_if)[:k] if sv_if[j] > 0]
    anomalie = ligne['IF'] == 'oui'
    certitude = {'haut': 'forte', 'moyen': 'moyenne', 'bas': 'faible'}[ligne['confiance']]
    try:
        service = SERVICES.get(int(ligne['Destination Port']), '')
    except (TypeError, ValueError):
        service = ''
    f = [f"- Décision du modèle principal : ce flux est classé comme "
         f"{'UNE ATTAQUE PROBABLE' if attaque else 'DU TRAFIC NORMAL'}.",
         f"- Certitude de cette décision : {certitude}."]
    if ligne['limite']:
        f.append("- C'est un cas limite : la décision est fragile et demande une vérification humaine.")
    if vers_att:
        f.append(f"- Éléments du flux qui orientent vers une attaque : {_liste(vers_att)}.")
    if vers_norm:
        f.append(f"- Éléments du flux qui orientent vers un trafic normal : {_liste(vers_norm)}.")
    accord = (anomalie == attaque)
    f.append(f"- Second avis (détecteur d'anomalies, entraîné uniquement sur du trafic normal) : le flux "
             f"{'paraît INHABITUEL' if anomalie else 'ne paraît PAS inhabituel'}, ce qui "
             f"{'confirme' if accord else 'nuance'} la décision du modèle principal.")
    if anomalie and inhabituel:
        f.append(f"- Ce qui le rend inhabituel : {_liste(inhabituel)}.")
    if service:
        f.append(f"- Service visé : {service}.")
    return '\n'.join(f)


def prompt_redaction(faits):
    return ("Tu es analyste SOC senior. Explique à un collègue, en français, ce qu'un système de détection a "
            "conclu sur un flux réseau et pourquoi.\n\n"
            "FAITS (tu ne dois rien ajouter d'autre) :\n" + faits + "\n\n"
            "CONSIGNES :\n"
            "- Écris un seul paragraphe de 4 à 6 phrases, clair et pédagogique.\n"
            "- N'écris AUCUN chiffre, aucun pourcentage, aucune adresse et aucun nom technique de variable : "
            "reformule avec des mots simples.\n"
            "- Explique le raisonnement : ce que le flux semble faire, pourquoi le modèle a tranché ainsi, et ce "
            "qu'en pense le second avis.\n"
            "- Ne cite aucun type d'attaque précis et n'invente rien qui ne soit pas dans les faits.\n"
            "- Termine par une recommandation concrète pour l'analyste.\n\n"
            "Explication :")


def controler_redaction(texte, ligne, cols):
    """Contrôles automatiques de l'explication rédigée. Renvoie la liste des problèmes."""
    t, pb = texte.lower(), []
    n = len(texte.split())
    if not 45 <= n <= 190:
        pb.append(f'longueur {n} mots')
    if re.search(r'\d', texte):
        pb.append('contient des chiffres')
    noms = [c for c in cols if c.lower() in t] + re.findall(r'\b\w+_\w+\b', texte)
    if noms:
        pb.append(f'noms techniques : {noms[:3]}')
    if ligne['verdict'] == 'Attack':
        if not re.search(r'attaqu|malveill|suspect|hostile', t):
            pb.append("ne dit pas que c'est une attaque")
    elif not re.search(r'normal|légitime|bénin|sans danger|habituel', t):
        pb.append('ne dit pas que le trafic est normal')
    if not re.search(r'anomal|inhabituel|second avis|détecteur', t):
        pb.append("n'évoque pas le second avis")
    if ligne['limite'] and not re.search(r'vérifi|contrôl|examin|analyse manuelle|humain', t):
        pb.append('ne recommande pas de vérification')
    return pb


def rediger_explication(ligne, sv_rf, sv_if, cols, modele=MODELE, url=OLLAMA_URL, essais_max=3):
    """Explication en langage naturel, contrôlée et régénérée si besoin."""
    prompt = prompt_redaction(faits_redaction(ligne, sv_rf, sv_if, cols))
    debut, meilleur = time.time(), None
    for essai in range(essais_max):
        texte = appeler_qwen(prompt, modele, url, temperature=0.2 if essai == 0 else 0.5, max_tokens=380)
        texte = re.sub(r'^\s*(explication\s*:)\s*', '', texte, flags=re.I).strip()
        pb = controler_redaction(texte, ligne, cols)
        if meilleur is None or len(pb) < len(meilleur[1]):
            meilleur = (texte, pb)
        if not pb:
            break
    return {'texte': meilleur[0], 'problemes': meilleur[1], 'essais': essai + 1,
            'duree': time.time() - debut, 'prompt': prompt}


# ---------------------------------------------------------------- alerte « fichier hors domaine »
def charger_reference():
    """Intervalles [1 %, 99 %] de chaque caractéristique dans les données d'entraînement (si disponibles)."""
    try:
        cfg = json.loads((DATA / 'config_dashboard.json').read_text(encoding='utf-8'))
        return cfg.get('reference') or None
    except Exception:
        return None


def hors_domaine(d, ref, part_max=0.2):
    """
    Pour chaque flux, part des caractéristiques qui sortent de l'intervalle habituel de l'entraînement.
    Un flux est « hors domaine » si plus de part_max (20 %) de ses caractéristiques en sortent.
    Renvoie (taux de flux hors domaine dans le fichier, série booléenne par flux).
    """
    cols = [c for c, (lo, hi) in ref.items() if c in d.columns and hi > lo]   # ignore les colonnes quasi constantes
    if not cols:
        return 0.0, pd.Series(False, index=d.index)
    X = d[cols].to_numpy(dtype=float)
    lo = np.array([ref[c][0] for c in cols])
    hi = np.array([ref[c][1] for c in cols])
    dehors = ((X < lo) | (X > hi)).mean(axis=1) > part_max
    serie = pd.Series(dehors, index=d.index)
    return float(serie.mean()), serie

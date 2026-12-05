"""
src/xai_ids/v3.py
Prompt v3 : le code ecrit les parties factuelles (1 Verdict, 3 Confiance),
Qwen ne redige que l'interpretation (2 Facteurs cles, 4 Action conseillee).
Reutilise PROTOS/GLOSSAIRE (prompt.py) et verifier (verify.py) sans les modifier.
"""
import re
import numpy as np
from . import prompt as P, verify as V

SEUIL = 0.5                  # seuil de decision du RF
NIVEAUX = ['bas', 'moyen', 'haut']
D_HAUT, D_MOYEN = 0.3, 0.15  # distance a 0.5 (a calibrer sur les donnees)
PHRASE_LIMITE = 'Flux limite, vérification humaine recommandée.'


def fmt(x):
    """Nombre lisible, jamais en notation scientifique (2464950 et pas 2.46495e+06)."""
    x = float(x)
    if x == int(x):
        return str(int(x))
    return f'{x:.3f}'.rstrip('0').rstrip('.')


def contexte(proba, s_if, seuil_if):
    """Calculs deterministes, hors LLM."""
    verdict = 'Attack' if proba >= SEUIL else 'Normal'
    flag = 'oui' if s_if > seuil_if else 'non'
    accord = (verdict == 'Attack') == (flag == 'oui')
    dist = abs(proba - SEUIL)
    i = 2 if dist >= D_HAUT else 1 if dist >= D_MOYEN else 0
    if not accord:                      # l'IF est faible seul : il baisse d'un cran, pas plus
        i = max(0, i - 1)
    return {'verdict': verdict, 'flag': flag, 'accord': accord, 'niveau': NIVEAUX[i],
            'limite': dist < D_HAUT}    # jamais "haut" et "limite" en meme temps


def parties_code(proba, s_if, seuil_if):
    """Parties 1 et 3, ecrites par le code."""
    c = contexte(proba, s_if, seuil_if)
    p1 = f"1) Verdict : {c['verdict']} (probabilité d'attaque {proba:.3f}, seuil 0.500)."
    p3 = f"3) Niveau de confiance : {c['niveau']}. Isolation Forest : anomalie = {c['flag']}."
    if not c['accord']:
        p3 += " Le Random Forest et l'Isolation Forest ne sont pas d'accord."
    return p1, p3, c


def construire_prompt_v3(ligne, proba, s_if, seuil_if, sv_row, cols, k=5):
    c = contexte(proba, s_if, seuil_if)
    proto = P.PROTOS.get(int(ligne['Protocol']), str(int(ligne['Protocol'])))
    src = str(ligne['Source IP']) + ':' + str(int(ligne['Source Port']))
    dst = str(ligne['Destination IP']) + ':' + str(int(ligne['Destination Port']))
    valeurs = ligne[cols].to_numpy(dtype=float)
    lignes = []
    for j in np.argsort(-np.abs(sv_row))[:k]:
        desc = P.GLOSSAIRE.get(cols[j], 'caractéristique du flux')
        sens = 'Attack' if sv_row[j] > 0 else 'Normal'
        lignes.append('- ' + cols[j] + ' (' + desc + ') : valeur ' + fmt(valeurs[j])
                      + ', contribution ' + format(sv_row[j], '+.3f') + ', pousse vers ' + sens)
    bloc = '\n'.join(lignes)
    return f'''Tu es un analyste SOC. Un détecteur d'intrusion (Random Forest) a analysé un flux réseau.
Explique sa décision à un analyste, en français, en langage clair.

DÉCISION (déjà rédigée par le système, ne la répète pas)
- Classe prédite : {c['verdict']}, probabilité d'attaque {proba:.3f}
- Isolation Forest : anomalie = {c['flag']}

CONTEXTE DU FLUX
- Source : {src} -> Destination : {dst}
- Protocole : {proto}
- Horodatage : {ligne['Timestamp']}

FACTEURS LES PLUS INFLUENTS (contribution positive = pousse vers Attack, négative = pousse vers Normal)
{bloc}

ÉCRIS SEULEMENT CES DEUX PARTIES (remplace chaque <...>, sans écrire les chevrons)
2) Facteurs clés : <une phrase courte pour chacun des 3 facteurs les plus influents : ce qu'il mesure, sa valeur, son sens>
4) Action conseillée : <une action concrète pour l'analyste>

CONSIGNES
- N'écris pas de partie 1 ni de partie 3.
- Reformule dans tes propres mots : ne recopie pas les lignes de la liste des facteurs.
- Utilise uniquement les valeurs ci-dessus ; recopie chaque nombre exactement, sans l'arrondir ni en inventer.
- Le signe de la contribution décrit l'influence du facteur, pas la valeur de la variable.
- Ces 5 facteurs ne représentent qu'une partie de la décision du modèle : formule avec prudence.
- Maximum 90 mots.'''


def extraire(texte):
    """Recupere les parties 2 et 4 ecrites par Qwen (None si absentes)."""
    p2 = re.search(r'2\)\s*Facteurs.*?(?=\n\s*[34]\)|\Z)', texte, re.S | re.I)
    p4 = re.search(r'4\)\s*Action.*', texte, re.S | re.I)
    return (p2.group(0).strip() if p2 else None), (p4.group(0).strip() if p4 else None)


def assembler(texte_llm, proba, s_if, seuil_if):
    """Texte final = partie 1 (code) + 2 (Qwen) + 3 (code) + 4 (Qwen [+ phrase limite])."""
    p1, p3, c = parties_code(proba, s_if, seuil_if)
    p2, p4 = extraire(texte_llm)
    if p2 is None or p4 is None:
        return None
    p4 = p4.replace(PHRASE_LIMITE, '').strip()
    if c['limite']:
        p4 += ' ' + PHRASE_LIMITE
    return '\n'.join([p1, p2, p3, p4])


def verifier_v3(texte, prompt, proba, s_if, seuil_if):
    """verifier() existant + 2 controles sur ce que le code a calcule."""
    p1, p3, c = parties_code(proba, s_if, seuil_if)
    v = dict(V.verifier(texte, prompt + '\n' + p1 + '\n' + p3))
    v['niveau_ok'] = p3 in texte
    v['limite_ok'] = (not c['limite']) or (PHRASE_LIMITE in texte)
    return v


def problemes(v):
    pb = []
    if not v['4_parties']:
        pb.append("les parties 2) Facteurs clés et 4) Action conseillée doivent être présentes")
    if not v['mots_ok']:
        pb.append("la réponse est trop longue")
    if v['chiffres_inventes']:
        pb.append("ces nombres ne sont pas dans les données : " + str(v['chiffres_inventes']))
    if v['contradiction_IF']:
        pb.append("contradiction avec l'avis de l'Isolation Forest")
    if v['recopie'] >= 3:
        pb.append("tu recopies des lignes du prompt : reformule")
    if not v['IF_mentionnee'] or v['IF_incoherente']:
        pb.append("ne parle pas de l'Isolation Forest dans tes parties")
    return pb


def expliquer_v3(expliquer, ligne, proba, s_if, seuil_if, sv_row, cols, max_retry=2):
    """expliquer(prompt) -> texte (ta fonction Qwen). Retourne (texte_final, v, nb_retries)."""
    prompt = construire_prompt_v3(ligne, proba, s_if, seuil_if, sv_row, cols)
    corr = ''
    for essai in range(max_retry + 1):
        brut = expliquer(prompt + corr)
        texte = assembler(brut, proba, s_if, seuil_if)
        if texte is None:
            texte = brut
            v = verifier_v3(texte, prompt, proba, s_if, seuil_if)
            pb = ["écris exactement deux parties : « 2) Facteurs clés : » et « 4) Action conseillée : »"]
        else:
            v = verifier_v3(texte, prompt, proba, s_if, seuil_if)
            pb = problemes(v)
        if not pb:
            break
        corr = '\n\nCORRECTION : ta réponse précédente a ces défauts : ' + '; '.join(pb) + '. Réécris-la.'
    v['problemes_restants'] = pb
    return texte, v, essai 
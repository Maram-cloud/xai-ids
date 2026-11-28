"""
src/xai_ids/v3.py
Prompt v3 : le code calcule (confiance, accord RF/IF, cas limite), Qwen ne fait que verbaliser.
Reutilise construire_prompt_v2 (prompt.py) et verifier (verify.py) sans les modifier.
"""
import re
from . import prompt as P, verify as V

SEUIL = 0.5                 # seuil de decision du RF
NIVEAUX = ['bas', 'moyen', 'haut']
D_HAUT, D_MOYEN = 0.3, 0.15  # distance a 0.5 (a calibrer sur les donnees)


def contexte(proba, s_if, seuil_if):
    """Calculs deterministes, hors LLM."""
    verdict = 'Attack' if proba >= SEUIL else 'Normal'
    accord = (verdict == 'Attack') == (s_if > seuil_if)
    dist = abs(proba - SEUIL)
    i = 2 if dist >= D_HAUT else 1 if dist >= D_MOYEN else 0
    if not accord:                      # l'IF est faible seul : il baisse d'un cran, pas plus
        i = max(0, i - 1)
    # "limite" = tout ce qui n'est pas loin du seuil -> jamais "haut" et "limite" en meme temps
    return {'verdict': verdict, 'accord': accord, 'niveau': NIVEAUX[i],
            'limite': dist < D_HAUT}


def construire_prompt_v3(ligne, proba, s_if, seuil_if, sv_row, cols, k=5):
    base = P.construire_prompt_v2(ligne, proba, s_if, seuil_if, sv_row, cols, k)
    c = contexte(proba, s_if, seuil_if)
    flag = 'oui' if s_if > seuil_if else 'non'
    extra = f'''

ÉLÉMENTS CALCULÉS (à reprendre tels quels, ne les recalcule pas)
- Niveau de confiance : {c['niveau']}
- Accord Random Forest / Isolation Forest : {'oui' if c['accord'] else 'non'}

CONSIGNES SUPPLÉMENTAIRES
- Partie 3 : écris le niveau de confiance « {c['niveau']} » puis la forme exacte « Isolation Forest : anomalie = {flag} ».'''
    if not c['accord']:
        extra += "\n- Partie 3 : indique que le Random Forest et l'Isolation Forest ne sont pas d'accord."
    if c['limite']:
        extra += '\n- Partie 4 : termine par la phrase « Flux limite, vérification humaine recommandée. »'
    return base + extra


def partie_3(texte):
    """Texte de la partie 3 seulement (pour ne pas confondre 'bas' de 'débit bas' avec le niveau)."""
    m = re.search(r'3\)(.*?)(?:\n\s*4\)|$)', texte, re.S)
    return (m.group(1) if m else texte).lower()


def verifier_v3(texte, prompt, proba, s_if, seuil_if):
    """verifier() existant + 2 controles sur ce que le code a calcule."""
    v = dict(V.verifier(texte, prompt))
    c = contexte(proba, s_if, seuil_if)
    v['niveau_ok'] = re.search(r'\b' + c['niveau'] + r'\b', partie_3(texte)) is not None
    v['limite_ok'] = (not c['limite']) or ('vérification humaine' in texte.lower())
    return v


def problemes(v):
    pb = []
    if not v['4_parties']:
        pb.append("les 4 parties numérotées ne sont pas toutes présentes")
    if not v['mots_ok']:
        pb.append("la réponse dépasse 120 mots")
    if v['chiffres_inventes']:
        pb.append("ces nombres ne sont pas dans les données : " + str(v['chiffres_inventes']))
    if v['contradiction_IF']:
        pb.append("contradiction avec l'avis de l'Isolation Forest")
    if v['recopie'] >= 3:
        pb.append("tu recopies des lignes du prompt : reformule")
    if not v['IF_mentionnee']:
        pb.append("la phrase exacte sur l'Isolation Forest est absente")
    if v['IF_incoherente']:
        pb.append("la mention de l'Isolation Forest est incohérente")
    if not v['niveau_ok']:
        pb.append("le niveau de confiance fourni n'est pas repris dans la partie 3")
    if not v['limite_ok']:
        pb.append("la phrase « Flux limite, vérification humaine recommandée. » est absente")
    return pb


def expliquer_v3(expliquer, ligne, proba, s_if, seuil_if, sv_row, cols, max_retry=3):
    """expliquer(prompt) -> texte (ta fonction Qwen). Retourne (texte, v, nb_retries)."""
    prompt = construire_prompt_v3(ligne, proba, s_if, seuil_if, sv_row, cols)
    corr = ''
    for essai in range(max_retry + 1):
        texte = expliquer(prompt + corr)
        v = verifier_v3(texte, prompt, proba, s_if, seuil_if)
        pb = problemes(v)
        if not pb:
            break
        corr = '\n\nCORRECTION : ta réponse précédente a ces défauts : ' + '; '.join(pb) + '. Réécris-la.'
    v['problemes_restants'] = pb
    return texte, v, essai
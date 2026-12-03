"""
XAI-IDS · API REST (FastAPI) 
Documentation Swagger générée automatiquement :  http://localhost:8000/docs   (ReDoc : /redoc)

Lancement (racine du projet, venv activé) :
    uvicorn api:app --app-dir app --reload --port 8000
"""
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Path as P, Query, UploadFile
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backend as B  # noqa: E402

NIVEAU = {'haut': 'Élevée', 'moyen': 'Moyenne', 'bas': 'Faible'}

app = FastAPI(
    title='XAI-IDS · API',
    version='1.0.0',
    description=(
        "API de détection explicable des cyberattaques sur des flux réseau (format CICFlowMeter).\n\n"
        "**Pipeline** : Random Forest (décision) · Isolation Forest (second avis) · SHAP (facteurs de décision) · "
        "Qwen2.5-3B en local via Ollama (explication en français).\n\n"
        "**Parcours type** : `POST /analyses` avec un CSV → récupérer l'`id` de l'analyse → "
        "`GET /analyses/{id}/flux` → `GET /analyses/{id}/flux/{n}` → "
        "`POST /analyses/{id}/flux/{n}/explication` ou `POST /analyses/{id}/assistant`."
    ),
    openapi_tags=[
        {'name': 'Système', 'description': 'État du service et des modèles'},
        {'name': 'Analyses', 'description': "Import d'un fichier CSV et résultats de détection"},
        {'name': 'Flux', 'description': "Détail d'un flux : décision, facteurs SHAP, comportement inhabituel"},
        {'name': 'Explications IA', 'description': 'Textes rédigés par Qwen à partir des faits calculés'},
    ],
)

RF, ISO, EXPLAINER, COLS, SEUIL_IF = B.charger_modeles()
EXPLAINER_IF = B.creer_explainer_if(ISO)
ANALYSES: dict = {}          # analyses en mémoire : id -> {'nom', 'date', 'df'}


# ====================================================================== schémas (affichés dans Swagger)
class Sante(BaseModel):
    statut: str = Field(examples=['ok'])
    modeles_charges: bool
    caracteristiques: int = Field(description='Nombre de caractéristiques attendues dans le CSV', examples=[70])
    seuil_rf: float = Field(examples=[0.5])
    seuil_if: float = Field(examples=[0.545])
    assistant_disponible: bool = Field(description='Ollama répond et le modèle Qwen est installé')
    analyses_en_memoire: int


class ResumeAnalyse(BaseModel):
    id: str = Field(examples=['3f2a9c1e'])
    fichier: str = Field(examples=['exemple_test_mixte.csv'])
    date: str = Field(examples=['03/12/2026 09:30'])
    flux: int = Field(examples=[60])
    alertes: int = Field(description='Flux classés « attaque » par le Random Forest', examples=[32])
    flux_inhabituels: int = Field(description="Flux signalés par l'Isolation Forest", examples=[34])
    a_verifier: int = Field(description='Cas limites (probabilité entre 0,2 et 0,8)', examples=[3])
    desaccords: int = Field(description='Flux où les deux modèles ne sont pas d’accord', examples=[2])
    lignes_ignorees: str = Field('', examples=[''])


class Flux(BaseModel):
    numero: int = Field(examples=[21])
    source: str = Field(examples=['172.16.0.1:53963'])
    destination: str = Field(examples=['192.168.10.50:21'])
    decision: Literal['Attaque', 'Normal']
    probabilite_attaque: float = Field(ge=0, le=1, examples=[0.973])
    comportement: Literal['Inhabituel', 'Habituel']
    score_anomalie: float = Field(examples=[0.61])
    concordance: bool = Field(description='Les deux modèles sont d’accord')
    confiance: Literal['Élevée', 'Moyenne', 'Faible']
    verification_humaine: bool
    etiquette_reelle: Optional[str] = Field(None, examples=['DDoS'])


class Facteur(BaseModel):
    caracteristique: str = Field(examples=['La fenêtre TCP initiale annoncée par la destination'])
    variable: str = Field(examples=['Init_Win_bytes_backward'])
    valeur: float = Field(examples=[229])
    contribution: float = Field(examples=[0.044])
    sens: str = Field(examples=['vers attaque'])


class FicheFlux(Flux):
    facteurs_decision: list[Facteur] = Field(description='SHAP sur le Random Forest, les plus influents d’abord')
    facteurs_anomalie: list[Facteur] = Field(description="SHAP sur l'Isolation Forest, les plus influents d’abord")


class Explication(BaseModel):
    numero: int = Field(examples=[21])
    texte: str = Field(examples=["Ce flux ressemble à une tentative d'accès répétée vers le service FTP…"])
    controles_ok: bool
    problemes: list[str] = Field(default_factory=list)
    essais: int = Field(examples=[1])
    duree_s: float = Field(examples=[16.4])


class ExplicationV3(BaseModel):
    numero: int
    texte: str = Field(description='Explication v3 en 4 parties (verdict, facteurs, confiance, action)')
    problemes: list[str]
    essais: int
    duree_s: float


class Question(BaseModel):
    question: str = Field(min_length=2, examples=['Pourquoi le flux 21 présente-t-il une anomalie ?'])


class Reponse(BaseModel):
    question: str
    reponse: str
    flux_cites: list[int] = Field(description='Flux reconnus dans la question et transmis à Qwen', examples=[[21]])
    flux_inexistants: list[int] = Field(examples=[[]])


# ====================================================================== utilitaires
def _analyse(id_: str) -> dict:
    if id_ not in ANALYSES:
        raise HTTPException(404, f"Analyse '{id_}' introuvable. Importez d'abord un fichier avec POST /analyses.")
    return ANALYSES[id_]


def _ligne(a: dict, n: int) -> pd.Series:
    if n not in a['df'].index:
        raise HTTPException(404, f"Le flux {n} n'existe pas dans cette analyse (0 à {len(a['df']) - 1}).")
    return a['df'].loc[n]


def _flux(n: int, l: pd.Series) -> dict:
    return dict(numero=int(n), source=f"{l['Source IP']}:{int(l['Source Port'])}",
                destination=f"{l['Destination IP']}:{int(l['Destination Port'])}",
                decision='Attaque' if l['verdict'] == 'Attack' else 'Normal', probabilite_attaque=round(float(l['proba']), 4),
                comportement='Inhabituel' if l['IF'] == 'oui' else 'Habituel', score_anomalie=round(float(l['score_if']), 4),
                concordance=l['accord RF/IF'] == 'oui', confiance=NIVEAU[l['confiance']],
                verification_humaine=bool(l['limite']), etiquette_reelle=l['Label'] if 'Label' in l.index else None)


def _shap(a: dict, n: int):
    cache = a.setdefault('shap', {})
    if n not in cache:
        x = a['df'].loc[[n], COLS].astype(float)
        cache[n] = (B.calcul_shap(EXPLAINER, x), B.calcul_shap_if(EXPLAINER_IF, x))
    return cache[n]


def _facteurs(sv, l, k, pos, neg) -> list[dict]:
    return [dict(caracteristique=B.nom_clair(COLS[j])[0].upper() + B.nom_clair(COLS[j])[1:], variable=COLS[j],
                 valeur=float(l[COLS[j]]), contribution=round(float(sv[j]), 5), sens=pos if sv[j] > 0 else neg)
            for j in np.argsort(-np.abs(sv))[:k]]


REF_FLUX = re.compile(r"(?:flux|lignes?|rows?|n\s*°|num[ée]ros?|connexions?|#)\s*(?:n\s*°|num[ée]ro|#)?\s*(\d+)"
                      r"((?:\s*(?:,|et|and|&|ou)\s*(?:(?:le|la|les|flux|ligne)\s*)?#?\d+)*)", re.IGNORECASE)


def _flux_cites(question: str, df: pd.DataFrame, maxi=4):
    nums = []
    for m in REF_FLUX.finditer(question):
        nums += [int(x) for x in re.findall(r'\d+', m.group(1) + m.group(2))]
    ok, absents = [], []
    for n in dict.fromkeys(nums):
        (ok if n in df.index else absents).append(n)
    return ok[:maxi], absents


def _prompt_assistant(a: dict, flux: list[int], absents: list[int]) -> str:
    d = a['df']
    att, ano = d[d['verdict'] == 'Attack'], d[d['IF'] == 'oui']
    resume = [f"Fichier : {len(d)} flux, {len(att)} alertes, {len(ano)} flux inhabituels, "
              f"{int(d['limite'].sum())} cas limites, {int((d['accord RF/IF'] == 'non').sum())} désaccords."]
    if len(att):
        resume.append('Alertes les plus probables : ' + ', '.join(
            f'flux {i} ({r.proba:.1%})' for i, r in att.sort_values('proba', ascending=False).head(5).iterrows()))
    fiches = []
    for n in flux:
        l = d.loc[n]
        sv, svi = _shap(a, n)
        rf = '\n'.join(f"  - {f['caracteristique']} ({f['sens']})" for f in _facteurs(sv, l, 6, 'vers attaque', 'vers normal'))
        iso = '\n'.join(f"  - {f['caracteristique']} ({f['sens']})"
                        for f in _facteurs(svi, l, 5, 'rend le flux inhabituel', 'rend le flux habituel'))
        fiches.append(f"FLUX {n} : {l['Source IP']} -> {l['Destination IP']}:{int(l['Destination Port'])}\n"
                      f"- Décision : {'ATTAQUE' if l['verdict'] == 'Attack' else 'NORMAL'} ({l['proba']:.1%}), "
                      f"confiance {NIVEAU[l['confiance']].lower()}{', cas limite' if l['limite'] else ''}\n"
                      f"- Détecteur d'anomalies : {'INHABITUEL' if l['IF'] == 'oui' else 'habituel'}\n"
                      f"- Facteurs de décision :\n{rf}\n- Facteurs d'anomalie :\n{iso}"
                      + (f"\n- Étiquette réelle : {l['Label']}" if 'Label' in l.index else ''))
    p = ("Tu es l'assistant d'un analyste SOC. Réponds en français, sur un ton formel, en vouvoyant, par une synthèse "
         "de 120 à 250 mots. Appuie-toi uniquement sur les données ci-dessous ; ne qualifie pas une valeur d'élevée "
         "ou de faible ; ne cite aucun type d'attaque sauf l'étiquette réelle ; termine par une recommandation.\n\n"
         "=== RÉSUMÉ ===\n" + '\n'.join(resume))
    if fiches:
        p += '\n\n=== FLUX CITÉS ===\n' + '\n\n'.join(fiches)
    if absents:
        p += '\n\nAttention : ' + ', '.join(f'le flux {n}' for n in absents) + " n'existe pas dans ce fichier."
    return p


def _ia_ou_503():
    if not B.ollama_statut()[0]:
        raise HTTPException(503, "L'assistant IA n'est pas disponible (Ollama arrêté ou modèle absent).")


# ====================================================================== routes
@app.get('/sante', response_model=Sante, tags=['Système'], summary='État du service')
def sante():
    return Sante(statut='ok', modeles_charges=True, caracteristiques=len(COLS), seuil_rf=B.SEUIL_RF,
                 seuil_if=SEUIL_IF, assistant_disponible=B.ollama_statut()[0], analyses_en_memoire=len(ANALYSES))


@app.post('/analyses', response_model=ResumeAnalyse, status_code=201, tags=['Analyses'],
          summary='Importer un CSV et lancer la détection')
async def creer_analyse(fichier: UploadFile = File(..., description='CSV de flux au format CICFlowMeter')):
    """Lit le fichier, applique le Random Forest et l'Isolation Forest à chaque flux, et renvoie le résumé.
    L'`id` renvoyé sert à toutes les routes suivantes."""
    if not (fichier.filename or '').lower().endswith('.csv'):
        raise HTTPException(415, 'Le fichier doit être un CSV.')
    try:
        d, msg = B.analyser(B.lire_csv(fichier.file), RF, ISO, COLS, SEUIL_IF)
    except ValueError as ex:
        raise HTTPException(422, f'Fichier incompatible : {ex}')
    id_ = uuid.uuid4().hex[:8]
    ANALYSES[id_] = {'nom': fichier.filename, 'date': datetime.now().strftime('%d/%m/%Y %H:%M'), 'df': d, 'msg': msg}
    return _resume(id_)


def _resume(id_: str) -> ResumeAnalyse:
    a = ANALYSES[id_]
    d = a['df']
    return ResumeAnalyse(id=id_, fichier=a['nom'], date=a['date'], flux=len(d),
                         alertes=int((d['verdict'] == 'Attack').sum()), flux_inhabituels=int((d['IF'] == 'oui').sum()),
                         a_verifier=int(d['limite'].sum()), desaccords=int((d['accord RF/IF'] == 'non').sum()),
                         lignes_ignorees=a['msg'])


@app.get('/analyses', response_model=list[ResumeAnalyse], tags=['Analyses'], summary='Lister les analyses en mémoire')
def lister_analyses():
    return [_resume(i) for i in ANALYSES]


@app.get('/analyses/{id}', response_model=ResumeAnalyse, tags=['Analyses'], summary="Résumé d'une analyse")
def lire_analyse(id: str = P(description="Identifiant renvoyé par POST /analyses")):
    _analyse(id)
    return _resume(id)


@app.delete('/analyses/{id}', status_code=204, tags=['Analyses'], summary='Supprimer une analyse')
def supprimer_analyse(id: str):
    _analyse(id)
    del ANALYSES[id]


@app.get('/analyses/{id}/flux', response_model=list[Flux], tags=['Analyses'],
         summary='Lister les flux triés par niveau de risque')
def lister_flux(id: str,
                filtre: Literal['tous', 'alertes', 'cas_limites', 'desaccords', 'inhabituels'] = Query('tous'),
                limite: int = Query(100, ge=1, le=10000, description='Nombre maximal de flux renvoyés')):
    d = _analyse(id)['df']
    vue = {'tous': d, 'alertes': d[d['verdict'] == 'Attack'], 'cas_limites': d[d['limite']],
           'desaccords': d[d['accord RF/IF'] == 'non'], 'inhabituels': d[d['IF'] == 'oui']}[filtre]
    return [_flux(n, l) for n, l in vue.sort_values('proba', ascending=False).head(limite).iterrows()]


@app.get('/analyses/{id}/flux/{n}', response_model=FicheFlux, tags=['Flux'], summary="Fiche complète d'un flux")
def fiche_flux(id: str, n: int = P(ge=0, description='Numéro du flux (colonne N° du tableau)'),
               facteurs: int = Query(10, ge=1, le=30, description='Nombre de facteurs SHAP renvoyés')):
    """Décision, comportement, confiance, et les facteurs SHAP du Random Forest et de l'Isolation Forest."""
    a = _analyse(id)
    l = _ligne(a, n)
    sv, svi = _shap(a, n)
    return FicheFlux(**_flux(n, l),
                     facteurs_decision=_facteurs(sv, l, facteurs, 'vers attaque', 'vers normal'),
                     facteurs_anomalie=_facteurs(svi, l, facteurs, 'rend le flux inhabituel', 'rend le flux habituel'))


@app.post('/analyses/{id}/flux/{n}/explication', response_model=Explication, tags=['Explications IA'],
          summary="Explication rédigée d'un flux (sans chiffres)")
def explication(id: str, n: int):
    """Qwen rédige un paragraphe à partir des faits traduits en mots ; la réponse est contrôlée
    (aucun chiffre, aucun nom technique, bon verdict, second avis) et régénérée si besoin. 15 à 40 s sur CPU."""
    a = _analyse(id)
    l = _ligne(a, n)
    _ia_ou_503()
    sv, svi = _shap(a, n)
    r = B.rediger_explication(l, sv, svi, COLS)
    return Explication(numero=n, texte=r['texte'], controles_ok=not r['problemes'], problemes=r['problemes'],
                       essais=r['essais'], duree_s=round(r['duree'], 1))


@app.post('/analyses/{id}/flux/{n}/explication-v3', response_model=ExplicationV3, tags=['Explications IA'],
          summary='Explication v3 contrôlée (4 parties, chiffrée)')
def explication_v3(id: str, n: int, k: int = Query(5, ge=3, le=10, description='Facteurs SHAP dans le prompt')):
    a = _analyse(id)
    l = _ligne(a, n)
    _ia_ou_503()
    r = B.expliquer_flux(l, _shap(a, n)[0], COLS, SEUIL_IF, k=k)
    return ExplicationV3(numero=n, texte=r['texte'], problemes=[str(p) for p in r['problemes']], essais=r['essais'],
                         duree_s=round(r['duree'], 1))


@app.post('/analyses/{id}/assistant', response_model=Reponse, tags=['Explications IA'],
          summary="Poser une question libre à l'assistant")
def assistant(id: str, q: Question):
    """Les numéros de flux cités dans la question (« flux 21 », « flux21 », « lignes 3 et 8 ») sont reconnus :
    leurs fiches et un résumé du fichier sont transmis à Qwen."""
    a = _analyse(id)
    _ia_ou_503()
    flux, absents = _flux_cites(q.question, a['df'])
    messages = [{'role': 'system', 'content': _prompt_assistant(a, flux, absents)},
                {'role': 'user', 'content': q.question}]
    texte = ''.join(B.discuter(messages, temperature=0.3)).strip()
    return Reponse(question=q.question, reponse=texte, flux_cites=flux, flux_inexistants=absents)

from fastapi.responses import RedirectResponse


@app.get('/', include_in_schema=False)
def accueil():
    return RedirectResponse('/docs')
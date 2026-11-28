import numpy as np
import pandas as pd
import xai_ids.v3 as T

COLS = ['A', 'B', 'C', 'D', 'E', 'F']
LIGNE = pd.Series({'Protocol': 6, 'Source IP': '10.0.0.1', 'Source Port': 4444,
                   'Destination IP': '10.0.0.2', 'Destination Port': 80,
                   'Timestamp': '7/7/2017 3:30', 'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6})
SV = np.array([0.3, -0.2, 0.1, 0.05, -0.04, 0.001])

OK = {'4_parties': True, 'mots_ok': True, 'chiffres_inventes': [], 'contradiction_IF': False,
      'recopie': 0, 'IF_mentionnee': True, 'IF_incoherente': False}


def test_contexte_niveaux():
    assert T.contexte(0.95, 1.0, 0.5)['niveau'] == 'haut'      # loin du seuil, RF et IF d'accord
    assert T.contexte(0.95, 0.1, 0.5)['niveau'] == 'moyen'     # desaccord : un cran en moins
    assert T.contexte(0.55, 1.0, 0.5)['niveau'] == 'bas'


def test_jamais_haut_et_limite():
    for p in np.linspace(0, 1, 101):
        c = T.contexte(p, 1.0, 0.5)
        assert not (c['niveau'] == 'haut' and c['limite'])


def test_prompt_v3_consignes():
    p = T.construire_prompt_v3(LIGNE, 0.6, 0.1, 0.5, SV, COLS)
    assert 'Niveau de confiance : bas' in p
    assert 'Flux limite' in p
    assert "ne sont pas d'accord" in p


def test_niveau_lu_dans_partie_3():
    texte = "1) Verdict : Attack\n2) Facteurs : débit bas\n3) Confiance haut\n4) Action : bloquer"
    assert 'haut' in T.partie_3(texte) and 'bas' not in T.partie_3(texte)


def test_boucle_retry(monkeypatch):
    monkeypatch.setattr(T.V, 'verifier', lambda texte, prompt: OK)
    reponses = iter(["3) Confiance : ???",                                     # niveau absent
                     "3) Confiance : moyen\n4) Flux limite, vérification humaine recommandée."])
    appels = []

    def faux_llm(prompt):
        appels.append(prompt)
        return next(reponses)

    texte, v, n = T.expliquer_v3(faux_llm, LIGNE, 0.7, 1.0, 0.5, SV, COLS)
    assert n == 1 and v['problemes_restants'] == []
    assert 'CORRECTION' in appels[1]
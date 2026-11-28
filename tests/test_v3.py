import numpy as np
import pandas as pd
import xai_ids.v3 as T

COLS = ['A', 'B', 'C', 'D', 'E', 'F']
LIGNE = pd.Series({'Protocol': 6, 'Source IP': '10.0.0.1', 'Source Port': 4444,
                   'Destination IP': '10.0.0.2', 'Destination Port': 80,
                   'Timestamp': '7/7/2017 3:30', 'A': 2464950, 'B': 2, 'C': 3.5, 'D': 4, 'E': 5, 'F': 6})
SV = np.array([0.3, -0.2, 0.1, 0.05, -0.04, 0.001])

OK = {'4_parties': True, 'mots_ok': True, 'chiffres_inventes': [], 'contradiction_IF': False,
      'recopie': 0, 'IF_mentionnee': True, 'IF_incoherente': False}

BON = "2) Facteurs clés : A vaut 2464950 et pousse vers Attack.\n4) Action conseillée : bloquer la source."


def test_fmt_sans_notation_scientifique():
    assert T.fmt(2464950.0) == '2464950'
    assert T.fmt(3.5) == '3.5' and T.fmt(0.12345) == '0.123'


def test_contexte_niveaux():
    assert T.contexte(0.95, 1.0, 0.5)['niveau'] == 'haut'      # loin du seuil, RF et IF d'accord
    assert T.contexte(0.95, 0.1, 0.5)['niveau'] == 'moyen'     # desaccord : un cran en moins
    assert T.contexte(0.55, 1.0, 0.5)['niveau'] == 'bas'


def test_jamais_haut_et_limite():
    for p in np.linspace(0, 1, 101):
        c = T.contexte(p, 1.0, 0.5)
        assert not (c['niveau'] == 'haut' and c['limite'])


def test_prompt_v3():
    p = T.construire_prompt_v3(LIGNE, 0.6, 0.1, 0.5, SV, COLS)
    assert '2464950' in p and 'e+06' not in p
    assert '2) Facteurs clés' in p and '4) Action conseillée' in p


def test_assembler_parties_code():
    t = T.assembler(BON, 0.973, 0.343, 0.545)          # Attack, IF non -> desaccord, moyen
    lignes = t.splitlines()
    assert lignes[0].startswith('1) Verdict : Attack') and lignes[1].startswith('2)')
    assert 'Niveau de confiance : moyen' in lignes[2] and "pas d'accord" in lignes[2]
    assert lignes[3].startswith('4)') and T.PHRASE_LIMITE not in t
    assert T.PHRASE_LIMITE in T.assembler(BON, 0.252, 0.3, 0.545)
    assert T.assembler("rien d'utile", 0.9, 1, 0.5) is None


def test_boucle_retry(monkeypatch):
    monkeypatch.setattr(T.V, 'verifier', lambda texte, prompt: OK)
    reponses = iter(["Voici mon analyse sans format", BON])
    appels = []

    def faux_llm(prompt):
        appels.append(prompt)
        return next(reponses)

    texte, v, n = T.expliquer_v3(faux_llm, LIGNE, 0.7, 1.0, 0.5, SV, COLS)
    assert n == 1 and v['problemes_restants'] == []
    assert v['niveau_ok'] and v['limite_ok']
    assert 'CORRECTION' in appels[1]
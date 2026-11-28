# XAI pour la détection des cyberattaques : Random Forest + SHAP + Qwen

Un Random Forest classe les flux réseau de CIC-IDS2017, une Isolation Forest donne un second avis,
SHAP mesure le poids de chaque feature et Qwen2.5-3B rédige l'explication pour un analyste SOC.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/xai_ids/` | Code réutilisable : `data.py` (échantillonnage), `prompt.py` (prompts v1/v2), `verify.py` (contrôles des sorties), `v3.py` (confiance calculée + régénération) |
| `tests/` | Tests sans GPU : `pytest -q` |
| `notebooks/01_donnees_modeles_shap.ipynb` | Données, RF, IF, scénarios A/B/C, leave-one-day-out, SHAP (CPU possible) |
| `notebooks/02_qwen_explications.ipynb` | Qwen, comparaison v1/v2/v3, sauvegarde des sorties (GPU T4) |

## Exécution

1. Mettre `GeneratedLabelledFlows.zip` (CIC-IDS2017) à la racine de Google Drive.
2. Colab : ouvrir `01_donnees_modeles_shap.ipynb`, puis Exécution → Tout exécuter.
   Les résultats sont enregistrés dans `MyDrive/xai-ids/`.
3. Colab avec GPU T4 : ouvrir `02_qwen_explications.ipynb`, puis Exécution → Tout exécuter.

## Développement local (VS Code)

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -e . pytest
pytest -q
```

Après chaque modification, faire `git push`. Les notebooks récupèrent le code à jour via `git clone`.
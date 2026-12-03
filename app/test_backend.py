"""
Page de test du backend XAI-IDS.
Lancement (racine du projet) :  streamlit run app/test_backend.py
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

import backend as B

COULEUR = {'haut': '🔴', 'moyen': '🟠', 'bas': '🟡'}

st.set_page_config(page_title='XAI-IDS · Test backend', page_icon='🛡️', layout='wide')
st.title('🛡️ XAI-IDS · Test backend')
st.caption('Téléversement CSV → Random Forest + Isolation Forest → SHAP → explication Qwen (v3)')


@st.cache_resource
def modeles():
    return B.charger_modeles()


@st.cache_data(ttl=10, show_spinner=False)
def statut_ollama(url, modele):
    return B.ollama_statut(url, modele)


try:
    RF, ISO, EXPLAINER, COLS, SEUIL_IF = modeles()
except Exception as ex:
    st.error(f'Chargement des modèles impossible depuis {B.DATA} : {ex}')
    st.stop()

# ---------------------------------------------------------------- configuration
with st.sidebar:
    st.header('Configuration')
    url = st.text_input('Adresse Ollama', B.OLLAMA_URL)
    modele = st.text_input('Modèle Ollama', B.MODELE)
    k = st.slider('Facteurs SHAP dans le prompt', 3, 10, 5)
    ollama_ok, info = statut_ollama(url, modele)
    if ollama_ok:
        st.success(f'Ollama OK · {modele}')
    else:
        st.error(info)          # on n'arrête PAS l'app : la détection marche sans Qwen
        st.code('ollama serve\nollama pull qwen2.5:3b')
    st.caption(f'Seuil RF : {B.SEUIL_RF:.3f} · Seuil IF : {SEUIL_IF:.3f}')
    nb_lot = st.number_input('Flux à expliquer en lot', 1, 100, 5)
    lancer_lot = st.button('Expliquer les premières alertes', type='primary', disabled=not ollama_ok)

# ---------------------------------------------------------------- chargement + analyse (une seule fois par fichier)
fichier = st.file_uploader('Téléverser un CSV de flux (format CICFlowMeter)', type=['csv'])
if fichier is None:
    st.info('Choisissez un fichier CSV pour démarrer.')
    st.stop()

cle = (fichier.name, fichier.size)
if st.session_state.get('cle') != cle:
    try:
        df, msg = B.analyser(B.lire_csv(fichier), RF, ISO, COLS, SEUIL_IF)
    except Exception as ex:
        st.error(f'Fichier incompatible : {ex}')
        st.stop()
    st.session_state.update(cle=cle, df=df, msg=msg, explications={})
df, msg, explications = st.session_state.df, st.session_state.msg, st.session_state.explications
if msg:
    st.warning(msg)
st.success(f'{len(df)} flux analysés')

# ---------------------------------------------------------------- résultats
c = st.columns(5 if 'Label' in df.columns else 4)
c[0].metric('Flux analysés', len(df))
c[1].metric('Alertes RF', int((df['verdict'] == 'Attack').sum()))
c[2].metric('Anomalies IF', int((df['IF'] == 'oui').sum()))
c[3].metric('Cas limites', int(df['limite'].sum()))
if 'Label' in df.columns:
    justes = ((df['Label'] != 'BENIGN') == (df['verdict'] == 'Attack')).mean()
    c[4].metric('Bien classés (label réel)', f'{justes:.1%}')

cols_res = ['Source IP', 'Destination IP', 'Destination Port', 'proba', 'verdict', 'score_if', 'IF',
            'accord RF/IF', 'confiance', 'limite'] + (['Label'] if 'Label' in df.columns else [])
resultats = df[cols_res].copy()
resultats.insert(0, 'flux', resultats.index)
resultats['confiance'] = resultats['confiance'].map(lambda n: f'{COULEUR[n]} {n}')
st.dataframe(resultats.sort_values('proba', ascending=False), hide_index=True, width='stretch', height=320,
             column_config={'proba': st.column_config.ProgressColumn("proba d'attaque", min_value=0, max_value=1,
                                                                     format='%.3f'),
                            'score_if': st.column_config.NumberColumn('score IF', format='%.3f')})
st.download_button('Exporter les résultats', resultats.to_csv(index=False).encode('utf-8'),
                   file_name='resultats_xai_ids.csv', mime='text/csv')

# ---------------------------------------------------------------- un flux
st.divider()
st.subheader("Analyse d'un flux")
ordre = df.sort_values('proba', ascending=False).index
i = st.selectbox('Flux à analyser', ordre,
                 format_func=lambda j: f"#{j} · {df.loc[j, 'verdict']} · proba {df.loc[j, 'proba']:.3f} · "
                                       f"IF {df.loc[j, 'IF']}" + (f" · {df.loc[j, 'Label']}" if 'Label' in df.columns else ''))
ligne = df.loc[i]

m = st.columns(4)
m[0].metric('Verdict Random Forest', ligne['verdict'], f"proba {ligne['proba']:.3f}", delta_color='off')
m[1].metric('Isolation Forest', f"anomalie = {ligne['IF']}", f"score {ligne['score_if']:.3f}", delta_color='off')
m[2].metric('Confiance', f"{COULEUR[ligne['confiance']]} {ligne['confiance']}",
            f"accord RF/IF : {ligne['accord RF/IF']}", delta_color='off')
if 'Label' in df.columns:
    juste = (ligne['Label'] != 'BENIGN') == (ligne['verdict'] == 'Attack')
    m[3].metric('Label réel', ligne['Label'], '✔ bien classé' if juste else '✘ erreur du RF',
                delta_color='normal' if juste else 'inverse')
if ligne['limite']:
    st.warning('Flux limite : vérification humaine recommandée.')

sv = B.calcul_shap(EXPLAINER, df.loc[[i], COLS].astype(float))
gauche, droite = st.columns(2)
with gauche:
    st.markdown('**SHAP : facteurs les plus influents**')
    top = np.argsort(-np.abs(sv))[:k]
    tab = pd.DataFrame({'facteur': [COLS[j] for j in top], 'valeur': [float(ligne[COLS[j]]) for j in top],
                        'contribution': sv[top]})
    tab['sens'] = np.where(tab['contribution'] > 0, 'vers Attack', 'vers Normal')
    st.dataframe(tab, hide_index=True, width='stretch')
    st.bar_chart(tab.set_index('facteur')['contribution'], horizontal=True)
    base = B.valeur_base(EXPLAINER)
    st.caption(f'Additivité : base {base:.3f} + somme SHAP {sv.sum():+.3f} = {base + sv.sum():.3f} '
               f'(RF : {ligne["proba"]:.3f})')

with droite:
    st.markdown('**Explication Qwen (v3)**')
    if st.button('🧠 Expliquer ce flux', type='primary', disabled=not ollama_ok):
        with st.spinner('Qwen rédige l\'explication (≈ 15 à 30 s sur CPU)…'):
            try:
                explications[i] = B.expliquer_flux(ligne, sv, COLS, SEUIL_IF, k=k, modele=modele, url=url)
            except Exception as ex:
                st.error(f'Appel à Qwen impossible : {ex}')
    if i in explications:
        r = explications[i]
        st.info(r['texte'].replace('\n', '  \n'))
        st.caption(f"{r['essais']} essai(s) · {r['duree']:.1f} s · "
                   + (f"problèmes restants : {r['problemes']}" if r['problemes'] else 'contrôles automatiques OK'))
        with st.expander('Prompt, réponse brute et vérification'):
            st.code(r['prompt'], language='text')
            st.markdown('**Réponse brute de Qwen**')
            st.write(r['brut'])
            st.json(r['verification'])

# ---------------------------------------------------------------- lot
if lancer_lot:
    st.divider()
    st.subheader('Explications en lot (alertes les plus probables)')
    journal, barre = [], st.progress(0.0)
    cibles = list(ordre[:int(nb_lot)])
    for n, j in enumerate(cibles):
        l = df.loc[j]
        try:
            r = B.expliquer_flux(l, B.calcul_shap(EXPLAINER, df.loc[[j], COLS].astype(float)), COLS, SEUIL_IF,
                                 k=k, modele=modele, url=url)
            explications[j] = r
            erreur = ''
        except Exception as ex:
            r, erreur = {'texte': '', 'prompt': '', 'brut': '', 'problemes': [], 'essais': 0, 'duree': 0}, str(ex)
        journal.append({'flux': int(j), 'verdict': l['verdict'], 'proba': round(float(l['proba']), 4),
                        'IF': l['IF'], 'label': l.get('Label', ''), 'explication': r['texte'],
                        'essais': r['essais'], 'problemes': '; '.join(map(str, r['problemes'])),
                        'duree_s': round(r['duree'], 1), 'prompt': r['prompt'], 'reponse_brute': r['brut'],
                        'erreur': erreur})
        barre.progress((n + 1) / len(cibles), text=f'flux #{j} ({n + 1}/{len(cibles)})')
        with st.expander(f"Flux #{j} · {l['verdict']} · IF {l['IF']}"):
            if erreur:
                st.error(erreur)
            else:
                st.info(r['texte'].replace('\n', '  \n'))
    jdf = pd.DataFrame(journal)
    st.download_button('Exporter le journal (CSV)', jdf.to_csv(index=False).encode('utf-8'),
                       file_name='journal_qwen.csv', mime='text/csv')
    st.download_button('Exporter le journal (JSON)', json.dumps(journal, ensure_ascii=False, indent=2).encode('utf-8'),
                       file_name='journal_qwen.json', mime='application/json')
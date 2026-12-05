"""
XAI-IDS · Plateforme d'analyse des flux réseau pour analyste SOC
Détection (Random Forest) · second avis (Isolation Forest) · explications (SHAP) · assistant IA local (Qwen)

Lancement (racine du projet, venv activé) :  streamlit run app/dashboard.py
Fichiers attendus dans data/ : rf.joblib, iso.joblib, config_dashboard.json, exemple_*.csv
"""
import base64
import html
import json
import re
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import backend as B          # app/backend.py : modèles, analyse, SHAP, Qwen

DATA = B.DATA
HISTO = DATA / 'historique.json'
NIVEAU = {'haut': 'Élevée', 'moyen': 'Moyenne', 'bas': 'Faible'}
ROUGE, BLEU = '#dc2626', '#2563eb'

PAGES = {
    'dashboard': ('Tableau de bord', ':material/space_dashboard:', 'Tableau de bord',
                  "Vue d'ensemble du fichier analysé"),
    'detection': ('Détection', ':material/radar:', 'Détection des cyberattaques',
                  'Importez un fichier de flux réseau et obtenez une analyse immédiate'),
    'shap': ('Explications', ':material/insights:', 'Explication des décisions',
             'Comprendre les facteurs qui ont conduit à chaque décision'),
    'qwen': ('Assistant', ':material/chat:', 'Assistant IA',
             "Posez vos questions sur n'importe quel flux du fichier"),
    'historique': ('Historique', ':material/history:', 'Historique', 'Analyses et consultations précédentes'),
    'parametres': ('Paramètres', ':material/tune:', 'Paramètres', "Préférences d'affichage"),
}

st.set_page_config(page_title='XAI-IDS · Analyse SOC', page_icon='🛡️', layout='wide',
                   initial_sidebar_state='expanded')

# ====================================================================== style (thème clair)
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, button, input, textarea{font-family:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;}
.stApp{background:#f5f7fb; color:#0f172a;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer, [data-testid="stAppDeployButton"]{display:none;}
.block-container{padding-top:1.8rem; max-width:1400px;}
h1,h2,h3,h4{color:#0f172a; letter-spacing:-.01em;}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li{color:#1e293b;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{color:#64748b!important;}

/* ----- boutons ----- */
[data-testid^="stBaseButton-primary"]{background:#2563eb!important; border:1px solid #2563eb!important; color:#fff!important;
  border-radius:10px!important; font-weight:600!important;}
[data-testid^="stBaseButton-primary"]:hover{background:#1d4ed8!important;}
[data-testid^="stBaseButton-primary"] p, [data-testid^="stBaseButton-primary"] span{color:#fff!important; font-weight:600;}
[data-testid^="stBaseButton-secondary"]{background:#fff!important; border:1px solid #d6dde9!important; color:#0f172a!important;
  border-radius:10px!important; font-weight:500!important;}
[data-testid^="stBaseButton-secondary"]:hover{border-color:#2563eb!important; color:#1d4ed8!important;}

/* ----- barre latérale ----- */
section[data-testid="stSidebar"]{background:#ffffff; border-right:1px solid #e6eaf2;}
section[data-testid="stSidebar"] .stButton button{justify-content:flex-start!important; background:transparent!important;
  border:none!important; color:#475569!important; padding:.55rem .85rem!important; font-weight:500!important;
  border-radius:10px!important; box-shadow:none!important;}
section[data-testid="stSidebar"] .stButton button > div{justify-content:flex-start;}
section[data-testid="stSidebar"] .stButton button:hover{background:#f1f5f9!important; color:#0f172a!important;}
section[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#eef4ff!important; color:#1d4ed8!important;
  font-weight:600!important;}
section[data-testid="stSidebar"] .stButton button[kind="primary"] p,
section[data-testid="stSidebar"] .stButton button[kind="primary"] span{color:#1d4ed8!important;}
.marque{display:flex; align-items:center; gap:.7rem; margin:.1rem 0 1.6rem .3rem;}
.marque .logo{width:40px; height:40px; border-radius:11px; background:#1d4ed8; display:flex; align-items:center;
  justify-content:center;}
.marque .nom{font-weight:700; font-size:1.08rem; color:#0f172a; line-height:1.1;}
.marque .sous{font-size:.78rem; color:#64748b;}
.boite-fichier{margin-top:1.2rem; padding:.8rem .9rem; border:1px solid #e6eaf2; border-radius:12px; background:#f8fafc;
  font-size:.82rem; color:#475569; line-height:1.6;}
.boite-fichier .t{font-size:.7rem; text-transform:uppercase; letter-spacing:.06em; color:#94a3b8; font-weight:600;}
.boite-fichier b{color:#0f172a; font-weight:600; word-break:break-all;}

/* ----- en-tête ----- */
.entete{display:flex; justify-content:space-between; align-items:center; margin-bottom:1.4rem;}
.entete h1{font-size:1.7rem; margin:0; padding:0; font-weight:700;}
.entete p{margin:.25rem 0 0; color:#64748b; font-size:.95rem;}
.profil{display:flex; align-items:center; gap:.6rem;}
.avatar{width:38px; height:38px; border-radius:50%; background:#e0e9ff; color:#1d4ed8; font-weight:700; font-size:.85rem;
  display:flex; align-items:center; justify-content:center;}
.profil .n{font-weight:600; font-size:.9rem; color:#0f172a;} .profil .r{font-size:.78rem; color:#64748b;}

/* ----- cartes ----- */
[class*="st-key-carte"]{background:#ffffff; border:1px solid #e6eaf2; border-radius:14px; padding:20px 22px 18px;
  box-shadow:0 1px 2px rgba(15,23,42,.04), 0 4px 16px rgba(15,23,42,.04);}
.titre{font-weight:600; font-size:1rem; color:#0f172a; margin-bottom:.2rem;}
.muted{color:#64748b; font-size:.88rem;}
.kpi{background:#fff; border:1px solid #e6eaf2; border-radius:14px; padding:16px 18px;
  box-shadow:0 1px 2px rgba(15,23,42,.04);}
.kpi .lib{color:#64748b; font-size:.82rem; font-weight:500;} .kpi .val{font-size:1.75rem; font-weight:700; color:#0f172a; margin:.15rem 0;}
.kpi .sous{font-size:.78rem; color:#94a3b8;}
.kpi.danger .val{color:#b91c1c;} .kpi.warn .val{color:#b45309;}

/* ----- résultat ----- */
.resultat{display:flex; align-items:center; justify-content:space-between; gap:1rem; border-radius:14px;
  padding:20px 24px; margin-bottom:1rem; border:1px solid;}
.resultat.attaque{background:#fef2f2; border-color:#fecaca;} .resultat.normal{background:#f0fdf4; border-color:#bbf7d0;}
.resultat .sur{font-size:.8rem; color:#64748b; font-weight:500; text-transform:uppercase; letter-spacing:.05em;}
.resultat .grand{font-size:1.8rem; font-weight:700; margin:.15rem 0;}
.resultat.attaque .grand{color:#b91c1c;} .resultat.normal .grand{color:#15803d;}
.resultat .conn{font-size:.9rem; color:#334155; font-family:ui-monospace, 'Cascadia Code', Consolas, monospace;}
.conf{text-align:right; min-width:170px;}
.conf .lib{font-size:.8rem; color:#64748b;} .conf .val{font-size:1.9rem; font-weight:700; color:#0f172a;}
.conf .niv{font-size:.82rem; color:#475569;}

/* ----- badges, tableaux ----- */
.badge{display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.78rem; font-weight:600; border:1px solid;}
.badge.danger{background:#fef2f2; color:#b91c1c; border-color:#fecaca;}
.badge.success{background:#f0fdf4; color:#15803d; border-color:#bbf7d0;}
.badge.warn{background:#fffbeb; color:#b45309; border-color:#fde68a;}
.badge.neutre{background:#f1f5f9; color:#475569; border-color:#e2e8f0;}
.tbl{width:100%; border-collapse:collapse; font-size:.9rem;}
.tbl th{text-align:left; color:#64748b; font-weight:600; font-size:.8rem; padding:.5rem .4rem; border-bottom:1px solid #e6eaf2;}
.tbl td{padding:.55rem .4rem; border-bottom:1px solid #f1f5f9; color:#0f172a;}
.tbl td.k{color:#64748b; width:48%;}
.encart{background:#fff; border:1px solid #e6eaf2; border-radius:14px; padding:18px 20px; margin-bottom:1rem;
  color:#334155; font-size:.92rem; line-height:1.6;}
.encart .t{font-weight:600; color:#0f172a; font-size:.98rem; margin-bottom:.4rem;}
.alerte{padding:.7rem 1rem; border-radius:10px; margin:.2rem 0 1rem; background:#fffbeb; border:1px solid #fde68a;
  color:#92400e; font-size:.9rem;}
.info{padding:.7rem 1rem; border-radius:10px; margin:.2rem 0 1rem; background:#eff6ff; border:1px solid #bfdbfe;
  color:#1e40af; font-size:.9rem;}
.succes{padding:.7rem 1rem; border-radius:10px; margin-bottom:1rem; background:#f0fdf4; border:1px solid #bbf7d0;
  color:#166534; font-size:.9rem;}

/* ----- explication rédigée ----- */
.redaction{background:#fff; border:1px solid #e6eaf2; border-left:4px solid #2563eb; border-radius:12px;
  padding:18px 22px; font-size:1rem; line-height:1.75; color:#1e293b;}
.redaction .qui{font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; font-weight:600; color:#2563eb;
  margin-bottom:.5rem;}

/* ----- assistant ----- */
.accueil{text-align:center; padding:70px 20px 30px;}
.accueil h3{font-size:1.4rem; font-weight:600; margin:0 0 .5rem;}
.accueil p{color:#64748b; max-width:560px; margin:0 auto; line-height:1.6;}
[data-testid="stChatMessage"]{background:#fff; border:1px solid #e6eaf2; border-radius:14px; padding:14px 16px;}
[data-testid="stChatMessage"]:has(.msg-user){background:#eef4ff; border-color:#dbe6ff; margin-left:20%;}
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"]{background:#f5f7fb!important;}
[data-testid="stChatInput"]{border-radius:14px!important;}

.st-key-carte_question textarea{font-size:1rem!important; border-radius:10px!important; background:#f8fafc!important;}
.echange{margin-top:1.2rem;}
.question-posee{display:flex; justify-content:flex-end; margin:1.2rem 0 .5rem;}
.question-posee div{background:#eef4ff; border:1px solid #dbe6ff; color:#0f172a; border-radius:14px 14px 4px 14px;
  padding:.7rem 1rem; max-width:75%; font-size:.95rem;}
.reponse-lib{font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; font-weight:600; color:#2563eb;
  margin:.2rem 0 .4rem;}
.st-key-carte_reponse_live, [class*="st-key-carte_rep_"]{border-left:4px solid #2563eb!important;}

/* ----- onglets ----- */
button[role="tab"] p{font-weight:500; color:#64748b;} button[role="tab"][aria-selected="true"] p{color:#1d4ed8; font-weight:600;}
</style>
"""
st.html(CSS)

_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="22" height="24" viewBox="0 0 24 26" fill="none">'
        '<path d="M12 1 3 4.5v7.2c0 6 3.9 10.9 9 13.3 5.1-2.4 9-7.3 9-13.3V4.5L12 1Z" stroke="#fff" stroke-width="2"/>'
        '<path d="m8 13 3 3 5-6" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
MARQUE = ('<div class="marque"><div class="logo"><img src="data:image/svg+xml;base64,'
          + base64.b64encode(_SVG.encode()).decode()
          + '"></div><div><div class="nom">XAI-IDS</div><div class="sous">Analyse des flux réseau</div></div></div>')


# ====================================================================== état
DEFAUTS = dict(page='detection', nom=None, df=None, msg='', flux=None, ordre=[], redactions={}, conversation=[],
               shap={}, shap_if={}, consultes=[], n_shap=12, filtre='Tous')
for k, v in DEFAUTS.items():
    st.session_state.setdefault(k, v)
for k in ('n_shap', 'filtre'):          # garde la valeur des widgets d'une page à l'autre
    st.session_state[k] = st.session_state[k]
S = st.session_state


# ====================================================================== modèles et calculs
@st.cache_resource
def charger_modeles():
    return B.charger_modeles()


@st.cache_resource
def explainer_if():
    return B.creer_explainer_if(charger_modeles()[1])


def shap_flux(i):
    if i not in S.shap:
        S.shap[i] = B.calcul_shap(EXPLAINER, S.df.loc[[i], COLS].astype(float))
    return S.shap[i]


def shap_if_flux(i):
    if i not in S.shap_if:
        S.shap_if[i] = B.calcul_shap_if(explainer_if(), S.df.loc[[i], COLS].astype(float))
    return S.shap_if[i]


@st.cache_resource
def reference():
    return B.charger_reference()


def domaine():
    """(taux de flux hors domaine, série par flux) pour le fichier en cours, ou (None, None) sans référence."""
    ref = reference()
    if ref is None or S.df is None:
        return None, None
    if S.get('_domaine_nom') != S.nom:
        S['_domaine'] = B.hors_domaine(S.df, ref)
        S['_domaine_nom'] = S.nom
    return S['_domaine']


@st.cache_data(ttl=15, show_spinner=False)
def _ia_disponible():
    return B.ollama_statut()[0]


def ia_ok():
    return _ia_disponible()


# ====================================================================== historique
ANCIENNES_CLES = {'date': 'Date', 'fichier': 'Fichier', 'flux': 'Flux', 'alertes': 'Alertes',
                  'anomalies IF': 'Anomalies', 'cas limites': 'À vérifier'}


def _normaliser(entree):
    """Convertit les entrées de l'ancien format (clés en minuscules, date ISO) vers le format actuel."""
    e2 = {ANCIENNES_CLES.get(k, k): v for k, v in entree.items()}
    try:
        e2['Date'] = datetime.strptime(e2['Date'], '%Y-%m-%d %H:%M').strftime('%d/%m/%Y %H:%M')
    except (KeyError, ValueError, TypeError):
        pass
    return {k: e2.get(k) for k in ('Date', 'Fichier', 'Flux', 'Alertes', 'Anomalies', 'À vérifier')}


def lire_historique():
    try:
        return [_normaliser(x) for x in json.loads(HISTO.read_text(encoding='utf-8'))]
    except Exception:
        return []


def ajouter_historique(nom, d):
    h = lire_historique()
    h.insert(0, {'Date': datetime.now().strftime('%d/%m/%Y %H:%M'), 'Fichier': nom, 'Flux': len(d),
                 'Alertes': int((d['verdict'] == 'Attack').sum()), 'Anomalies': int((d['IF'] == 'oui').sum()),
                 'À vérifier': int(d['limite'].sum())})
    try:
        HISTO.write_text(json.dumps(h[:200], ensure_ascii=False, indent=1), encoding='utf-8')
    except Exception:
        pass


# ====================================================================== callbacks
def aller(page, flux=None):
    S.page = page
    if flux is not None:
        S.flux = int(flux)


def charger(fichier, nom):
    rf, iso, _, cols, seuil = charger_modeles()
    try:
        d, msg = B.analyser(B.lire_csv(fichier), rf, iso, cols, seuil)
    except Exception as ex:
        d, msg = None, str(ex)
    S.update(nom=nom, df=d, msg=msg, redactions={}, conversation=[], shap={}, shap_if={}, consultes=[], flux=None,
             ordre=[])
    if d is not None:
        S.flux = int(d['proba'].idxmax())
        ajouter_historique(nom, d)


def cb_upload():
    f = S.get('upload')
    if f is not None:
        charger(f, f.name)


def cb_exemple():
    if S.get('exemple'):
        charger(DATA / S.exemple, S.exemple)


def cb_table():
    rows = S['table_flux'].selection.rows
    if rows and rows[0] < len(S.ordre):
        ouvrir_fiche(S.ordre[rows[0]])


def noter_consultation(i, comment):
    S.consultes = [c for c in S.consultes if c['flux'] != int(i)]
    S.consultes.insert(0, {'flux': int(i), 'comment': comment, 'heure': datetime.now().strftime('%H:%M')})


def ouvrir_fiche(i):
    S.flux = int(i)
    S['_fiche'] = int(i)
    noter_consultation(i, 'Fiche consultée')


# ====================================================================== petits composants
def e(x):
    return html.escape(str(x))


def pct(x):
    return f'{100 * float(x):.1f} %'.replace('.', ',')


def fmt(v):
    v = float(v)
    if v == int(v) or abs(v) >= 1000:
        return f'{v:,.0f}'.replace(',', ' ')
    return f'{v:.3f}'.rstrip('0').rstrip('.').replace('.', ',')


def badge(texte, genre):
    return f'<span class="badge {genre}">{texte}</span>'


def badge_verdict(v):
    return badge('Attaque', 'danger') if v == 'Attack' else badge('Normal', 'success')


def entete(cle):
    _, _, titre, sous = PAGES[cle]
    st.html(f'''<div class="entete"><div><h1>{titre}</h1><p>{sous}</p></div>
      <div class="profil"><div class="avatar">AS</div><div><div class="n">Analyste SOC</div>
      <div class="r">Centre de supervision</div></div></div></div>''')


def kpi(col, lib, val, sous='', genre=''):
    col.html(f'<div class="kpi {genre}"><div class="lib">{lib}</div><div class="val">{val}</div>'
             f'<div class="sous">{sous}</div></div>')


def boite(texte, genre='alerte'):
    st.html(f'<div class="{genre}">{texte}</div>')


def flux_courant():
    if S.df is None or S.flux is None or S.flux not in S.df.index:
        return None, None
    return S.flux, S.df.loc[S.flux]


def connexion(l):
    return (f"{e(l['Source IP'])}:{int(l['Source Port'])} → "
            f"{e(l['Destination IP'])}:{int(l['Destination Port'])}")


def besoin_donnees():
    with st.container(key='carte_vide'):
        st.markdown('#### Aucun fichier analysé')
        st.markdown('<span class="muted">Importez un fichier de flux réseau (format CICFlowMeter) '
                    'ou choisissez un exemple pour commencer.</span>', unsafe_allow_html=True)
        st.button('Importer un fichier', type='primary', on_click=aller, args=('detection',))


def theme_altair(ch, hauteur):
    return (ch.properties(height=hauteur, background='transparent')
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor='#475569', titleColor='#64748b', gridColor='#eef2f7', domainColor='#cbd5e1',
                            tickColor='#cbd5e1', labelFontSize=12, titleFontWeight=500, labelFont='Inter',
                            titleFont='Inter')
            .configure_legend(labelColor='#475569', orient='bottom', labelFont='Inter'))


def libelles(cols):
    """Noms lisibles (français) et uniques pour les graphiques."""
    noms = [B.nom_clair(c) for c in cols]
    noms = [n[0].upper() + n[1:] for n in noms]
    return [f'{n} ({c})' if noms.count(n) > 1 else n for n, c in zip(noms, cols)]


def tableau_facteurs(sv, i, n, positif, negatif):
    top = np.argsort(-np.abs(sv))[:n]
    cols = [COLS[j] for j in top]
    g = pd.DataFrame({'facteur': libelles(cols), 'variable': cols, 'contribution': sv[top],
                      'valeur': [float(S.df.loc[i, c]) for c in cols]})
    g['sens'] = np.where(g['contribution'] > 0, positif, negatif)
    return g


def facteurs(i, n):
    return tableau_facteurs(shap_flux(i), i, n, 'Vers attaque', 'Vers normal')


def facteurs_if(i, n):
    return tableau_facteurs(shap_if_flux(i), i, n, 'Rend le flux inhabituel', 'Rend le flux habituel')


def graphique(g, positif, negatif, titre_x):
    lim = float(np.abs(g['contribution']).max()) * 1.3 or 1
    base = alt.Chart(g).encode(y=alt.Y('facteur:N', sort=None, title=None,
                                       axis=alt.Axis(labelLimit=360, labelOverlap=False)))
    barres = base.mark_bar(cornerRadius=3, size=16).encode(
        x=alt.X('contribution:Q', title=titre_x, scale=alt.Scale(domain=[-lim, lim]), axis=alt.Axis(format='+.2f')),
        color=alt.Color('sens:N', scale=alt.Scale(domain=[positif, negatif], range=[ROUGE, BLEU]), title=None),
        tooltip=[alt.Tooltip('facteur:N', title='Caractéristique'), alt.Tooltip('variable:N', title='Variable'),
                 alt.Tooltip('valeur:Q', title='Valeur du flux'), alt.Tooltip('contribution:Q', format='+.4f')])
    txt_p = base.transform_filter('datum.contribution > 0').mark_text(align='left', dx=5, color='#334155',
                                                                       fontSize=11).encode(
        x='contribution:Q', text=alt.Text('contribution:Q', format='+.3f'))
    txt_n = base.transform_filter('datum.contribution <= 0').mark_text(align='right', dx=-5, color='#334155',
                                                                        fontSize=11).encode(
        x='contribution:Q', text=alt.Text('contribution:Q', format='+.3f'))
    zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='#94a3b8').encode(x='x:Q')
    return theme_altair(barres + txt_p + txt_n + zero, max(260, 30 * len(g)))


def html_resultat(i, l):
    attaque = l['verdict'] == 'Attack'
    p = float(l['proba'])
    return f'''<div class="resultat {'attaque' if attaque else 'normal'}">
      <div><div class="sur">Flux n° {i}</div>
        <div class="grand">{'Attaque détectée' if attaque else 'Trafic normal'}</div>
        <div class="conn">{connexion(l)}</div></div>
      <div class="conf"><div class="lib">Confiance du modèle</div><div class="val">{pct(p if attaque else 1 - p)}</div>
        <div class="niv">Niveau de confiance : {NIVEAU[l['confiance']].lower()}</div></div></div>'''


def html_details(l, titre='Détails de la classification'):
    attaque = l['verdict'] == 'Attack'
    lignes = [('Décision du modèle', badge_verdict(l['verdict'])),
              ("Probabilité d'attaque", pct(l['proba'])),
              ('Comportement du flux', badge('Inhabituel', 'warn') if l['IF'] == 'oui' else badge('Habituel', 'neutre')),
              ('Concordance des deux modèles', 'Oui' if l['accord RF/IF'] == 'oui' else 'Non'),
              ('Niveau de confiance', NIVEAU[l['confiance']]),
              ('Vérification humaine', badge('Recommandée', 'warn') if l['limite'] else 'Non nécessaire')]
    if 'Label' in l.index:
        juste = (l['Label'] != 'BENIGN') == attaque
        lignes.append(('Étiquette réelle', f"{e(l['Label'])} &nbsp;"
                       + (badge('Correctement classé', 'success') if juste else badge('Erreur de classification', 'danger'))))
    return (f'<div class="encart"><div class="t">{titre}</div><table class="tbl">'
            + ''.join(f'<tr><td class="k">{k}</td><td>{v}</td></tr>' for k, v in lignes) + '</table></div>')


# ====================================================================== assistant : contexte transmis à l'IA
REF_FLUX = re.compile(r"(?:flux|lignes?|rows?|n\s*°|num[ée]ros?|connexions?|#)\s*(?:n\s*°|num[ée]ro|#)?\s*(\d+)"
                      r"((?:\s*(?:,|et|and|&|ou)\s*(?:(?:le|la|les|flux|ligne)\s*)?#?\d+)*)", re.IGNORECASE)


def flux_cites(question, maxi=4):
    """Numéros de flux cités : « flux21 », « flux 21 », « ligne n°21 », « #21 », « lignes 21 et 42 »…"""
    nums = []
    for m in REF_FLUX.finditer(question):
        nums += [int(x) for x in re.findall(r'\d+', m.group(1) + m.group(2))]
    trouves, absents = [], []
    for n in dict.fromkeys(nums):
        (trouves if n in S.df.index else absents).append(n)
    return trouves[:maxi], absents


def resume_fichier():
    d = S.df
    att, ano = d[d['verdict'] == 'Attack'], d[d['IF'] == 'oui']
    lignes = [f"Fichier : {len(d)} flux, {len(att)} alertes du modèle principal, {len(ano)} flux inhabituels selon "
              f"le détecteur d'anomalies, {int(d['limite'].sum())} cas limites à vérifier, "
              f"{int((d['accord RF/IF'] == 'non').sum())} désaccords entre les deux modèles."]
    if len(att):
        lignes.append('Alertes les plus probables : ' + ', '.join(
            f"flux {i} ({pct(r.proba)})" for i, r in att.sort_values('proba', ascending=False).head(5).iterrows()))
    if len(ano):
        lignes.append('Flux les plus inhabituels : ' + ', '.join(
            f"flux {i}" for i in ano.sort_values('score_if', ascending=False).head(5).index))
    lim = d[d['limite']]
    if len(lim):
        lignes.append('Cas limites : ' + ', '.join(f'flux {i}' for i in lim.index[:8]))
    taux, _ = domaine()
    if taux is not None:
        lignes.append(f"Part des flux hors du domaine d'entraînement du modèle : {pct(taux)}"
                      + (' (décisions peu fiables sur ce fichier).' if taux >= 0.3 else '.'))
    if 'Label' in d.columns:
        juste = (d['Label'] != 'BENIGN') == (d['verdict'] == 'Attack')
        lignes.append('Étiquettes réelles : ' + ', '.join(f'{k} {v}' for k, v in d['Label'].value_counts().items())
                      + f" ; flux correctement classés : {pct(juste.mean())}.")
    return '\n'.join(lignes)


def contexte_flux(i):
    l = S.df.loc[i]
    rf = [f"  - {r.facteur} = {fmt(r.valeur)} ({r.sens.lower()})" for r in facteurs(i, 6).itertuples()]
    iso = [f"  - {r.facteur} = {fmt(r.valeur)} ({r.sens.lower()})" for r in facteurs_if(i, 5).itertuples()]
    faits = [f"FLUX {i} : {l['Source IP']}:{int(l['Source Port'])} -> {l['Destination IP']}:{int(l['Destination Port'])}",
             f"- Décision du modèle principal : {'ATTAQUE' if l['verdict'] == 'Attack' else 'NORMAL'} "
             f"(probabilité d'attaque {pct(l['proba'])}), confiance {NIVEAU[l['confiance']].lower()}"
             + (', cas limite à vérifier' if l['limite'] else ''),
             f"- Détecteur d'anomalies : flux {'INHABITUEL' if l['IF'] == 'oui' else 'habituel'} ; "
             f"les deux modèles {'sont d’accord' if l['accord RF/IF'] == 'oui' else 'ne sont pas d’accord'}",
             '- Facteurs de la décision du modèle principal :', *rf,
             "- Facteurs du détecteur d'anomalies :", *iso]
    if 'Label' in l.index:
        faits.append(f"- Étiquette réelle connue : {l['Label']}")
    return '\n'.join(faits)


def prompt_systeme(flux, absents):
    p = ("Tu es l'assistant d'un analyste SOC. Il analyse un fichier de flux réseau avec un système de détection "
         "explicable : un modèle principal décide « attaque » ou « normal » (sans préciser le type d'attaque), un "
         "détecteur d'anomalies indique si le flux est inhabituel par rapport au trafic normal, et pour chaque modèle "
         "on connaît les caractéristiques qui ont pesé dans la décision. Les numéros de flux sont ceux du tableau.\n\n"
         "Réponds en français, sur un ton formel et professionnel, en vouvoyant l'analyste, de façon claire et "
         "structurée, dans la forme qui convient à la question. Explique les notions techniques avec des mots simples.\n"
         "Règles importantes :\n"
         "- Fais une SYNTHÈSE : ne recopie pas les données ligne par ligne ; retiens les deux ou trois éléments qui "
         "expliquent le mieux la décision. Sauf demande contraire, réponds en 120 à 250 mots.\n"
         "- Appuie-toi uniquement sur les données ci-dessous pour les faits ; si une information n'y figure pas, "
         "dis-le simplement.\n"
         "- Ne qualifie pas une valeur d'« élevée » ou de « faible » : aucune valeur de référence n'est fournie. "
         "Explique plutôt dans quel sens chaque caractéristique a pesé (vers attaque ou vers normal).\n"
         "- Ne cite aucun type d'attaque, sauf l'étiquette réelle si elle est fournie pour ce flux.\n"
         "- Termine par une recommandation concrète pour l'analyste.\n\n"
         "=== RÉSUMÉ DU FICHIER ===\n" + resume_fichier())
    if flux:
        p += '\n\n=== FLUX CITÉS DANS LA QUESTION ===\n' + '\n\n'.join(contexte_flux(i) for i in flux)
    if absents:
        p += '\n\nAttention : ' + ', '.join(f'le flux {n}' for n in absents) + " n'existe pas dans ce fichier."
    return p


# ====================================================================== chargement
try:
    RF, ISO, EXPLAINER, COLS, SEUIL_IF = charger_modeles()
except Exception as ex:
    st.error(f'Impossible de charger les modèles de détection : {ex}')
    st.stop()

with st.sidebar:
    st.html(MARQUE)
    for cle, (lib, icone, _, _) in PAGES.items():
        st.button(lib, icon=icone, key=f'nav_{cle}', width='stretch',
                  type='primary' if S.page == cle else 'secondary', on_click=aller, args=(cle,))
    if S.df is not None:
        st.html(f'<div class="boite-fichier"><div class="t">Fichier en cours</div><b>{e(S.nom)}</b><br>'
                f'{len(S.df)} flux · {int((S.df["verdict"] == "Attack").sum())} alertes</div>')


# ====================================================================== pages
def page_detection():
    entete('detection')
    gauche, droite = st.columns([1, 1.9], gap='medium')
    with gauche, st.container(key='carte_upload'):
        st.html('<div class="titre">Importer un fichier</div>'
                '<div class="muted" style="margin-bottom:.6rem">Fichier CSV de flux réseau au format CICFlowMeter</div>')
        st.file_uploader('Fichier CSV', type='csv', key='upload', on_change=cb_upload, label_visibility='collapsed')
        exemples = sorted(p.name for p in DATA.glob('exemple_*.csv'))
        if exemples:
            st.html('<div class="muted" style="margin:.4rem 0 .3rem">Ou utiliser un exemple</div>')
            st.selectbox('Exemple', exemples, index=None, key='exemple', on_change=cb_exemple,
                         placeholder='Choisir un exemple', label_visibility='collapsed')

    with droite:
        if S.df is None:
            if S.msg:
                boite('Ce fichier ne peut pas être analysé : ' + e(S.msg))
            with st.container(key='carte_attente'):
                st.markdown('#### En attente de données')
                st.markdown('<span class="muted">Chaque flux du fichier est analysé par le modèle de détection et le '
                            "détecteur d'anomalies, puis expliqué caractéristique par caractéristique.</span>",
                            unsafe_allow_html=True)
            return
        boite(f'Analyse terminée : <b>{len(S.df)} flux</b> analysés dans <b>{e(S.nom)}</b>.', 'succes')
        if S.msg:
            boite(e(S.msg))
        taux, _ = domaine()
        if taux is not None and taux >= 0.3:
            boite(f'<b>Fichier hors domaine :</b> {pct(taux)} des flux diffèrent nettement des données '
                  "d'entraînement. Les décisions du modèle peuvent être peu fiables sur ce fichier : "
                  'vérifiez-les avant de les utiliser.')
        i, l = flux_courant()
        st.html(html_resultat(i, l))
        if l['limite']:
            boite('Cas limite : une vérification humaine est recommandée pour ce flux.')
        c1, c2, c3 = st.columns(3)
        c1.button('Voir la fiche complète', type='primary', on_click=ouvrir_fiche, args=(i,), width='stretch')
        c2.button('Facteurs de décision', on_click=aller, args=('shap',), width='stretch')
        c3.button("Interroger l'assistant", on_click=aller, args=('qwen',), width='stretch')

    if S.df is not None:
        st.write('')
        tableau_flux()


def tableau_flux():
    d = S.df
    with st.container(key='carte_table'):
        h, f = st.columns([1, 1.3])
        h.html('<div class="titre">Flux triés par niveau de risque</div>'
               '<div class="muted">Cliquez sur une ligne pour ouvrir la fiche du flux</div>')
        with f:
            st.segmented_control('Afficher', ['Tous', 'Alertes', 'Cas limites', 'Désaccords'], key='filtre',
                                 label_visibility='collapsed')
        vue = d
        if S.filtre == 'Alertes':
            vue = d[d['verdict'] == 'Attack']
        elif S.filtre == 'Cas limites':
            vue = d[d['limite']]
        elif S.filtre == 'Désaccords':
            vue = d[d['accord RF/IF'] == 'non']
        vue = vue.sort_values('proba', ascending=False)
        S.ordre = [int(x) for x in vue.index]
        table = pd.DataFrame({
            'N°': vue.index,
            'Source': vue['Source IP'].astype(str) + ':' + vue['Source Port'].astype(int).astype(str),
            'Destination': vue['Destination IP'].astype(str) + ':' + vue['Destination Port'].astype(int).astype(str),
            'Risque': vue['proba'],
            'Décision': np.where(vue['verdict'] == 'Attack', 'Attaque', 'Normal'),
            'Comportement': np.where(vue['IF'] == 'oui', 'Inhabituel', 'Habituel'),
            'Confiance': vue['confiance'].map(NIVEAU),
        })
        if 'Label' in vue.columns:
            table['Étiquette réelle'] = vue['Label']
        st.dataframe(table, hide_index=True, width='stretch', height=360, key='table_flux',
                     on_select=cb_table, selection_mode='single-row',
                     column_config={'Risque': st.column_config.ProgressColumn("Probabilité d'attaque", min_value=0,
                                                                              max_value=1, format='percent'),
                                    'N°': st.column_config.NumberColumn(width='small')})
        st.download_button('Exporter le tableau', table.to_csv(index=False).encode('utf-8'),
                           file_name='analyse_flux.csv', icon=':material/download:')


def page_dashboard():
    entete('dashboard')
    if S.df is None:
        besoin_donnees()
        return
    d = S.df
    n, alertes = len(d), int((d['verdict'] == 'Attack').sum())
    k = st.columns(5 if 'Label' in d.columns else 4)
    kpi(k[0], 'Flux analysés', n, e(S.nom))
    kpi(k[1], 'Alertes', alertes, f'{pct(alertes / n)} du trafic', 'danger' if alertes else '')
    kpi(k[2], 'Flux inhabituels', int((d['IF'] == 'oui').sum()), "selon le détecteur d'anomalies")
    kpi(k[3], 'À vérifier', int(d['limite'].sum()), 'cas limites', 'warn' if d['limite'].any() else '')
    taux, _ = domaine()
    if 'Label' in d.columns:
        kpi(k[4], 'Correctement classés', pct(((d['Label'] != 'BENIGN') == (d['verdict'] == 'Attack')).mean()),
            'selon les étiquettes réelles')
    if taux is not None and taux >= 0.3:
        boite(f'<b>Fichier hors domaine :</b> {pct(taux)} des flux diffèrent nettement des données '
              "d'entraînement : les indicateurs ci-dessus sont à interpréter avec prudence.")
    st.write('')

    g1, g2 = st.columns([1.5, 1], gap='medium')
    with g1, st.container(key='carte_histo'):
        st.html('<div class="titre">Répartition des probabilités d\'attaque</div>')
        h = d.assign(decision=np.where(d['verdict'] == 'Attack', 'Attaque', 'Normal'))
        ch = alt.Chart(h).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X('proba:Q', bin=alt.Bin(maxbins=20), title="Probabilité d'attaque", axis=alt.Axis(format='%')),
            y=alt.Y('count():Q', title='Nombre de flux'),
            color=alt.Color('decision:N', scale=alt.Scale(domain=['Attaque', 'Normal'], range=[ROUGE, BLEU]),
                            title=None))
        st.altair_chart(theme_altair(ch, 260), width='stretch')
    with g2, st.container(key='carte_donut'):
        if 'Label' in d.columns:
            st.html('<div class="titre">Types de trafic (étiquettes réelles)</div>')
            r = d['Label'].value_counts().rename_axis('type').reset_index(name='flux')
        else:
            st.html('<div class="titre">Répartition des décisions</div>')
            r = (pd.Series(np.where(d['verdict'] == 'Attack', 'Attaque', 'Normal')).value_counts()
                 .rename_axis('type').reset_index(name='flux'))
        ch = alt.Chart(r).mark_arc(innerRadius=62, stroke='#fff', strokeWidth=2).encode(
            theta='flux:Q', color=alt.Color('type:N', title=None, scale=alt.Scale(scheme='tableau10'),
                                            legend=alt.Legend(orient='right', labelLimit=150)),
            tooltip=[alt.Tooltip('type:N', title='Type'), alt.Tooltip('flux:Q', title='Flux')])
        st.altair_chart(theme_altair(ch, 260), width='stretch')

    with st.container(key='carte_top'):
        st.html('<div class="titre">Alertes prioritaires</div>')
        top = d[d['verdict'] == 'Attack'].sort_values('proba', ascending=False).head(6)
        if top.empty:
            st.markdown('<span class="muted">Aucune alerte dans ce fichier.</span>', unsafe_allow_html=True)
        for i, l in top.iterrows():
            c = st.columns([0.6, 2.6, 1.2, 1.3, 0.9], vertical_alignment='center')
            c[0].markdown(f'**{i}**')
            c[1].html(f'<span class="conn" style="font-family:ui-monospace,Consolas,monospace;font-size:.88rem">'
                      f'{connexion(l)}</span>')
            c[2].progress(float(l['proba']), text=pct(l['proba']))
            c[3].html(f"<span class='muted'>Confiance {NIVEAU[l['confiance']].lower()}</span>"
                      + (f"<br><span class='muted'>{e(l['Label'])}</span>" if 'Label' in l.index else ''))
            c[4].button('Ouvrir', key=f'ouvrir_{i}', on_click=ouvrir_fiche, args=(i,), width='stretch')


def page_shap():
    entete('shap')
    i, l = flux_courant()
    if l is None:
        besoin_donnees()
        return
    n = int(S.n_shap)
    g = facteurs(i, n)
    gauche, droite = st.columns([2.1, 1], gap='medium')
    with gauche, st.container(key='carte_shap'):
        st.html(f'<div class="titre">Facteurs de décision · flux n° {i} &nbsp;{badge_verdict(l["verdict"])}</div>'
                f'<div class="muted" style="margin-bottom:.6rem">Les {n} caractéristiques qui ont le plus pesé sur la '
                'décision du modèle</div>')
        st.altair_chart(graphique(g, 'Vers attaque', 'Vers normal', 'Contribution à la décision'), width='stretch')
    with droite:
        pos = g[g['contribution'] > 0]['facteur'].head(2).str.lower().tolist()
        neg = g[g['contribution'] < 0]['facteur'].head(2).str.lower().tolist()
        et = lambda xs: ' et '.join(f'<b>{e(x)}</b>' for x in xs)
        phrases = []
        if pos:
            phrases.append(f'{et(pos)} ont surtout orienté la décision vers une attaque')
        if neg:
            phrases.append(f'{et(neg)} ont plaidé en faveur d\'un trafic normal')
        texte = ('Pour ce flux, ' + ', tandis que '.join(phrases) + '.') if phrases else 'Aucun facteur marquant.'
        st.html(f'<div class="encart"><div class="t">Interprétation</div>{texte}</div>')
        st.html('<div class="encart"><div class="t">Comment lire ce graphique</div>Une barre rouge augmente la '
                'probabilité d\'attaque, une barre bleue la diminue. Plus la barre est longue, plus la '
                'caractéristique a compté pour <i>ce</i> flux. Ces contributions reconstituent exactement la '
                'probabilité calculée par le modèle.</div>')
        st.button('Voir la fiche complète', type='primary', on_click=ouvrir_fiche, args=(i,), width='stretch')


def page_qwen():
    entete('qwen')
    if S.df is None:
        besoin_donnees()
        return
    dispo = ia_ok()
    chat = S.conversation

    with st.container(key='carte_question'):
        st.html('<div class="titre">Votre question</div><div class="muted" style="margin-bottom:.7rem">'
                'Formulez votre demande en langage naturel. Vous pouvez citer un ou plusieurs flux par leur numéro, '
                'par exemple : « Expliquez le flux 21 », « Pourquoi le flux 8 est-il considéré comme inhabituel ? » '
                'ou « Quels flux nécessitent une vérification prioritaire ? »</div>')
        with st.form('form_question', clear_on_submit=True, border=False):
            texte = st.text_area('Question', placeholder="Saisissez votre question concernant l'analyse…",
                                 height=100, label_visibility='collapsed', disabled=not dispo)
            c1, _ = st.columns([1, 4])
            envoyer = c1.form_submit_button('Envoyer', type='primary', width='stretch', disabled=not dispo)
        if chat:
            st.button('Nouvelle conversation', icon=':material/add:', on_click=lambda: S.update(conversation=[]))
    if not dispo:
        boite("L'assistant est momentanément indisponible. Veuillez réessayer dans quelques instants.", 'info')

    question = texte.strip() if envoyer and texte and texte.strip() else None
    if question:
        flux, absents = flux_cites(question)
        for n in flux:
            noter_consultation(n, "Question posée à l'assistant")
        messages = ([{'role': 'system', 'content': prompt_systeme(flux, absents)}]
                    + [{'role': m['role'], 'content': m['content']} for m in chat[-8:]]
                    + [{'role': 'user', 'content': question}])
        st.html(f'<div class="question-posee"><div>{e(question)}</div></div>')
        with st.container(key='carte_reponse_live'):
            st.html('<div class="reponse-lib">Réponse de l\'assistant</div>')
            reponse = st.write_stream(B.discuter(messages, temperature=0.3))
        chat += [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': reponse}]
        anciens = chat[:-2]
    else:
        anciens = chat

    paires = [(anciens[k]['content'], anciens[k + 1]['content']) for k in range(0, len(anciens) - 1, 2)]
    if paires and question:
        st.html('<div class="muted" style="margin:1.6rem 0 .2rem">Échanges précédents</div>')
    for n, (q, r) in enumerate(reversed(paires)):
        st.html(f'<div class="question-posee"><div>{e(q)}</div></div>')
        with st.container(key=f'carte_rep_{n}'):
            st.html('<div class="reponse-lib">Réponse de l\'assistant</div>')
            st.markdown(r)


def page_historique():
    entete('historique')
    with st.container(key='carte_histo_fichiers'):
        st.html('<div class="titre">Fichiers analysés</div>')
        h = lire_historique()
        if h:
            t = pd.DataFrame(h)
            t['_tri'] = pd.to_datetime(t['Date'], format='%d/%m/%Y %H:%M', errors='coerce')
            t = t.sort_values('_tri', ascending=False).drop(columns='_tri')
            st.dataframe(t, hide_index=True, width='stretch', height=min(420, 38 + 35 * len(t)),
                         column_config={'Date': st.column_config.TextColumn('Date', width='small'),
                                        'Fichier': st.column_config.TextColumn('Fichier', width='large'),
                                        'Flux': st.column_config.NumberColumn('Flux', width='small'),
                                        'Alertes': st.column_config.NumberColumn('Alertes', width='small'),
                                        'Anomalies': st.column_config.NumberColumn('Flux inhabituels', width='small'),
                                        'À vérifier': st.column_config.NumberColumn('À vérifier', width='small')})
        else:
            st.markdown('<span class="muted">Aucune analyse enregistrée.</span>', unsafe_allow_html=True)
    st.write('')
    with st.container(key='carte_histo_flux'):
        st.html('<div class="titre">Flux consultés pendant cette session</div>')
        vus = [c for c in S.consultes if S.df is not None and c['flux'] in S.df.index]
        if not vus:
            st.markdown('<span class="muted">Aucun flux consulté pour l\'instant.</span>', unsafe_allow_html=True)
        else:
            c = st.columns([0.5, 0.6, 1, 2.4, 1.6, 0.9])
            for col, t in zip(c, ['Heure', 'N°', 'Décision', 'Connexion', 'Consultation', '']):
                col.html(f'<span class="muted" style="font-size:.78rem;font-weight:600">{t}</span>')
        for v in vus:
            i, l = v['flux'], S.df.loc[v['flux']]
            c = st.columns([0.5, 0.6, 1, 2.4, 1.6, 0.9], vertical_alignment='center')
            c[0].html(f'<span class="muted">{v["heure"]}</span>')
            c[1].markdown(f'**{i}**')
            c[2].html(badge_verdict(l['verdict']))
            c[3].html(f'<span style="font-family:ui-monospace,Consolas,monospace;font-size:.86rem">{connexion(l)}</span>')
            c[4].html(f'<span class="muted">{v["comment"]}</span>')
            c[5].button('Ouvrir', key=f'h_{i}', on_click=ouvrir_fiche, args=(i,), width='stretch')


def page_parametres():
    entete('parametres')
    c1, c2 = st.columns(2, gap='medium')
    with c1, st.container(key='carte_param_aff'):
        st.html('<div class="titre">Affichage</div>')
        st.slider('Nombre de facteurs affichés dans les explications', 5, 20, key='n_shap')
    with c2, st.container(key='carte_param_hist'):
        st.html('<div class="titre">Historique</div><div class="muted" style="margin-bottom:.6rem">'
                'Supprime la liste des fichiers déjà analysés.</div>')
        if st.button("Vider l'historique"):
            try:
                HISTO.unlink(missing_ok=True)
                st.toast('Historique vidé')
            except Exception:
                st.toast("Impossible de vider l'historique")


# ====================================================================== fiche d'un flux (fenêtre)
def afficher_redaction(r):
    st.html('<div class="redaction"><div class="qui">Explication</div>' + e(r['texte']).replace('\n', '<br>')
            + '</div>')


@st.dialog('Fiche du flux', width='large')
def fiche(i):
    l = S.df.loc[i]
    st.html(html_resultat(i, l))
    if l['limite']:
        boite('Cas limite : une vérification humaine est recommandée.')
    _, hd = domaine()
    if hd is not None and bool(hd.get(i, False)):
        boite('Ce flux sort du domaine connu du modèle : sa décision est à vérifier, même si la confiance '
              'affichée est élevée.')
    t = st.tabs(['Explication', 'Classification', 'Facteurs de décision', 'Comportement inhabituel', 'Données brutes'])
    zone_texte = t[0].container()
    with t[1]:
        st.html(html_details(l))
    with t[2]:
        st.caption('Rouge : oriente vers une attaque · bleu : oriente vers un trafic normal')
        st.altair_chart(graphique(facteurs(i, 10), 'Vers attaque', 'Vers normal', 'Contribution à la décision'),
                        width='stretch')
    with t[3]:
        st.caption("Ce qui rend ce flux plus ou moins inhabituel par rapport au trafic normal "
                   f"(verdict : {'inhabituel' if l['IF'] == 'oui' else 'habituel'})")
        st.altair_chart(graphique(facteurs_if(i, 10), 'Rend le flux inhabituel', 'Rend le flux habituel',
                                  "Contribution à l'anomalie"), width='stretch')
    with t[4]:
        champs = [c for c in ['Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Protocol',
                              'Timestamp'] if c in S.df.columns] + COLS
        brut = pd.DataFrame({'Caractéristique': champs, 'Valeur': [str(S.df.loc[i, c]) for c in champs]})
        st.dataframe(brut, hide_index=True, width='stretch', height=380)

    # l'explication est rédigée en dernier : les autres onglets restent consultables pendant ce temps
    with zone_texte:
        if i in S.redactions:
            afficher_redaction(S.redactions[i])
        elif not ia_ok():
            boite("L'explication rédigée est momentanément indisponible. Les autres onglets restent consultables.",
                  'info')
        else:
            with st.spinner("Rédaction de l'explication…"):
                try:
                    S.redactions[i] = B.rediger_explication(l, shap_flux(i), shap_if_flux(i), COLS)
                    afficher_redaction(S.redactions[i])
                except Exception:
                    boite("L'explication n'a pas pu être rédigée. Réessayez dans quelques instants.", 'info')
        c1, c2, _ = st.columns([1, 1.4, 1.6])
        if i in S.redactions and c1.button('Reformuler', icon=':material/refresh:', key='reform'):
            S.redactions.pop(i, None)
            st.rerun(scope='fragment')
        if c2.button("Poser une question à l'assistant", icon=':material/chat:', key='q_fiche'):
            aller('qwen', i)
            st.rerun()


{'dashboard': page_dashboard, 'detection': page_detection, 'shap': page_shap, 'qwen': page_qwen,
 'historique': page_historique, 'parametres': page_parametres}[S.page]()

if S.get('_fiche') is not None and S.df is not None and S['_fiche'] in S.df.index:
    fiche(S.pop('_fiche'))

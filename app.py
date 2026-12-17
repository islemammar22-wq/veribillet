import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from moteur import Assistant, VRAI, FAUX

st.set_page_config(page_title="VériBillet", page_icon="🔎", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1150px}
.hero{background:linear-gradient(120deg,#064e3b,#1e3a8a);border-radius:20px;padding:26px 32px;margin-bottom:18px}
.hero h1{margin:0;padding:0;font-size:2.2rem;color:#fff}.hero p{margin:6px 0 0;color:#cbd5e1}
.verdict{border-radius:18px;padding:22px 26px;border:1px solid;margin-bottom:14px}
.verdict .t{font-size:2rem;font-weight:800}.verdict .s{color:#cbd5e1}
.ok{background:#052e22;border-color:#34d399}.no{background:#3b0d14;border-color:#f87171}
.hu{background:#3a2a06;border-color:#fbbf24}
.chip{display:inline-block;background:#1e293b;border:1px solid #334155;border-radius:999px;padding:5px 14px;margin:3px;font-family:monospace}
[data-testid="stMetric"]{background:#111a2e;border:1px solid #1f2a44;border-radius:14px;padding:12px 16px}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def charger():
    return Assistant()


a = charger()
NOMS = {VRAI: "authentique", FAUX: "faux"}
CARTES = {0: ("ok", "✅ Billet accepté", "Les 5 billets les plus ressemblants sont authentiques."),
          1: ("no", "⛔ Billet rejeté", "Au moins 3 des 5 billets les plus ressemblants sont faux."),
          -1: ("hu", "🧑‍💼 À revoir par un opérateur", "La machine n'est pas assez sûre pour décider seule.")}
PROFILS = {0: ("Incertain", "Second contrôle (UV ou magnétique)"),
           1: ("À risque", "Contrôle renforcé, billet retenu et signalé si rejeté"),
           2: ("Plutôt sûr", "Traitement normal, contrôles par échantillon")}
STYLE = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
             margin=dict(l=10, r=10, t=30, b=10))

st.markdown('<div class="hero"><h1>🔎 VériBillet</h1><p>Assistant de contrôle des billets : il décide quand il est sûr, '
            'il passe la main quand il doute.</p></div>', unsafe_allow_html=True)


def pos_initiale():
    st.session_state.pos = int(np.random.choice(st.session_state.liste))


with st.sidebar:
    st.header("Choisir un billet")
    filtre = st.radio("Billets de test", ["Tous", "Faux seulement", "Authentiques seulement"])
    masque = np.ones(len(a.y_test), bool) if filtre == "Tous" else a.y_test.to_numpy() == (FAUX if "Faux" in filtre else VRAI)
    st.session_state.liste = np.flatnonzero(masque).tolist()
    if st.session_state.get("pos") not in st.session_state.liste:
        st.session_state.pos = st.session_state.liste[0]
    st.button("🎲 Billet au hasard", on_click=pos_initiale, width="stretch")
    pos = st.selectbox("Numéro", st.session_state.liste, key="pos")
    brut = a.X_test.iloc[pos]
    st.caption(f"Vérité connue : **{NOMS[int(a.y_test.iloc[pos])]}**")
    modifier = st.toggle("Modifier les mesures à la main")
    valeurs = {}
    for c in a.X.columns:
        manque = pd.isna(brut[c])
        defaut = float(a.X_train[c].median() if manque else brut[c])
        if modifier:
            valeurs[c] = st.slider(c, float(a.X[c].min()), float(a.X[c].max()), defaut, key=f"{c}_{pos}")
        else:
            valeurs[c] = brut[c]
            st.write(f"{c} : " + ("*manquante → médiane*" if manque else f"`{brut[c]:.2f}`"))

ligne = pd.DataFrame([valeurs])[a.X.columns].astype(float)
r = a.analyser(ligne)

onglet1, onglet2, onglet3 = st.tabs(["🔍 Analyse", "🥷 Attaque", "📊 Performance"])

with onglet1:
    g, d = st.columns([1.15, 1], gap="large")
    with g:
        classe, titre, texte = CARTES[r["decision"]]
        st.markdown(f'<div class="verdict {classe}"><div class="t">{titre}</div><div class="s">{texte}</div></div>',
                    unsafe_allow_html=True)
        nom, action = PROFILS[r["profil"]]
        st.subheader(f"Profil : {nom}")
        st.write(action)
        st.subheader("Explication")
        st.markdown("".join(f'<span class="chip">{x}</span>' for x in r["regles"]), unsafe_allow_html=True)
        st.caption(f"Règle simplifiée (arbre) → {NOMS[r['avis_arbre']]}. Elle aide à comprendre, "
                   "ce n'est pas le raisonnement exact du modèle.")
        attendu = {0: VRAI, 1: FAUX}.get(r["decision"])
        if attendu is not None and attendu != r["avis_arbre"]:
            st.warning("La règle simplifiée contredit la décision : à vérifier.")
    with d:
        p = 100 * r["proba"][FAUX]
        jauge = go.Figure(go.Indicator(mode="gauge+number", value=p, number={"suffix": " %"},
            title={"text": "Probabilité « faux »"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#e5e7eb", "thickness": .25},
                   "steps": [{"range": [0, 5], "color": "#065f46"}, {"range": [5, 50], "color": "#92400e"},
                             {"range": [50, 100], "color": "#7f1d1d"}]}))
        jauge.update_layout(height=320, **{**STYLE, "margin": dict(l=30, r=30, t=60, b=10)})
        st.plotly_chart(jauge, width="stretch")
        st.caption("Vert : accepter (≤ 5 %) · Orange : opérateur · Rouge : rejeter (≥ 50 %)")

with onglet2:
    st.subheader("Un faussaire peut-il tromper l'assistant ?")
    if int(a.y_test.iloc[pos]) != FAUX or modifier:
        st.info("Choisissez « Faux seulement » à gauche (sans modifier les mesures) pour lancer l'attaque.")
    elif r["decision"] == VRAI:
        st.error("Ce faux billet est déjà accepté, sans aucune retouche.")
    elif st.button("🥷 Attaquer ce billet", type="primary"):
        z2, taille = a.attaquer(r["z"])
        st.error(f"Accepté après une retouche de **{taille:.2f} écart-type**.")
        st.dataframe(pd.DataFrame({"mesure": a.X.columns, "avant (après imputation)": a.origine(r["z"]).round(2),
                                   "après retouche": a.origine(z2).round(2)}), hide_index=True, width="stretch")
        double = a.arbre.predict_proba(z2[None])[0]
        if 20 * double[FAUX] > 1:
            st.success("🛡️ Double verrou : la règle simplifiée refuse aussi d'accepter → envoyé à un opérateur.")
        else:
            st.warning("Le double verrou ne suffit pas ici : la règle simplifiée accepte aussi ce billet.")
        st.caption("Démonstration sur des mesures, pas sur un billet physique. L'attaque vise le modèle actuel "
                   "et suppose que le faussaire le connaît.")

with onglet3:
    res = a.bilan_test()
    assistant, manuel = res["Assistant avec opérateur"], res["Tout à la main"]
    m = st.columns(4)
    m[0].metric("Économie", f"{100 * (1 - assistant['cout_total'] / manuel['cout_total']):.0f} %")
    m[1].metric(f"Coût total (manuel : {manuel['cout_total']:.0f})", f"{assistant['cout_total']:.0f}")
    m[2].metric("Vers l'opérateur", assistant["nb_revus"])
    m[3].metric("Erreurs sans humain", assistant["nb_erreurs_auto"])
    g, d = st.columns(2)
    with g:
        fig = go.Figure(go.Bar(x=list(res), y=[v["cout_total"] for v in res.values()],
                               text=[f"{v['cout_total']:.0f}" for v in res.values()], textposition="outside",
                               marker_color=["#f87171", "#fbbf24", "#60a5fa", "#34d399"]))
        fig.update_layout(title="Coût des 4 stratégies (échelle log)", yaxis_type="log", **{**STYLE, "margin": dict(t=50)})
        st.plotly_chart(fig, width="stretch")
    with d:
        der = a.derive()
        fig = go.Figure(go.Scatter(x=list(der), y=[v["cout_total"] for v in der.values()], mode="lines+markers",
                                   line=dict(color="#34d399", width=3), marker=dict(size=10)))
        fig.add_hline(y=manuel["cout_total"], line_dash="dash", line_color="#fbbf24",
                      annotation_text="tout à la main")
        fig.update_layout(title="Quand les mesures se dégradent", xaxis_title="bruit ajouté", **{**STYLE, "margin": dict(t=50)})
        st.plotly_chart(fig, width="stretch")

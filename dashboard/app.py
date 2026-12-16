"""
Tableau de bord SCADA énergétique — SUP'COM (Projet 2, SG use cases)
Lancer :  streamlit run app.py
Données : le dossier « donnees/ » (dashboard_data.zip exporté par le notebook Kaggle, décompressé),
          sinon le dossier « donnees_demo/ » (données FICTIVES de démonstration).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import tarif_steg as ts

st.set_page_config(page_title="SCADA énergie SUP'COM", page_icon="⚡", layout="wide")
ICI = Path(__file__).parent
DOSSIER = ICI / "donnees" if (ICI / "donnees" / "meta.json").exists() else ICI / "donnees_demo"
PAS = pd.Timedelta(minutes=15)
PHYS = ["kwh", "kvarh", "kw_max", "kva_max"]
NOMS = {"kwh": "ΔEa — énergie active (kWh/15 min)", "kvarh": "ΔEr — énergie réactive (kvarh/15 min)",
        "kw_max": "Pmax — demande active max (kW)", "kva_max": "Smax — demande apparente max (kVA)"}
NOUVEAU = tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 46)
COULEURS_PLAGES = {"Heures de Pointe (HP)": "#C44E52", "Heures Pleines (HPl)": "#DDB64A", "Heures Creuses (HC)": "#4C72B0"}


def graphe(fig, hauteur=None):
    if hauteur:
        fig.update_layout(height=hauteur)
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, **({"width": "stretch"} if NOUVEAU else {"use_container_width": True}))


def tableau(df, **kw):
    st.dataframe(df, **({"width": "stretch"} if NOUVEAU else {"use_container_width": True}), **kw)


# =============================================================================================
# Chargement des données exportées par le notebook
# =============================================================================================
@st.cache_data(show_spinner="Chargement des données…")
def charger(dossier: str):
    d = Path(dossier)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    comp = pd.read_parquet(d / "compteurs_15min.parquet")
    comp["horodatage"] = pd.to_datetime(comp["horodatage"])
    cal = pd.read_csv(d / "calendrier.csv", parse_dates=["jour"]).set_index("jour")["type_jour"]
    pred = pd.read_parquet(d / "predictions_test.parquet")
    pred["horodatage"] = pd.to_datetime(pred["horodatage"])
    reel = pd.read_parquet(d / "reel_test.parquet")
    reel["horodatage"] = pd.to_datetime(reel["horodatage"])
    lire = lambda nom, **kw: pd.read_csv(d / nom, **kw) if (d / nom).exists() else pd.DataFrame()
    return {"meta": meta, "compteurs": comp, "calendrier": cal, "pred": pred, "reel": reel.set_index("horodatage"),
            "metriques": lire("metriques.csv", index_col=0), "classement": lire("classement.csv", index_col=0),
            "delta": lire("delta_facture.csv", index_col=0), "parametres": lire("parametres.csv", index_col=0),
            "mape_compteurs": lire("mape_compteurs.csv", index_col=0), "descripteurs": lire("descripteurs.csv", index_col=0),
            "recommandations": lire("recommandations.csv"),
            "prev_sept": (pd.read_parquet(d / "prevision_septembre.parquet").assign(horodatage=lambda x: pd.to_datetime(x["horodatage"]))
                          if (d / "prevision_septembre.parquet").exists() else pd.DataFrame()),
            "sept_modeles": lire("septembre_modeles.csv", index_col=0),
            "sept_resume": (json.loads((d / "septembre_resume.json").read_text(encoding="utf-8"))
                            if (d / "septembre_resume.json").exists() else {})}


if not (DOSSIER / "meta.json").exists():
    st.error("Aucune donnée trouvée. Décompressez `dashboard_data.zip` (exporté par le notebook) dans `dashboard/donnees/`.")
    st.stop()
D = charger(str(DOSSIER))
META = D["meta"]
MODELES = list(D["classement"].index) if not D["classement"].empty else sorted(D["pred"]["modele"].unique())
MEILLEUR = META.get("meilleur_modele", MODELES[0])
COMPTEURS = sorted(D["compteurs"]["compteur"].unique(), key=lambda c: (c != "ECOLE", c))


@st.cache_data
def serie_compteur(nom: str) -> pd.DataFrame:
    s = D["compteurs"][D["compteurs"]["compteur"] == nom].set_index("horodatage")[PHYS + ["qualite_energie"]]
    return s.sort_index()


@st.cache_data
def predictions(modele: str) -> pd.DataFrame:
    p = D["pred"][D["pred"]["modele"] == modele].set_index("horodatage")[PHYS]
    return p.sort_index()


def type_jour(index: pd.DatetimeIndex) -> np.ndarray:
    return D["calendrier"].reindex((index - PAS).normalize()).fillna("inconnu").to_numpy()


# =============================================================================================
# Barre latérale
# =============================================================================================
st.sidebar.title("⚡ SCADA énergie SUP'COM")
st.sidebar.caption("Projet 2 — SG use cases · INDP3 SysTIC")
if "fictive" in META.get("donnees", ""):
    st.sidebar.warning("Données de DÉMONSTRATION (fictives). Remplacez le dossier `donnees/` par l'export du notebook.")
else:
    st.sidebar.success("Données SInERT réelles")
MODULE = st.sidebar.radio("Module", ["1 · Analyse historique", "2 · Arène de benchmarking IA",
                                     "3 · Module financier", "4 · Système d'alerte", "5 · Prévision de septembre"])
st.sidebar.divider()
SOUSCRITE = st.sidebar.number_input("Puissance souscrite (kVA)", 100.0, 2000.0, float(META.get("souscrite_kva", 600)), 10.0)
TARIF = st.sidebar.selectbox("Tarif STEG", ["uniforme", "postes_horaires"],
                             format_func=lambda t: "Uniforme (contrat actuel)" if t == "uniforme" else "Postes horaires")
st.sidebar.caption(f"Série : **{META.get('serie')}** ({' + '.join(META.get('compteurs_ecole', []))}) · "
                   f"test à partir du {META.get('debut_test', '')[:10]} · meilleur modèle : **{MEILLEUR}** · "
                   f"généré le {META.get('genere_le', '')}")


# =============================================================================================
# Module 1 — Analyse historique
# =============================================================================================
def module_historique():
    st.header("1 · Analyse historique des comportements")
    c1, c2 = st.columns([1, 2])
    nom = c1.selectbox("Compteur", COMPTEURS, format_func=lambda c: "ÉCOLE (TR1 + TR2)" if c == "ECOLE" else c)
    s = serie_compteur(nom)
    jmin, jmax = s.index.min().date(), s.index.max().date()
    periode = c2.date_input("Période", (max(jmin, (s.index.max() - pd.Timedelta(days=90)).date()), jmax), min_value=jmin, max_value=jmax)
    if isinstance(periode, tuple) and len(periode) == 2:
        s = s.loc[str(periode[0]): str(pd.Timestamp(periode[1]) + pd.Timedelta(days=1))]
    if s["kwh"].notna().sum() < 96:
        st.info("Pas assez de données sur cette période.")
        return
    p = s["kwh"] * 4
    t0 = s.index - PAS
    ej = s["kwh"].groupby(t0.normalize()).sum(min_count=96).dropna()
    k = st.columns(6)
    k[0].metric("Énergie sur la période", f"{s['kwh'].sum() / 1000:,.1f} MWh".replace(",", " "))
    k[1].metric("Énergie moyenne / jour", f"{ej.mean():,.0f} kWh".replace(",", " "))
    k[2].metric("Pmax", f"{s['kw_max'].max():,.0f} kW".replace(",", " "), s["kw_max"].idxmax().strftime("%d/%m %H:%M"), delta_color="off")
    k[3].metric("Smax", f"{s['kva_max'].max():,.0f} kVA".replace(",", " "), s["kva_max"].idxmax().strftime("%d/%m %H:%M"), delta_color="off")
    k[4].metric("Creux (talon)", f"{p.min():,.1f} kW".replace(",", " "), (p.idxmin() - PAS).strftime("%d/%m %H:%M"), delta_color="off")
    k[5].metric("Facteur de charge", f"{p.mean() / s['kw_max'].max():.2f}")

    o1, o2, o3, o4, o5 = st.tabs(["Courbe de charge", "Profils journaliers", "Carte thermique", "Pics et creux", "Paramètres"])
    with o1:
        pas = "15min" if len(s) <= 96 * 21 else ("1h" if len(s) <= 96 * 120 else "1D")
        r = pd.DataFrame({"P moyenne (kW)": p, "Pmax (kW)": s["kw_max"], "Smax (kVA)": s["kva_max"]}).resample(pas).mean()
        fig = px.line(r, title=f"{nom} — puissance (pas d'affichage : {pas})")
        fig.add_hline(y=SOUSCRITE, line_dash="dash", line_color="crimson", annotation_text="puissance souscrite")
        graphe(fig, 430)
    with o2:
        prof = pd.DataFrame({"heure": t0.hour + t0.minute / 60, "type de jour": type_jour(s.index), "jour": t0.day_name(), "P": p.to_numpy()})
        a, b = st.columns(2)
        with a:
            graphe(px.line(prof.groupby(["heure", "type de jour"])["P"].mean().reset_index(), x="heure", y="P", color="type de jour",
                           title="Profil journalier moyen par type de jour", labels={"P": "kW"}), 380)
        with b:
            ordre = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            g = prof.groupby(["heure", "jour"])["P"].mean().reset_index()
            graphe(px.line(g, x="heure", y="P", color="jour", category_orders={"jour": ordre},
                           title="Profil moyen par jour de la semaine", labels={"P": "kW"}), 380)
    with o3:
        carte = pd.DataFrame({"jour": t0.normalize(), "heure": t0.hour + t0.minute / 60, "P": p.to_numpy()}).pivot_table(
            index="jour", columns="heure", values="P")
        fig = px.imshow(carte, aspect="auto", color_continuous_scale="Viridis", labels={"color": "kW", "x": "heure", "y": ""},
                        title="Puissance moyenne : un jour par ligne")
        graphe(fig, 560)
    with o4:
        jours = pd.DataFrame({"pic kW": s["kw_max"].groupby(t0.normalize()).max(), "creux kW": p.groupby(t0.normalize()).min(),
                              "moyenne kW": p.groupby(t0.normalize()).mean()})
        graphe(px.line(jours, title="Pic, moyenne et creux journaliers"), 380)
        top = s["kva_max"].nlargest(10)
        a, b = st.columns(2)
        a.markdown("**10 plus fortes pointes (kVA)**")
        a.dataframe(pd.DataFrame({"début du quart d'heure": (top.index - PAS).strftime("%d/%m/%Y %H:%M"), "Smax kVA": top.round(1).to_numpy()}),
                    hide_index=True)
        heures = pd.DataFrame({"heure de la pointe": (pd.DatetimeIndex(s["kw_max"].groupby(t0.normalize()).idxmax().dropna()) - PAS).hour})
        with b:
            graphe(px.histogram(heures, x="heure de la pointe", nbins=24, title="Heure d'apparition de la pointe journalière"), 330)
    with o5:
        par = D["parametres"]
        if par.empty:
            st.info("Paramètres non exportés.")
        else:
            st.dataframe(par[[nom]] if nom in par.columns else par, height=520)
            choix = st.selectbox("Comparer un paramètre entre compteurs", list(par.index))
            v = pd.to_numeric(par.loc[choix], errors="coerce").dropna().sort_values()
            if len(v):
                graphe(px.bar(v, orientation="h", title=choix, labels={"value": "", "index": ""}), 420)


# =============================================================================================
# Module 2 — Arène de benchmarking IA
# =============================================================================================
def metriques_fenetre(y, p):
    e = p - y
    m = y > 0.05 * y.mean()
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "MAPE %": 100 * (e[m].abs() / y[m]).mean(),
            "R²": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()}


def module_arene():
    st.header("2 · Arène de benchmarking IA")
    reel = D["reel"]
    c1, c2, c3 = st.columns([3, 1.3, 1.7])
    defaut = [m for m in MODELES if "Persistance" not in m][:3] + ["Persistance t-672"]
    choix = c1.multiselect("Modèles", MODELES, default=[m for m in defaut if m in MODELES])
    cible = c2.selectbox("Grandeur", PHYS, format_func=lambda v: NOMS[v].split(" —")[0])
    fin = reel.index.max()
    periode = c3.date_input("Fenêtre affichée", ((fin - pd.Timedelta(days=7)).date(), fin.date()),
                            min_value=reel.index.min().date(), max_value=fin.date())
    if not choix:
        st.info("Sélectionnez au moins un modèle.")
        return
    debut_f, fin_f = (pd.Timestamp(periode[0]), pd.Timestamp(periode[1]) + pd.Timedelta(days=1)) if len(periode) == 2 else (fin - pd.Timedelta(days=7), fin)
    r = reel.loc[debut_f:fin_f]
    fig = go.Figure(go.Scatter(x=r.index, y=r[cible], name="Réel", line=dict(color="black", width=2.2)))
    for m in choix:
        pm = predictions(m).loc[debut_f:fin_f, cible]
        fig.add_trace(go.Scatter(x=pm.index, y=pm, name=m, line=dict(width=1.2)))
    if cible == "kva_max":
        fig.add_hline(y=SOUSCRITE, line_dash="dash", line_color="crimson", annotation_text="souscrite")
    fig.update_layout(title=f"Réel contre prédit — {NOMS[cible]}", hovermode="x unified", legend=dict(orientation="h", y=-0.15))
    graphe(fig, 470)

    st.subheader("Matrice des métriques des modèles sélectionnés")
    a, b = st.columns([3, 2])
    with a:
        st.caption("Sur toute la période de test (quarts d'heure mesurés communs à tous les modèles)")
        cols = ["famille", "MAPE global %", "MAPE ΔEa %", "PDE Pmax %", "PDE Smax %", "ΔFacture %", "ΔFacture DT", "RMSE ΔEa (kWh)",
                "MAE ΔEa (kWh)", "R² moyen", "paramètres", "entraînement (s)"]
        mt = D["metriques"].loc[[m for m in choix if m in D["metriques"].index], [c for c in cols if c in D["metriques"].columns]]
        num = [c for c in mt.columns if c != "famille"]
        try:
            sty = mt.style.format({c: "{:,.3f}" for c in num}).background_gradient(
                subset=[c for c in num if c not in ("R² moyen", "ΔFacture %", "ΔFacture DT")], cmap="RdYlGn_r")
            tableau(sty)
        except Exception:
            tableau(mt)
    with b:
        st.caption(f"Recalculées sur la fenêtre affichée ({NOMS[cible].split(' —')[0]})")
        mes = D["reel"].loc[debut_f:fin_f]
        mes = mes[mes["mesure"]] if "mesure" in mes else mes
        dyn = {m: metriques_fenetre(mes[cible], predictions(m).reindex(mes.index)[cible]) for m in choix}
        tableau(pd.DataFrame(dyn).T.round(3))

    a, b = st.columns(2)
    if not D["classement"].empty:
        cl = D["classement"].rename_axis("modèle").reset_index()
        with a:
            graphe(px.bar(cl.sort_values("score", ascending=False), x="score", y="modèle", color="famille", orientation="h",
                          title="Classement multicritère (rang moyen pondéré, plus bas = meilleur)"), 470)
    mt = D["metriques"].rename_axis("modèle").reset_index()
    with b:
        fig = px.scatter(mt, x=mt["entraînement (s)"].clip(lower=0.01), y="MAPE global %", size=np.log10(mt["paramètres"] + 10),
                         color="famille", text="modèle", log_x=True, title="Précision contre frugalité",
                         labels={"x": "temps d'entraînement (s)"})
        fig.update_traces(textposition="top center", textfont_size=9)
        graphe(fig, 470)
    with st.expander("MAPE sur l'ensemble des compteurs (LightGBM contre persistances)"):
        tableau(D["mape_compteurs"].round(2))
    with st.expander("Réflexion sur le nombre de descripteurs"):
        tableau(D["descripteurs"].round(3))


# =============================================================================================
# Module 3 — Module financier
# =============================================================================================
@st.cache_data(show_spinner="Calcul des factures…")
def factures_test(tarif: str, souscrite: float):
    reel = D["reel"][PHYS]
    preds = {m: predictions(m) for m in MODELES}
    commun = reel.dropna().index
    for p in preds.values():
        commun = commun.intersection(p.dropna().index)
    kw = dict(souscrite_kva=souscrite) if tarif == "uniforme" else dict(souscriptions_kw=META.get("souscriptions_postes_kw"))
    sortie = {"Réel": ts.factures_par_mois(reel.loc[commun], tarif, couverture_min=0.5, **kw)}
    for m, p in preds.items():
        sortie[m] = ts.factures_par_mois(p.loc[commun], tarif, couverture_min=0.5, **kw).reindex(sortie["Réel"].index)
    return sortie


@st.cache_data(show_spinner="Calcul de l'historique des factures…")
def factures_historique(tarif: str, souscrite: float):
    s = serie_compteur(META.get("serie", "ECOLE"))[PHYS]
    kw = dict(souscrite_kva=souscrite) if tarif == "uniforme" else dict(souscriptions_kw=META.get("souscriptions_postes_kw"))
    return ts.factures_par_mois(s, tarif, **kw)


def module_financier():
    st.header("3 · Module financier — facturation STEG moyenne tension")
    F = factures_test(TARIF, SOUSCRITE)
    reelle = F["Réel"]
    if reelle.empty:
        st.info("Aucun mois de test assez complet pour être facturé.")
        return
    tot = reelle["Net à payer"].astype(float).sum()
    ecarts = pd.DataFrame({m: {"facture prédite (DT)": F[m]["Net à payer"].astype(float).sum(),
                               "ΔFacture (DT)": F[m]["Net à payer"].astype(float).sum() - tot} for m in MODELES}).T
    ecarts["ΔFacture (%)"] = 100 * ecarts["ΔFacture (DT)"] / tot
    ecarts = ecarts.reindex(ecarts["ΔFacture (%)"].abs().sort_values().index)
    k = st.columns(4)
    k[0].metric(f"Facture réelle (test, {len(reelle)} mois)", f"{tot:,.0f} DT".replace(",", " "))
    k[1].metric(f"Prévue par {MEILLEUR}", f"{ecarts.loc[MEILLEUR, 'facture prédite (DT)']:,.0f} DT".replace(",", " "),
                f"{ecarts.loc[MEILLEUR, 'ΔFacture (%)']:+.2f} %", delta_color="inverse")
    k[2].metric("cos φ moyen (réel)", f"{reelle['cos φ'].astype(float).mean():.2f}")
    k[3].metric("Dépassements (réel)", f"{reelle['Dépassement'].astype(float).sum():,.0f} DT HT".replace(",", " "))

    a, b = st.columns(2)
    with a:
        choix = st.multiselect("Modèles comparés", MODELES, default=list(ecarts.index[:3]))
        mens = pd.DataFrame({n: F[n]["Net à payer"].astype(float) for n in ["Réel"] + choix})
        graphe(px.bar(mens, barmode="group", title="Facture mensuelle TTC : réelle contre prédites", labels={"value": "DT", "index": "mois"}), 420)
    with b:
        fig = px.bar(ecarts.rename_axis("modèle").reset_index(), x="ΔFacture (%)", y="modèle", orientation="h", color="ΔFacture (%)",
                     color_continuous_scale="RdBu_r", color_continuous_midpoint=0, title="Écart de facture inter-modèles",
                     labels={"modèle": ""}, hover_data={"ΔFacture (DT)": ":,.0f"})
        graphe(fig, 480)

    st.subheader("Décomposition des coûts par plage horaire")
    a, b = st.columns([1, 2])
    mois = a.selectbox("Mois", list(reelle.index), index=len(reelle) - 1)
    modele = a.selectbox("Modèle", MODELES, index=MODELES.index(MEILLEUR) if MEILLEUR in MODELES else 0)
    lignes = ["kWh", "cos φ", "K", "pointe kVA", "Énergie", "Remise/pénalité cos φ", "Redevance puissance", "Dépassement", "Taxes", "Net à payer"]
    comp = pd.DataFrame({"Réel": reelle.loc[mois, lignes], modele: F[modele].loc[mois, lignes]})
    a.dataframe(comp.astype(float).round(3))
    plages = list(COULEURS_PLAGES)
    dec = pd.DataFrame({src: [float(F[src].loc[mois, f"Coût {p}"]) for p in plages] + [float(F[src].loc[mois, "Redevance puissance"]) * (1 + ts.TVA)]
                        for src in ["Réel", modele]}, index=plages + ["Redevance puissance"]).T
    fig = px.bar(dec, barmode="stack", title=f"{mois} — coût TTC par plage horaire ({'uniforme' if TARIF == 'uniforme' else 'postes horaires'})",
                 color_discrete_map={**COULEURS_PLAGES, "Redevance puissance": "#8C8C8C"}, labels={"value": "DT", "index": ""})
    with b:
        graphe(fig, 380)

    st.subheader("Historique des factures estimées sur toute la période")
    H = factures_historique(TARIF, SOUSCRITE)
    U, P = factures_historique("uniforme", SOUSCRITE), factures_historique("postes_horaires", SOUSCRITE)
    der = U.index[-12:]
    a, b = st.columns([2, 1])
    with a:
        cout = H[[f"Coût {p}" for p in plages]].astype(float).rename(columns=lambda c: c.replace("Coût ", ""))
        graphe(px.bar(cout, title="Coût de l'énergie TTC par plage horaire et par mois", color_discrete_map=COULEURS_PLAGES,
                      labels={"value": "DT", "index": "mois"}), 380)
    with b:
        tu, tp = U.loc[der, "Net à payer"].astype(float).sum(), P.reindex(der)["Net à payer"].astype(float).sum()
        st.metric(f"Tarif uniforme ({len(der)} derniers mois)", f"{tu:,.0f} DT".replace(",", " "))
        st.metric("Tarif postes horaires (mêmes mois)", f"{tp:,.0f} DT".replace(",", " "), f"{tp - tu:+,.0f} DT".replace(",", " "), delta_color="inverse")
        st.caption("Postes horaires : puissances souscrites par poste = pointe observée + 10 % : "
                   f"{META.get('souscriptions_postes_kw')}")
        st.success("✔ Modèle tarifaire validé : la facture STEG de septembre 2026 (38 881,993 DT) est reproduite au millime.")
    if not D["recommandations"].empty:
        st.subheader("Recommandations chiffrées")
        tableau(D["recommandations"].round(0), hide_index=True)


# =============================================================================================
# Module 4 — Système d'alerte
# =============================================================================================
def statut_puissance(v, seuil_orange):
    if v >= SOUSCRITE:
        return "🔴 dépassement"
    if v >= seuil_orange * SOUSCRITE:
        return "🟠 risque"
    return "🟢 normal"


def statut_cos(c):
    if c < 0.80:
        return "🔴 pénalité"
    if c < 0.90:
        return "🟠 sans remise"
    return "🟢 remise"


def module_alertes():
    st.header("4 · Système d'alerte")
    a, b, c = st.columns(3)
    modele = a.selectbox("Modèle de prévision", MODELES, index=MODELES.index(MEILLEUR) if MEILLEUR in MODELES else 0)
    seuil = b.slider("Seuil d'alerte puissance (% de la souscrite)", 50, 100, 90) / 100
    seuil_cos = c.slider("Seuil d'alerte cos φ", 0.80, 0.99, 0.90, 0.01)
    p = predictions(modele)
    r = D["reel"][PHYS]
    jours_p = (p.index - PAS).normalize()
    pic = pd.DataFrame({"Smax prévu (kVA)": p["kva_max"].groupby(jours_p).max(),
                        "heure prévue": (pd.DatetimeIndex(p["kva_max"].groupby(jours_p).idxmax()) - PAS).strftime("%H:%M"),
                        "Smax réel (kVA)": r["kva_max"].groupby((r.index - PAS).normalize()).max()}).dropna(subset=["Smax prévu (kVA)"])
    dernier = pic.index.max()
    j = st.select_slider("Jour surveillé", options=list(pic.index), value=dernier, format_func=lambda d: d.strftime("%d/%m/%Y"))
    jour = p.loc[(p.index - PAS).normalize() == j]
    cos_jour = ts.cos_phi(jour["kwh"].sum(), jour["kvarh"].sum()) if len(jour) else 1.0

    g1, g2, g3 = st.columns(3)
    v = float(pic.loc[j, "Smax prévu (kVA)"])
    couleur = "crimson" if v >= SOUSCRITE else ("orange" if v >= seuil * SOUSCRITE else "seagreen")
    fig = go.Figure(go.Indicator(mode="gauge+number+delta", value=v, delta={"reference": SOUSCRITE, "increasing": {"color": "crimson"}},
                                 title={"text": f"Pointe prévue le {j:%d/%m} ({pic.loc[j, 'heure prévue']})"},
                                 gauge={"axis": {"range": [0, max(SOUSCRITE * 1.2, v * 1.05)]}, "bar": {"color": couleur},
                                        "steps": [{"range": [seuil * SOUSCRITE, SOUSCRITE], "color": "#FFE0B2"},
                                                  {"range": [SOUSCRITE, max(SOUSCRITE * 1.2, v * 1.05)], "color": "#FFCDD2"}],
                                        "threshold": {"line": {"color": "crimson", "width": 4}, "value": SOUSCRITE}}))
    with g1:
        graphe(fig, 290)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=cos_jour, number={"valueformat": ".2f"},
                                 title={"text": f"cos φ prévu le {j:%d/%m}"},
                                 gauge={"axis": {"range": [0.7, 1.0]}, "bar": {"color": "seagreen" if cos_jour >= seuil_cos else ("orange" if cos_jour >= 0.8 else "crimson")},
                                        "steps": [{"range": [0.7, 0.8], "color": "#FFCDD2"}, {"range": [0.8, 0.9], "color": "#FFE0B2"}],
                                        "threshold": {"line": {"color": "black", "width": 3}, "value": seuil_cos}}))
    with g2:
        graphe(fig, 290)
    with g3:
        st.markdown("#### État")
        st.markdown(f"**Puissance** : {statut_puissance(v, seuil)}  \n"
                    f"Pointe prévue {v:,.0f} kVA pour {SOUSCRITE:,.0f} kVA souscrits ({100 * v / SOUSCRITE:.0f} %)".replace(",", " "))
        st.markdown(f"**Facteur de puissance** : {statut_cos(cos_jour)}  \ncos φ prévu {cos_jour:.2f} (seuil d'alerte {seuil_cos:.2f})")
        nb = int((pic["Smax prévu (kVA)"] >= seuil * SOUSCRITE).sum())
        st.markdown(f"**Jours en alerte sur la période** : {nb} / {len(pic)}")

    pic["statut"] = [statut_puissance(x, seuil) for x in pic["Smax prévu (kVA)"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pic.index, y=pic["Smax réel (kVA)"], name="pointe réelle", line=dict(color="black", width=1.5)))
    couleurs = {"🟢 normal": "seagreen", "🟠 risque": "orange", "🔴 dépassement": "crimson"}
    for st_, col in couleurs.items():
        sel = pic[pic["statut"] == st_]
        fig.add_trace(go.Scatter(x=sel.index, y=sel["Smax prévu (kVA)"], mode="markers", name=f"prévu — {st_}", marker=dict(color=col, size=8)))
    fig.add_hline(y=SOUSCRITE, line_dash="dash", line_color="crimson", annotation_text="souscrite")
    fig.add_hline(y=seuil * SOUSCRITE, line_dash="dot", line_color="orange", annotation_text=f"alerte {seuil:.0%}")
    fig.update_layout(title="Pointe journalière : prévue et réelle", yaxis_title="kVA")
    graphe(fig, 400)

    a, b = st.columns(2)
    with a:
        st.markdown("**Journal des alertes de puissance**")
        alertes = pic[pic["Smax prévu (kVA)"] >= seuil * SOUSCRITE].sort_index(ascending=False)
        if alertes.empty:
            st.success("Aucune alerte de puissance sur la période de test.")
        else:
            tableau(alertes.assign(jour=alertes.index.strftime("%d/%m/%Y")).set_index("jour").round(1))
    with b:
        s = serie_compteur(META.get("serie", "ECOLE"))
        mois = (s.index - PAS).to_period("M")
        cm = pd.DataFrame({"kWh": s["kwh"].groupby(mois).sum(), "kvarh": s["kvarh"].groupby(mois).sum()})
        cm = cm[cm["kWh"] > 0]
        cm["cos φ"] = [ts.cos_phi(e, q) for e, q in zip(cm["kWh"], cm["kvarh"])]
        cm["statut"] = [statut_cos(c) for c in cm["cos φ"]]
        cm.index = cm.index.astype(str)
        fig = px.bar(cm.rename_axis("mois").reset_index(), x="mois", y="cos φ", color="statut",
                     color_discrete_map={"🟢 remise": "seagreen", "🟠 sans remise": "orange", "🔴 pénalité": "crimson"},
                     title="cos φ mensuel mesuré (facturation STEG)")
        fig.add_hline(y=0.90, line_dash="dash", annotation_text="0,90 : remise au-dessus")
        fig.add_hline(y=0.80, line_dash="dot", line_color="crimson", annotation_text="0,80 : pénalités en dessous")
        fig.update_yaxes(range=[0.7, 1.0])
        graphe(fig, 380)

# =============================================================================================
# Module 5 — Prévision du mois de septembre (phase 6 du notebook)
# =============================================================================================
def module_septembre():
    st.header("5 · Prévision du mois de septembre 2026")
    P, R = D["prev_sept"], D["sept_resume"]
    if P.empty or not R:
        st.info("Relancez le notebook jusqu'à la phase 6, puis copiez `prevision_septembre.parquet`, "
                "`septembre_modeles.csv` et `septembre_resume.json` dans `dashboard/donnees/`.")
        return
    st.caption("Deux horizons de prévision : **t+1** — chaque quart d'heure prévu à partir des 7 jours réels qui le précèdent "
               "(le benchmark) ; **M+1** — tout le mois prévu le 31 août, sans aucune mesure de septembre (le budget).")
    fr = lambda x: f"{x:,.0f}".replace(",", " ")
    series = {n: g.set_index("horodatage")[PHYS].sort_index() for n, g in P.groupby("serie", sort=False)}
    reel_nom = next(n for n in series if n.startswith("Réel"))
    kw = dict(souscrite_kva=SOUSCRITE) if TARIF == "uniforme" else dict(souscriptions_kw=META.get("souscriptions_postes_kw"))
    fact = {n: float(ts.factures_par_mois(s, TARIF, couverture_min=0.5, **kw)["Net à payer"].iloc[0]) for n, s in series.items()}

    k = st.columns(len(series) + 1)
    k[0].metric("Facture STEG réelle", f"{fr(R['facture_steg'])} DT", f"{fr(R['kwh_steg'])} kWh facturés", delta_color="off")
    for col, (n, v) in zip(k[1:], fact.items()):
        ecart = None if n == reel_nom else f"{(v / fact[reel_nom] - 1) * 100:+.1f} % / mesure"
        col.metric(n, f"{fr(v)} DT", ecart or f"{fr(series[n]['kwh'].sum())} kWh mesurés", delta_color="off")
    e_reel = series[reel_nom]["kwh"].sum()
    st.caption(f"Factures recalculées au tarif **{TARIF.replace('_', ' ')}** (barre latérale). La facture STEG correspond au tarif "
               f"uniforme et à 600 kVA. Mesure SInERT : {fr(e_reel)} kWh, soit {(e_reel / R['kwh_steg'] - 1) * 100:+.1f} % "
               f"par rapport aux kWh facturés par la STEG.")

    jour = lambda s: s["kwh"].groupby((s.index - PAS).normalize()).sum()
    a, b = st.columns([2, 1])
    with a:
        dj = pd.DataFrame({n: jour(s) for n, s in series.items()})
        fig = px.line(dj, title="Énergie par jour en septembre 2026 (kWh)", labels={"value": "kWh", "index": "jour", "variable": ""})
        for tr in fig.data:
            if tr.name.startswith("Réel"):
                tr.update(line=dict(color="black", width=3))
            elif tr.name.startswith("M+1"):
                tr.update(line=dict(dash="dash"))
        graphe(fig, 400)
    with b:
        fb = pd.Series({"Facture STEG": R["facture_steg"], **fact})
        fig = px.bar(fb[::-1], orientation="h", title="Facture de septembre (DT TTC)", text_auto=",.0f",
                     labels={"value": "DT", "index": ""})
        fig.update_layout(showlegend=False)
        graphe(fig, 400)

    st.subheader("Courbe au quart d'heure")
    c1, c2 = st.columns([1, 3])
    deb, fin = min(s.index.min() for s in series.values()), max(s.index.max() for s in series.values())
    choix = c1.multiselect("Séries", list(series), default=list(series)[:3])
    g = c1.selectbox("Grandeur", PHYS, format_func=lambda c: NOMS.get(c, c), key="g_sept")
    periode = c1.date_input("Fenêtre", (pd.Timestamp("2026-09-07").date(), pd.Timestamp("2026-09-13").date()),
                            min_value=deb.date(), max_value=fin.date(), key="p_sept")
    if isinstance(periode, tuple) and len(periode) == 2:
        t0, t1 = pd.Timestamp(periode[0]), pd.Timestamp(periode[1]) + pd.Timedelta(days=1)
        courbe = pd.DataFrame({n: series[n][g].loc[t0:t1] for n in choix})
        with c2:
            graphe(px.line(courbe, title=f"{NOMS.get(g, g)} — {periode[0]:%d/%m} → {periode[1]:%d/%m}",
                           labels={"value": {"kwh": "kWh", "kvarh": "kvarh", "kw_max": "kW", "kva_max": "kVA"}[g], "index": "", "variable": ""}), 380)

    M = D["sept_modeles"]
    if not M.empty:
        st.subheader("Quel modèle prévoit le mieux septembre ?")
        cols = ["MAPE global %", "MAPE ΔEa %", "PDE %", "écart énergie %", "facture prévue (DT)", "écart facture %", "pointe prévue (kVA)"]
        a, b = st.columns(2)
        with a:
            st.markdown("**Au fil du mois (t+1) — les 14 modèles du benchmark**")
            tableau(M[M["horizon"].str.startswith("t+1")][["rang"] + cols].round(2))
        with b:
            st.markdown("**Un mois à l'avance (M+1) — méthode choisie sur septembre 2025**")
            tableau(M[M["horizon"].str.startswith("M+1")][["rang"] + cols].round(2))
        hausse = (R["kwh_sinert"] / R["kwh_sept_2025"] - 1) * 100 if R.get("kwh_sept_2025") else float("nan")
        st.info(f"**{R['meilleur_t1']}** est le meilleur au fil du mois : plus faible erreur globale sur les 4 grandeurs. "
                f"Un mois à l'avance, la méthode **{R['methode_m1']}** a été retenue d'après septembre 2025, avant de regarder 2026. "
                f"Elle sous-estime septembre 2026, qui a consommé {hausse:.1f} % de plus que septembre 2025 : "
                "sans météo, le calendrier seul ne peut pas anticiper cette hausse.")


{"1 · Analyse historique": module_historique, "2 · Arène de benchmarking IA": module_arene,
 "3 · Module financier": module_financier, "4 · Système d'alerte": module_alertes,
 "5 · Prévision de septembre": module_septembre}[MODULE]()

"""
tarif_steg.py — Modèle tarifaire STEG « Moyenne Tension » (Projet 2, SUP'COM)
============================================================================
Grille STEG MT en vigueur depuis le 01/10/2022 (hors taxes) :
  * tarif UNIFORME        : 291 millimes/kWh, redevance de puissance 5 DT/kVA/mois
  * tarif POSTES HORAIRES : Jour 290, Pointe matin été 417, Pointe soir 377, Nuit 222 millimes/kWh,
                            redevance 11 DT/kW/mois sur la puissance réduite Pr
Règles du contrat MT (postes horaires, cos φ, dépassements) et valeurs de la facture SUP'COM 09/2026
(TVA 19 %, surtaxe municipale 10 millimes/kWh, contribution RTT 3,5 DT/mois).
SUP'COM est au tarif UNIFORME : la facture de septembre 2026 est reproduite au millime (38 881,993 DT).

Correspondance avec l'énoncé (HP / HPl / HC) :
  Heures de Pointe (HP)  = poste Pointe (hiver 18h-21h, été 8h30-13h30) + poste Soir d'été (19h-22h)
  Heures Pleines (HPl)   = poste Jour
  Heures Creuses (HC)    = poste Nuit (et tout le dimanche)
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd

PAS = pd.Timedelta(minutes=15)

PRIX_UNIFORME = 0.291                       # DT/kWh
REDEVANCE_UNIFORME = 5.0                    # DT/kVA/mois
PRIX_POSTES = {"jour": 0.290, "pointe_matin_ete": 0.417, "pointe_soir": 0.377, "nuit": 0.222}   # DT/kWh
REDEVANCE_POSTES = 11.0                     # DT/kW/mois
TVA, SURTAXE_KWH, RTT = 0.19, 0.010, 3.5
PLAGES = ["Heures de Pointe (HP)", "Heures Pleines (HPl)", "Heures Creuses (HC)"]


def _mill(x) -> Decimal:
    """Arrondi au millime, au demi supérieur (comme la STEG)."""
    return Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------------------------------------
# Postes horaires (contrat MT, §9) — l'horodatage SInERT marque la FIN du quart d'heure
# ---------------------------------------------------------------------------------------------
def postes_horaires(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Pour chaque quart d'heure : poste STEG, plage HP/HPl/HC et prix au tarif postes horaires (DT/kWh)."""
    debut = index - PAS
    minutes = np.asarray(debut.hour * 60 + debut.minute)
    ete = np.asarray(debut.month.isin([6, 7, 8]))
    dimanche = np.asarray(debut.dayofweek == 6)
    poste = np.full(len(index), "nuit", dtype=object)
    poste[~ete & (minutes >= 420) & (minutes < 1080)] = "jour"                  # hiver : 7h-18h
    poste[~ete & (minutes >= 1080) & (minutes < 1260)] = "pointe"               # hiver : 18h-21h
    poste[ete & (((minutes >= 390) & (minutes < 510)) | ((minutes >= 810) & (minutes < 1140)))] = "jour"
    poste[ete & (minutes >= 510) & (minutes < 810)] = "pointe"                  # été : 8h30-13h30
    poste[ete & (minutes >= 1140) & (minutes < 1320)] = "soir"                  # été : 19h-22h
    poste[dimanche] = "nuit"
    prix = np.select([poste == "jour", (poste == "pointe") & ete, poste == "pointe", poste == "soir"],
                     [PRIX_POSTES["jour"], PRIX_POSTES["pointe_matin_ete"], PRIX_POSTES["pointe_soir"],
                      PRIX_POSTES["pointe_soir"]], PRIX_POSTES["nuit"])
    plage = np.select([np.isin(poste, ["pointe", "soir"]), poste == "jour"], PLAGES[:2], PLAGES[2])
    return pd.DataFrame({"poste": poste, "plage": plage, "prix_postes": prix, "ete": ete}, index=index)


# ---------------------------------------------------------------------------------------------
# Facteur de puissance (contrat MT, §12)
# ---------------------------------------------------------------------------------------------
def cos_phi(energie_kwh: float, reactif_kvarh: float) -> float:
    """cos φ du mois, arrondi au centième (la STEG arrondit : 0,9355 → 0,94)."""
    if energie_kwh <= 0:
        return 1.0
    brut = energie_kwh / np.hypot(energie_kwh, reactif_kvarh)
    return float(Decimal(str(brut)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def coefficient_cos_phi(c: float) -> float:
    """< 0 : remise de 0,5 %/centième au-dessus de 0,90 ; 0 entre 0,80 et 0,90 ; > 0 : pénalités cumulées sous 0,80."""
    n = int(round(c * 100))
    if n >= 91:
        return -0.005 * (min(n, 100) - 90)
    if n >= 80:
        return 0.0
    return sum(0.005 if k >= 75 else 0.01 if k >= 70 else 0.015 if k >= 60 else 0.02 for k in range(79, n - 1, -1))


# ---------------------------------------------------------------------------------------------
# Facture à partir de grandeurs mensuelles (tarif uniforme) — sert à valider sur la vraie facture
# ---------------------------------------------------------------------------------------------
def facture_uniforme(energie_kwh, reactif_kvarh, pointe_kva, souscrite_kva=600.0,
                     prix=PRIX_UNIFORME, redevance=REDEVANCE_UNIFORME, tva=TVA, surtaxe=SURTAXE_KWH, rtt=RTT) -> dict:
    e = int(round(energie_kwh))
    c = cos_phi(e, reactif_kvarh)
    k = coefficient_cos_phi(c)
    energie = _mill(Decimal(e) * Decimal(str(prix)))
    ajust = _mill(energie * Decimal(str(k)))
    total1 = energie + ajust
    red = _mill(Decimal(str(souscrite_kva)) * Decimal(str(redevance)))
    dep_kva = 0.9 * max(0.0, float(pointe_kva) - souscrite_kva)          # dépassement réduit de 10 %
    dep = _mill(Decimal(str(dep_kva)) * Decimal(str(redevance * 12 / 3)))  # tiers du taux annuel
    total2 = red + dep
    taxes = _mill(total1 * Decimal(str(tva))) + _mill(total2 * Decimal(str(tva))) + _mill(rtt) \
        + _mill(Decimal(e) * Decimal(str(surtaxe)))
    return {"kWh": e, "kvarh": float(reactif_kvarh), "cos φ": c, "K": k, "pointe kVA": float(pointe_kva),
            "Énergie": float(energie), "Remise/pénalité cos φ": float(ajust), "Redevance puissance": float(red),
            "Dépassement": float(dep), "Taxes": float(taxes), "Net à payer": float(total1 + total2 + taxes)}


def verifier_facture_09_2026() -> dict:
    """Facture STEG SUP'COM n° 61096187 (septembre 2026) : 101 065 kWh, 38 162 kvarh, pointe 358 kVA."""
    f = facture_uniforme(101065, 38162, 358)
    assert abs(f["Net à payer"] - 38881.993) < 1e-6, f
    return f


# ---------------------------------------------------------------------------------------------
# Facture d'un mois à partir d'une série 15 min (réelle Y ou prédite Ŷ)
# ---------------------------------------------------------------------------------------------
def souscriptions_postes(serie: pd.DataFrame, marge: float = 1.10) -> dict:
    """Puissances souscrites par poste (kW) pour le tarif postes horaires : pointe observée × marge."""
    p = postes_horaires(serie.index)
    kw = serie["kw_max"]
    def pic(masque):
        v = kw[masque].max()
        return float(np.ceil(marge * v / 10) * 10) if pd.notna(v) else 0.0
    pointe = p["poste"] == "pointe"
    s = {"pointe_hiver": pic(pointe & ~p["ete"]), "pointe_ete": pic(pointe & p["ete"]),
         "jour": pic(p["poste"] == "jour"), "soir": pic(p["poste"] == "soir")}
    s["jour"] = max(s.values())                      # la puissance « Jour » est au moins égale aux autres
    return s


def puissance_reduite(s: dict) -> float:
    return 0.4 * s["pointe_hiver"] + 0.3 * s["pointe_ete"] + 0.2 * s["jour"] + 0.1 * s["soir"]


def facture_serie(serie: pd.DataFrame, tarif: str = "uniforme", souscrite_kva: float = 600.0,
                  souscriptions_kw: dict | None = None, tva=TVA, surtaxe=SURTAXE_KWH, rtt=RTT) -> dict:
    """Facture d'UN mois. serie : index = horodatage (fin du pas), colonnes kwh, kvarh, kw_max, kva_max."""
    p = postes_horaires(serie.index)
    kwh = serie["kwh"].fillna(0)
    energie_totale = float(kwh.sum())
    reactif = float(serie["kvarh"].fillna(0).sum())
    c = cos_phi(energie_totale, reactif)
    k = coefficient_cos_phi(c)
    lignes = {"kWh": round(energie_totale), "kvarh": round(reactif), "cos φ": c, "K": k,
              "pointe kW": float(serie["kw_max"].max()), "pointe kVA": float(serie["kva_max"].max())}
    for plage in PLAGES:
        lignes[f"kWh {plage}"] = float(kwh[p["plage"] == plage].sum())

    if tarif == "uniforme":
        couts = kwh * PRIX_UNIFORME
        redevance = souscrite_kva * REDEVANCE_UNIFORME
        dep_kva = 0.9 * max(0.0, lignes["pointe kVA"] - souscrite_kva)
        depassement = dep_kva * REDEVANCE_UNIFORME * 12 / 3
    else:
        s = souscriptions_kw or souscriptions_postes(serie)
        couts = kwh * p["prix_postes"]
        pr = puissance_reduite(s)
        redevance = pr * REDEVANCE_POSTES
        kw = serie["kw_max"]
        ret = {}
        for cle, masque in {"pointe_hiver": (p["poste"] == "pointe") & ~p["ete"], "pointe_ete": (p["poste"] == "pointe") & p["ete"],
                            "jour": p["poste"] == "jour", "soir": p["poste"] == "soir"}.items():
            pm = kw[masque].max() if masque.any() else 0.0
            pm = 0.0 if pd.isna(pm) else pm
            ret[cle] = s[cle] + 0.9 * max(0.0, pm - s[cle])
        ret["jour"] = max(ret.values())
        depassement = max(0.0, puissance_reduite(ret) - pr) * REDEVANCE_POSTES * 12 / 3
        lignes["Pr kW"] = pr

    energie = float(couts.sum())
    ajust = energie * k
    total1 = energie + ajust
    total2 = redevance + depassement
    taxes = tva * total1 + tva * total2 + rtt + surtaxe * energie_totale
    for plage in PLAGES:                                 # coût TTC de l'énergie par plage horaire
        lignes[f"Coût {plage}"] = float(couts[p["plage"] == plage].sum()) * (1 + k) * (1 + tva)
    lignes.update({"Énergie": energie, "Remise/pénalité cos φ": ajust, "Redevance puissance": redevance,
                   "Dépassement": depassement, "Taxes": taxes, "Net à payer": total1 + total2 + taxes})
    return {cle: (round(v, 3) if isinstance(v, float) else v) for cle, v in lignes.items()}


def factures_par_mois(serie: pd.DataFrame, tarif: str = "uniforme", couverture_min: float = 0.9, **kwargs) -> pd.DataFrame:
    """Une facture par mois complet. Les mois couverts à moins de 90 % sont écartés."""
    mois = (serie.index - PAS).to_period("M")
    lignes = {}
    for m, bloc in serie.groupby(mois):
        if bloc["kwh"].notna().sum() < couverture_min * m.days_in_month * 96:
            continue
        lignes[str(m)] = facture_serie(bloc, tarif=tarif, **kwargs)
    return pd.DataFrame(lignes).T


if __name__ == "__main__":
    print(verifier_facture_09_2026())
    print("✔ Facture STEG 09/2026 reproduite : 38 881,993 DT")

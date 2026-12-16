# Projet 2 — Prédiction énergétique et estimation de la facturation de SUP'COM
SUP'COM · INDP3 SysTIC · SG use cases · données SInERT (compteurs Carlo Gavazzi EM24, concentrateur VMU-C EM)

## Contenu
| Fichier | Rôle |
|---|---|
| `scada_energy.ipynb` | Notebook Kaggle : phases 0 à 4 de l'énoncé, export des résultats (phase 5), puis prévision de septembre 2026 (phase 6) |
| `dashboard/app.py` | Tableau de bord SCADA Streamlit (phase 5, 4 modules + module 5 « Prévision de septembre ») |
| `dashboard/tarif_steg.py` | Modèle tarifaire STEG moyenne tension, partagé par le notebook et le tableau de bord |
| `dashboard/donnees_demo/` | Données de démonstration **fictives**, pour voir le tableau de bord avant le run Kaggle |
| `dashboard/donnees/` | Dossier où décompresser `dashboard_data.zip`, l'export réel du notebook |

## 1. Exécuter le notebook sur Kaggle (environ 1 h à 1 h 30 en mode complet avec GPU)
1. Kaggle → **+ Create → New Notebook**, puis **File → Import Notebook** → `Projet2_SUPCOM_complet.ipynb`.
2. Panneau de droite → **+ Add Input** → votre dataset « projet 2 » (qui contient `SINERT_DATA_CONCENTRATOR`).
3. **Session options** → Accelerator : **GPU T4** ; **Internet : On** (pour la météo de SARIMAX ; sans Internet, le notebook continue sans météo).
4. **Premier essai** : dans la cellule CONFIGURATION, mettre `RAPIDE = True` puis **Run All** (environ 15 min). Cela vérifie que tout tourne sur vos vraies données.
5. **Run complet** : remettre `RAPIDE = False` → **Save Version → Save & Run All (Commit)**. Kaggle l'exécute en arrière-plan.
6. Onglet **Output** de la version → télécharger **`dashboard_data.zip`**.

## 2. Lancer le tableau de bord sur votre ordinateur
```bash
cd dashboard
pip install -r requirements.txt
# décompresser dashboard_data.zip dans dashboard/donnees/
streamlit run app.py
```
Le navigateur s'ouvre sur http://localhost:8501. Si `donnees/` est vide, le tableau de bord affiche les données de démonstration (bandeau jaune « DÉMONSTRATION »).

## Correspondance avec l'énoncé
| Énoncé | Notebook | Tableau de bord |
|---|---|---|
| Phase 0 : étude préliminaire, besoin, revue bibliographique, outils | §0.1 et §0.2 | — |
| Phase 1.1 : chargement et concaténation (SINERT_DATA_CONCENTRATOR) | §1.1 (CSV + Excel, doublons, dossiers mal nommés) | — |
| Phase 1.2 : valeurs aberrantes, imputation selon la durée des trous | §1.2 (énergie des trous conservée grâce aux index) | — |
| Phase 1.3 : visualisation | §1.4 | Module 1 |
| Phase 1.4 : énergie cumulée, creux, pointe (Pmax, Smax), moyennes (semaine, week-end, semaines d'études, vacances, saisons), activation/désactivation, variabilité | §1.3 (calendrier universitaire détecté), §1.5 | Module 1 (onglets) |
| Phase 1.5 : fenêtres de 672 pas × 11 variables | §1.6 | — |
| Phase 2 : 14 modèles en 6 familles, tête DL multi-sorties (ΔEa, ΔEr, Pmax, Smax) | §2.1 à §2.4 | Module 2 |
| Phase 3.1 : grille STEG MT (HP/HPl/HC, puissance souscrite, cos φ) | §3.1 (facture 09/2026 reproduite au millime) | Module 3 |
| Phase 3.2 : facture Y contre Ŷ, ΔFacture en DT et en % | §3.2 | Module 3 |
| Phase 4 : MAPE, PDE, ΔFacture, RMSE, MAE, R², paramètres et temps, classement | §4.1 à §4.3 | Module 2 (matrice dynamique) |
| Phase 5 : historique, arène IA, module financier, système d'alerte | export §5 | Modules 1 à 4 |
| Avis critique, réduction de la consommation, nombre de descripteurs | §4.4, §4.5 et §4.6 | Module 3 (recommandations) |
| Prévision du mois de septembre et choix du meilleur modèle | Phase 6 (§6.1 t+1, §6.2 M+1, §6.3 synthèse) | Module 5 |

## Choix importants (à défendre à l'oral)
* **Série étudiée** : l'école = TGBT_TR1 + TGBT_TR2 (deux transformateurs de 630 kVA = 1 260 kVA installés sur la facture).
  Modifiable avec `SERIE_ETUDIEE` (par exemple `"EM_VIRTUAL"`).
* **Horizon** : le quart d'heure suivant (t+1), à partir de 7 jours d'historique. La phase 6 ajoute une vraie prévision
  **un mois à l'avance (M+1)** : tout septembre 2026 prévu le 31 août, méthode choisie sur septembre 2025.
  Elle écrit `prevision_septembre.parquet`, `septembre_modeles.csv` et `septembre_resume.json` dans l'export.
* **Tarif** : SUP'COM est au tarif **uniforme** (291 millimes/kWh, 5 DT/kVA/mois). Le tarif **postes horaires**
  (290 / 417 / 377 / 222 millimes/kWh, 11 DT/kW/mois) est simulé pour la comparaison et la décomposition HP/HPl/HC.
* **Calendrier** : les vacances sont détectées automatiquement. Le calendrier officiel peut être imposé avec `VACANCES_MANUELLES`.

Le code a été testé de bout en bout sur des données fictives au format exact des rapports SInERT,
puis exécuté sur les vraies données SInERT (run Kaggle du 11/12/2026, 4 660 s, 820 rapports).

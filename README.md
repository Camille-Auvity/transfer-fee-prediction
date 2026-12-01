# ⚽ Transfer Fee Prediction — Transfermarkt

Projet de Machine Learning (Edhec) qui tente de répondre à une question simple :
**peut-on prédire le montant réel d'un transfert de football mieux que ne le fait
la valeur marchande Transfermarkt ?**

On modélise le ratio `log(Montant du transfert / Valeur Transfermarkt)` ("spread")
à partir de caractéristiques du joueur, de son historique récent et des clubs
vendeur/acheteur, puis on compare plusieurs modèles (régressions linéaires
régularisées, Random Forest, HistGradientBoosting, LightGBM, XGBoost, CatBoost)
à la simple valeur Transfermarkt prise comme estimation du montant du transfert.

Ce dépôt reprend à l'identique le pipeline développé dans le notebook original
(`players data.ipynb`), réorganisé en modules `.py` pour pouvoir être relancé
facilement et partagé sur Git.

## Résultats en un coup d'œil

| Approche | R² sur log(Montant) | Erreur médiane sur le montant |
|---|---|---|
| Transfermarkt seul | 0.738 | ~47.1 % |
| **XGBoost (meilleur modèle, hyperparamètres tunés + Elo national)** | **0.826** | **~37.1 %** |

(voir le détail complet, modèle par modèle, dans `outputs/tables/final_fee_comparison.csv`)

Le modèle bat la valeur Transfermarkt sur **~61 % des transferts** du jeu de test
(chronologique, 20 % des transferts les plus récents). Le gain est le plus net
sur les gros transferts (> 15 M€) et les transferts "stars" (> 25 M€).

Toutes les figures sont dans [`outputs/figures/`](outputs/figures) et tous les
tableaux de résultats dans [`outputs/tables/`](outputs/tables), régénérés à
chaque exécution de `main.py`. Exemples :

![Comparaison des modèles sur le montant final](outputs/figures/final_fee_comparison.png)
![Transferts les plus chers du jeu de test](outputs/figures/top15_transfers.png)
![Diagnostics (ROC, matrice de confusion, actual vs. predicted)](outputs/figures/diagnostics_panel.png)

## Structure du projet

```
.
├── main.py                 # Point d'entrée : exécute tout le pipeline
├── tune_models.py          # Script optionnel : tuning d'hyperparamètres (RandomizedSearchCV)
├── error_analysis.py       # Script optionnel : analyse d'erreurs par segment et dans le temps
├── calibrate_model.py      # Script optionnel : test de calibration isotonique (résultat nuancé)
├── club_embedding_nn.py    # Script optionnel : réseau de neurones avec embeddings de club
├── test_elo_feature.py     # Script optionnel : test de l'Elo national (intégré depuis dans main.py)
├── test_club_elo_feature.py # Script optionnel : test de l'Elo de club (résultat nuancé, pas retenu)
├── test_player_rating_feature.py # Script optionnel : note individuelle par joueur (pas retenu)
├── plot_experiments_summary.py   # Graphiques consolidés des expériences Elo/rating
├── EXPERIMENTS_LOG.md      # Bilan détaillé des pistes testées (Elo national/club, note joueur)
├── src/
│   ├── config.py            # Chemins et constantes
│   ├── data_loading.py      # Chargement + fusion clubs / transfer_panel
│   ├── features.py          # Nettoyage, one-hot encoding, feature engineering
│   ├── eda.py                # Corrélations, distribution de log_spread
│   ├── dataset.py            # Construction de X/y, split train/test chronologique
│   ├── models.py             # Entraînement des modèles (linéaires + arbres/boosting)
│   ├── evaluation.py         # Métriques de régression/classification, diagnostics
│   ├── tier_models.py        # XGBoost par tranche de valorisation vs. modèle global
│   ├── examples.py           # Exemples de transferts du jeu de test, graphiques finaux
│   ├── tuning.py             # Grilles de recherche + comparaison baseline/tuné/benchmark
│   ├── error_analysis.py     # Segmentation de l'erreur (position/âge/championnat/temps)
│   ├── calibration.py        # Calibration isotonique XGBoost (fit/calib/test chronologiques)
│   ├── neural_net.py         # Réseau de neurones + embeddings de club (PyTorch)
│   ├── elo.py                 # Elo national/club du joueur (feature du pipeline principal)
│   └── player_rating.py      # Note individuelle par joueur (plus-minus ajusté, pas retenu)
├── outputs/
│   ├── figures/              # PNG générés par le pipeline
│   └── tables/                # CSV des tableaux de résultats
├── transfermarkt data/       # Données Transfermarkt (voir ci-dessous)
├── international_results_data/  # Résultats de matchs internationaux (pour l'Elo national)
├── players data.ipynb         # Notebook original (exploration)
└── requirements.txt
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Données

Le pipeline a besoin de 3 fichiers dans `transfermarkt data/` :

- `clubs.csv` et `players.csv` — issus du dataset Kaggle
  [davidcariboo/player-scores](https://www.kaggle.com/datasets/davidcariboo/player-scores)
  (données Transfermarkt).
- `transfer_panel.csv` — un **panel de features déjà construit** (un transfert
  par ligne : fee, valeur marchande, historique du joueur sur 12 mois,
  caractéristiques des clubs vendeur/acheteur, etc.) à partir de ce même
  dataset. C'est le fichier d'entrée principal du pipeline.

Ces trois fichiers sont inclus dans le dépôt (ils ne pèsent que quelques
dizaines de Mo au total). Les autres fichiers bruts de `transfermarkt data/`
(appearances, game_events, transfers, valuations...) ne sont **pas utilisés**
par le pipeline principal (`main.py`) et sont exclus du dépôt (voir
`.gitignore`) — ils peuvent être retéléchargés via
`kagglehub.dataset_download("davidcariboo/player-scores")` si besoin pour
reconstruire `transfer_panel.csv` à partir de zéro.

**Exception** : deux scripts optionnels (expériences rejetées, voir plus bas)
ont besoin de deux de ces fichiers bruts, trop volumineux pour être inclus
dans le dépôt (~200 Mo et ~415 Mo) :
- `games.csv` (résultats de matchs de clubs) — utilisé par
  [`test_club_elo_feature.py`](test_club_elo_feature.py) pour calculer un Elo
  de club ;
- `game_lineups.csv` (compositions d'équipe) — utilisé par
  [`test_player_rating_feature.py`](test_player_rating_feature.py) pour la
  note individuelle par joueur.

Ces deux scripts ne sont **pas nécessaires** pour reproduire les résultats du
pipeline principal (`main.py`) ni le rapport — ils ne servent qu'à documenter
deux pistes testées et écartées (voir `EXPERIMENTS_LOG.md`). Pour les
relancer, téléchargez les deux fichiers manquants via
`kagglehub.dataset_download("davidcariboo/player-scores")` et placez-les
dans `transfermarkt data/`.

Le pipeline utilise aussi `international_results_data/results.csv` et
`shootouts.csv` — l'historique complet des matchs internationaux depuis 1872
([martj42/international_results](https://github.com/martj42/international_results),
mis à jour mensuellement), utilisé pour calculer l'Elo de l'équipe nationale
du joueur (voir ci-dessous). Ces fichiers sont inclus dans le dépôt (quelques
Mo au total).

## Lancer le projet

```bash
python main.py
```

Le script affiche la progression dans la console, puis écrit :
- les figures dans `outputs/figures/*.png`
- les tableaux de résultats dans `outputs/tables/*.csv`

Temps d'exécution : quelques minutes sur un ordinateur portable (le jeu de
données fait ~17 000 transferts avec un montant connu).

## Méthodologie (résumé)

1. **Préparation** : fusion des transferts avec les informations des clubs
   vendeur/acheteur, récupération de la valeur marchande au transfert
   précédent, filtrage des transferts avec montant connu.
2. **Feature engineering** : encodage one-hot (poste, pied, championnat,
   confédération), variables dérivées (spread, momentum de valorisation,
   indicateurs de comparaison entre clubs), nettoyage du "net transfer record".
3. **Split chronologique** 80/20 (entraînement sur les transferts les plus
   anciens, test sur les plus récents) pour éviter toute fuite d'information
   dans le temps.
4. **Modélisation** : régressions régularisées (Ridge, ElasticNet, Huber) et
   modèles d'arbres/boosting (Random Forest, HistGradientBoosting, LightGBM,
   XGBoost, CatBoost), plus un blend Ridge/GBDT.
5. **Évaluation** : MAE/RMSE/R² sur `log_spread`, classification binaire
   (prime vs. décote par rapport à la valeur Transfermarkt), erreur en € sur
   le montant final, et analyse par tranche de valorisation du joueur.

## Feature additionnelle : Elo de l'équipe nationale du joueur

En plus des features du panel Transfermarkt, le pipeline calcule l'**Elo de
l'équipe nationale du joueur** (méthode Elo standard : avantage du terrain,
poids selon l'écart de buts, importance du match) à partir de l'historique
complet des matchs internationaux depuis 1872, et l'attache à chaque
transfert à la date exacte du transfert (`src/elo.py`). Idée reprise d'une
étude académique sur la valorisation des transferts (Poli, Besson & Ravenel,
2024) : la réputation d'un joueur international, via la force de sa
sélection, pourrait expliquer une partie du prix payé au-delà de ses seules
statistiques de club.

Testée rigoureusement hors échantillon avant d'être intégrée (voir
[`test_elo_feature.py`](test_elo_feature.py)) : gain cohérent sur
**toutes** les métriques (R² 0.825→0.826, erreur médiane 37.45%→37.13%,
100% de couverture). Deux pistes voisines ont aussi été testées et
**écartées** faute de gain net : un Elo équivalent pour les clubs vendeur/
acheteur ([`test_club_elo_feature.py`](test_club_elo_feature.py), couverture
incomplète, résultats mitigés), et une note individuelle par joueur via une
régression ridge sur les compositions d'équipe
([`test_player_rating_feature.py`](test_player_rating_feature.py), aucun
gain, même en testant volontairement une version biaisée en sa faveur) —
détails complets dans [`EXPERIMENTS_LOG.md`](EXPERIMENTS_LOG.md). Ces deux
derniers scripts ont besoin de `games.csv` / `game_lineups.csv` (voir section
Données ci-dessus).

## Tuning des hyperparamètres (optionnel)

[`tune_models.py`](tune_models.py) lance un `RandomizedSearchCV` (avec un
`TimeSeriesSplit`, pas un K-Fold classique, pour rester cohérent avec le split
chronologique) sur XGBoost, LightGBM, HistGradientBoosting et RandomForest, puis
vérifie le gain sur le jeu de test chronologique — jamais utilisé pendant la
recherche — pour s'assurer qu'il tient vraiment "out of sample" et n'est pas un
artefact du cross-validation.

```bash
python tune_models.py --n-iter 25
```

Résultat : gain confirmé out-of-sample pour XGBoost, HistGradientBoosting et
RandomForest (déjà intégré dans `src/models.py`) ; pas de gain pour LightGBM,
dont les hyperparamètres d'origine ont donc été conservés. Le gain reste modeste
dans l'absolu — la vraie différence de performance est entre "un modèle ML" et
"Transfermarkt seul", pas entre "tuné" et "pas tuné" (voir
[`outputs/figures/tuning_vs_benchmark.png`](outputs/figures/tuning_vs_benchmark.png)
et [`outputs/figures/xgboost_hyperparam_evolution.png`](outputs/figures/xgboost_hyperparam_evolution.png)).

## Analyse d'erreurs (optionnel)

[`error_analysis.py`](error_analysis.py) va plus loin que la segmentation par
tranche de valorisation du pipeline principal : il regarde où et quand le
meilleur modèle (XGBoost) se trompe le plus, par **position**, **âge**,
**championnat du club acheteur**, **saison du transfert**, et par **tranche
chronologique** — avec à chaque fois l'ampleur de l'erreur *et* le biais
directionnel (sur- ou sous-estimation systématique, pas juste l'erreur absolue).

```bash
python error_analysis.py
```

**Attention moyenne vs. médiane** : l'erreur en % est très asymétrique (une
petite erreur en € sur un transfert bon marché donne un % énorme) — voir
[`outputs/figures/error_density.png`](outputs/figures/error_density.png). La
**moyenne** du biais est donc tirée vers le haut par une poignée d'outliers ;
la **médiane** donne une image bien plus fiable du biais "typique" d'un
segment. Les deux sont calculées partout, mais c'est la médiane qui doit
servir à conclure.

Principaux constats (médiane) :
- Le modèle n'est **pas vraiment en sur-estimation généralisée** : la plupart
  des positions, tranches d'âge et championnats ont un biais médian proche de
  zéro, voire légèrement négatif (légère sous-estimation).
- Deux exceptions nettes et robustes : les **gardiens** (+13.5% de biais
  médian) et les transferts vers **La Liga (ES1)** (+10.0%) — tout le reste
  est dans une fourchette de -7% à +2%.
- Dans le temps, l'erreur est **stable** sur les ~2 ans du jeu de test : le
  modèle bat Transfermarkt seul (en erreur absolue) sur **chaque** tranche
  chronologique, sans exception — l'avantage n'est pas un coup de chance
  concentré sur une période.

![Évolution de l'erreur dans le temps, modèle vs. Transfermarkt seul](outputs/figures/error_over_time.png)

**Piste testée — résultat nuancé** : [`calibrate_model.py`](calibrate_model.py)
essaie de corriger le biais ES1/gardiens avec une régression isotonique
(prédiction brute → valeur corrigée), apprise sur une portion du train set
jamais utilisée pour l'entraînement, puis vérifiée une seule fois sur le test
set. En regardant seulement la moyenne, la correction semble empirer le biais
partout. **Mais en médiane** (voir `outputs/tables/calibration_bias_by_*.csv`),
elle améliore en fait la majorité des segments (attaquants, défenseurs,
milieux, la plupart des championnats) et dégrade spécifiquement les segments
déjà les plus atypiques (gardiens, La Liga, Bundesliga) — parce que la
correction est globale (un seul mapping pour tout le monde), dominée par les
segments majoritaires, et overcorrige les minoritaires. Sur les métriques
globales (R², MAE), l'effet reste quasi neutre. Conservée dans le dépôt comme
exemple de vérification rigoureuse qui a changé deux fois de conclusion selon
la métrique utilisée — une bonne leçon de méthode en soi.

**Piste testée — réseau de neurones avec embeddings de club** :
[`club_embedding_nn.py`](club_embedding_nn.py) teste si un petit réseau de
neurones avec des embeddings pour `from_club_id`/`to_club_id` (actuellement
ignorés comme features) peut capter un effet club-spécifique et réduire le
biais ES1. Résultat : le NN reste nettement meilleur que Transfermarkt seul
mais **moins bon que XGBoost** (R² 0.812 vs. 0.825) — attendu avec seulement
~10 700 lignes d'entraînement pour du deep learning. Le biais ES1 n'est **pas
corrigé** (+10.5% vs. +10.0% pour XGBoost), et les gardiens empirent nettement
(+13.5% → +23.9%) : avec ~1900 clubs distincts pour si peu de données, les
embeddings n'ont pas assez d'exemples par club pour apprendre un vrai effet
club-spécifique.

## Notebook original

Le notebook `players data.ipynb` reste disponible dans le dépôt pour
l'exploration interactive — le code de `src/` en est une traduction fidèle,
sans changement de logique ni de paramètres.

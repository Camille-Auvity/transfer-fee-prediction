# Bilan — Exploration de nouvelles features (branche `feature/national-team-elo`)

**Objectif** : tester si des données externes (résultats de matchs internationaux, matchs
de clubs, compositions d'équipe) peuvent améliorer notre modèle XGBoost au-delà de ce
qu'on a déjà dans le pipeline principal.

**Méthode** : à chaque fois, on garde exactement le même modèle (XGBoost, mêmes
hyperparamètres tunés dans `src/models.py`), on ajoute juste une nouvelle colonne, et on
compare sur le même jeu de test chronologique (jamais touché pendant la construction des
features) — pour être sûrs que tout gain est réel et pas un artefact.

## 1. Elo de l'équipe nationale du joueur — ✅ Gagnant

- Script : `test_elo_feature.py`, module : `src/elo.py`
- Calculé depuis l'historique complet des matchs internationaux
  ([martj42/international_results](https://github.com/martj42/international_results),
  1872 à aujourd'hui, mis à jour mensuellement), méthode Elo standard (avantage du
  terrain, poids selon l'écart de buts, importance du match via un K-factor).
- Attaché à chaque transfert via la nationalité du joueur (`country_of_citizenship`),
  100% de couverture après 9 alias de noms de pays (Türkiye→Turkey, etc.).
- **Résultat (test set, 3 152 transferts)** :

  | Métrique | Baseline | + Elo national |
  |---|---|---|
  | R² (log fee) | 0.825 | **0.826** |
  | MAE (log_spread) | 0.5086 | **0.5075** |
  | Erreur médiane | 37.45% | **37.13%** |
  | Dans ±20% | 25.98% | **26.65%** |
  | Dans ±30% | 39.94% | **40.93%** |

  Gain cohérent sur **toutes** les métriques. Rang d'importance : 17/45 (utilisée mais
  pas dominante).

## 2. Elo des clubs (vendeur/acheteur) — ⚠️ Mitigé, pas retenu

- Script : `test_club_elo_feature.py`
- Même méthode Elo, appliquée aux matchs de clubs (`transfermarkt data/games.csv`,
  filtré aux vrais matchs de clubs : ligue, coupe nationale, coupe internationale).
- **Limite** : les données ne couvrent vraiment qu'à partir de 2012 → 36,6% des clubs
  vendeurs et 27,5% des clubs acheteurs sans historique (NaN) au moment du transfert.
- **Résultat** : aucune combinaison testée (club seul, `to_club_elo` seul,
  `from_club_elo` seul, national + club, national + `to_club_elo`) ne bat l'Elo
  national seul sur **toutes** les métriques en même temps — certaines améliorent le R²,
  d'autres l'erreur médiane, jamais les deux à la fois.
- `to_club_elo` (club acheteur) a un peu de signal (15ᵉ/49 en importance) ; `from_club_elo`
  (club vendeur) n'en a presque aucun (42ᵉ/49).
- **Conclusion** : pas assez net pour justifier la complexité et le bruit ajoutés.

## 3. Note individuelle par joueur (plus-minus ajusté) — ❌ Négatif, abandonné

- Script : `test_player_rating_feature.py`, module : `src/player_rating.py`
- Technique différente de l'Elo : régression ridge sur les compositions d'équipe
  (`transfermarkt data/game_lineups.csv`, 81k matchs × 102k joueurs) — un joueur ne
  "joue" pas contre un autre comme dans un Elo classique, donc on régresse l'écart de
  buts du match sur qui était sur le terrain, pour isoler la contribution marginale de
  chaque joueur.
- **Caveat volontaire** : version testée = note calculée sur toute la carrière du
  joueur (y compris matchs après le transfert) = fuite d'information délibérée, pour
  avoir une lecture optimiste rapide avant d'investir dans la version propre
  (recalculée dans le temps, sans fuite, beaucoup plus lourde à construire).
- **Résultat** :

  | Variante | R² (log fee) | Erreur médiane |
  |---|---|---|
  | National Elo seul | 0.826 | **37.13%** |
  | National Elo + note joueur | 0.827 | 37.16% (bruit) |
  | Note joueur seule | 0.825 | 38.17% (pire que baseline) |
  | Baseline | 0.825 | 37.45% |

- Même avec le biais en sa faveur, la note individuelle ne bat jamais le modèle actuel
  seule, et n'apporte rien combinée à l'Elo national (rang d'importance 36/47).
- **Conclusion** : si la version trichée ne montre aucun signal, la version correcte
  (sans fuite) ferait au mieux pareil. Nos features existantes (buts/90, passes déc./90,
  sélections, âge) captent déjà l'essentiel de cette info — pas la peine d'investir
  dans la version propre.

## Verdict final

Sur les trois pistes testées, **une seule (l'Elo national) apporte un vrai gain**, et il
reste modeste. Ça confirme ce qu'on soupçonnait déjà dans le rapport principal : le
modèle est proche du plafond atteignable avec ce type de données — le facteur limitant
n'est plus l'algorithme ni les features faciles à ajouter, c'est l'info qui nous manque
structurellement (situation financière des clubs, clauses contractuelles, etc.).

**Décision à prendre en groupe** : intégrer l'Elo national dans le pipeline officiel
(petit gain, mais propre et reproductible), ou considérer que ce n'est pas assez
significatif pour complexifier le projet à ce stade.

**État de la branche** : rien n'a été fusionné dans `main`. Tous les scripts de cette
exploration (`test_elo_feature.py`, `test_club_elo_feature.py`,
`test_player_rating_feature.py`, `src/elo.py`, `src/player_rating.py`) sont sur la
branche `feature/national-team-elo`, isolés du pipeline principal.

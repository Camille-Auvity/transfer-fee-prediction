"""Per-player rating via regularised adjusted plus-minus (APM), computed from
club match lineups (`transfermarkt data/game_lineups.csv`) and results
(`transfermarkt data/games.csv`).

Unlike Elo, players don't play "against" each other directly — a team wins
or loses, not an individual — so this is a *different* technique: a ridge
regression of the match goal difference on which players were on the pitch
for each side (+1 home, -1 away, 0 absent), which isolates each player's
average marginal contribution to their team's goal difference, teammates
and opponents held constant (regularisation is essential here because
teammates who always play together are highly collinear).

IMPORTANT CAVEAT: this is a single STATIC fit on the player's entire
career history (not a time-varying rating re-estimated as of each transfer
date like src/elo.py's team/club Elo). A player's rating here is informed
by matches played *after* a given transfer too, which is look-ahead leakage.
This module exists purely to get a quick read on whether a player-level
signal is worth the much larger engineering effort of a leak-free,
time-varying version — a positive result here is an optimistic upper bound,
not a result that could be used as-is in the final product.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge

from .elo import CLUB_COMPETITION_TYPES, GAMES_CSV
from .config import PROJECT_ROOT

LINEUPS_CSV = PROJECT_ROOT / "transfermarkt data" / "game_lineups.csv"


def load_lineups_and_games():
    games = pd.read_csv(
        GAMES_CSV, usecols=["game_id", "date", "competition_type", "home_club_id", "away_club_id", "home_club_goals", "away_club_goals"],
        parse_dates=["date"],
    )
    games = games[games["competition_type"].isin(CLUB_COMPETITION_TYPES)].copy()
    games["goal_diff"] = games["home_club_goals"] - games["away_club_goals"]

    lineups = pd.read_csv(LINEUPS_CSV, usecols=["game_id", "player_id", "club_id"])
    return lineups, games


def build_design_matrix(lineups: pd.DataFrame, games: pd.DataFrame):
    """Returns (X, y, player_ids): X is a sparse (n_games x n_players) matrix
    with +1/-1 for a player's side in that game, y is the goal difference,
    and player_ids[j] is the player_id of column j."""
    merged = lineups.merge(
        games[["game_id", "home_club_id", "away_club_id", "goal_diff"]], on="game_id", how="inner",
    )
    merged["side"] = np.where(
        merged["club_id"] == merged["home_club_id"], 1,
        np.where(merged["club_id"] == merged["away_club_id"], -1, 0),
    )
    merged = merged[merged["side"] != 0]

    distinct_games = merged.drop_duplicates("game_id")[["game_id", "goal_diff"]].reset_index(drop=True)
    game_pos = pd.Series(np.arange(len(distinct_games)), index=distinct_games["game_id"])

    player_ids = np.sort(merged["player_id"].unique())
    player_pos = pd.Series(np.arange(len(player_ids)), index=player_ids)

    row = merged["game_id"].map(game_pos).to_numpy()
    col = merged["player_id"].map(player_pos).to_numpy()
    data = merged["side"].to_numpy(dtype=float)

    X = sp.coo_matrix((data, (row, col)), shape=(len(distinct_games), len(player_ids))).tocsr()
    y = distinct_games["goal_diff"].to_numpy(dtype=float)
    return X, y, player_ids


def fit_player_ratings(X: sp.csr_matrix, y: np.ndarray, player_ids: np.ndarray, alpha: float = 300.0) -> pd.Series:
    """Ridge-regularised adjusted plus-minus: one static coefficient per
    player_id, fit on the player's full match history (see module-level
    caveat about look-ahead leakage)."""
    model = Ridge(alpha=alpha, solver="sparse_cg", fit_intercept=True)
    model.fit(X, y)
    return pd.Series(model.coef_, index=player_ids, name="player_apm_rating")

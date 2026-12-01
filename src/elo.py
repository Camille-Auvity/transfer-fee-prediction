"""Elo ratings for national football teams, computed from the martj42
\"international_results\" match history (see international_results_data/),
used to test whether a player's national-team strength at the time of
transfer helps predict the transfer fee.

Experimental module on branch `feature/national-team-elo` — not wired into
the main pipeline (`src/models.py`, `main.py`) yet. Uses the standard World
Football Elo Rating methodology (as documented by eloratings.net): a
home-advantage adjustment, a goal-difference weight, and a match-importance
K-factor, applied match by match in chronological order.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR, PROJECT_ROOT

sns.set_theme(style="whitegrid", context="notebook")

RESULTS_CSV = PROJECT_ROOT / "international_results_data" / "results.csv"
SHOOTOUTS_CSV = PROJECT_ROOT / "international_results_data" / "shootouts.csv"

INITIAL_RATING = 1500.0
HOME_ADVANTAGE = 100.0

# Aligns country_of_citizenship values (Transfermarkt naming, in transfer_panel.csv)
# with the team names used in results.csv (martj42/international_results naming).
COUNTRY_NAME_ALIASES = {
    "Türkiye": "Turkey",
    "Cote d'Ivoire": "Ivory Coast",
    "Korea, South": "South Korea",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Ireland": "Republic of Ireland",
    "The Gambia": "Gambia",
    "Curacao": "Curaçao",
    "Hongkong": "Hong Kong",
    "Chinese Taipei": "Taiwan",
}


def load_match_results() -> pd.DataFrame:
    """Loads results.csv, flagging matches settled by a penalty shootout:
    for Elo purposes a shootout still counts as a draw, since the 90/120
    minutes ended level (standard eloratings.net convention)."""
    results = pd.read_csv(RESULTS_CSV, parse_dates=["date"])
    shootouts = pd.read_csv(SHOOTOUTS_CSV, parse_dates=["date"])
    results = results.merge(
        shootouts[["date", "home_team", "away_team"]].assign(decided_by_shootout=True),
        on=["date", "home_team", "away_team"], how="left",
    )
    results["decided_by_shootout"] = results["decided_by_shootout"].fillna(False)
    return results.sort_values("date").reset_index(drop=True)


def _goal_diff_weight(diff: int) -> float:
    diff = abs(diff)
    if diff <= 1:
        return 1.0
    if diff == 2:
        return 1.5
    return (11 + diff) / 8


def _k_factor(tournament: str) -> float:
    t = str(tournament).lower()
    if t == "friendly":
        return 20.0
    if "world cup" in t and "qualif" not in t:
        return 60.0
    if "qualif" in t:
        return 40.0
    if any(kw in t for kw in ["cup", "championship", "euro", "copa", "nations", "confederations"]):
        return 40.0
    return 30.0


def _run_elo_engine(
    entity_home: np.ndarray, entity_away: np.ndarray,
    score_home: np.ndarray, score_away: np.ndarray,
    dates: np.ndarray, k: np.ndarray, neutral: np.ndarray,
) -> pd.DataFrame:
    """Generic sequential Elo engine, shared by the national-team and the
    club computations: processes matches in chronological order (the caller
    must have sorted them already), updating a rating per entity (a country
    or a club) after each match. Returns a long table: entity, date, elo_after."""
    ratings: dict = {}
    rows = []
    for home, away, s_home, s_away, date, k_i, is_neutral in zip(
        entity_home, entity_away, score_home, score_away, dates, k, neutral,
    ):
        r_home = ratings.get(home, INITIAL_RATING)
        r_away = ratings.get(away, INITIAL_RATING)

        if is_neutral:
            adj_home, adj_away = r_home, r_away
        else:
            adj_home, adj_away = r_home + HOME_ADVANTAGE, r_away

        we_home = 1.0 / (1.0 + 10 ** ((adj_away - adj_home) / 400.0))

        diff = s_home - s_away
        if diff > 0:
            w_home = 1.0
        elif diff < 0:
            w_home = 0.0
        else:
            w_home = 0.5  # draws, including those decided by a shootout

        g = _goal_diff_weight(diff)
        delta = k_i * g * (w_home - we_home)

        r_home_new = r_home + delta
        r_away_new = r_away - delta
        ratings[home] = r_home_new
        ratings[away] = r_away_new

        rows.append((home, date, r_home_new))
        rows.append((away, date, r_away_new))

    history = pd.DataFrame(rows, columns=["entity", "date", "elo_after"])
    return history.sort_values("date").reset_index(drop=True)


def compute_elo_history(results: pd.DataFrame) -> pd.DataFrame:
    """National-team Elo history (one rating per country), from results.csv."""
    results = results.sort_values("date")
    k = results["tournament"].apply(_k_factor).to_numpy()
    history = _run_elo_engine(
        results["home_team"].to_numpy(), results["away_team"].to_numpy(),
        results["home_score"].to_numpy(), results["away_score"].to_numpy(),
        results["date"].to_numpy(), k, results["neutral"].to_numpy(),
    )
    return history.rename(columns={"entity": "team"})


def attach_elo_feature(
    transfer_full: pd.DataFrame, elo_history: pd.DataFrame, country_col: str = "country_of_citizenship",
) -> pd.Series:
    """For each transfer, looks up the player's national team's Elo rating as
    of the most recent international match up to and including the transfer
    date. Returns NaN when the country has no match history yet (e.g. very
    small federations), to be imputed like the project's other sparse
    numeric features."""
    tf = transfer_full[[country_col, "date"]].copy()
    tf["country_std"] = tf[country_col].replace(COUNTRY_NAME_ALIASES)
    tf["_orig_order"] = np.arange(len(tf))
    tf = tf.sort_values("date")

    elo_sorted = elo_history.rename(columns={"team": "country_std"}).sort_values("date")

    merged = pd.merge_asof(
        tf, elo_sorted, on="date", by="country_std", direction="backward", allow_exact_matches=True,
    )
    merged = merged.sort_values("_orig_order")
    return pd.Series(merged["elo_after"].values, index=transfer_full.index, name="player_nation_elo")


def plot_before_after(fee_level_df: pd.DataFrame, filename: str = "elo_feature_comparison.png"):
    """Before/after bar chart (plus the Transfermarkt benchmark for scale) on
    R2(log fee) and median fee % error, mirroring the style of
    tuning_vs_benchmark.png used elsewhere in the project."""
    order = ["Transfermarkt Alone (spread=0)", "XGBoost (current features)", "XGBoost (+ national-team Elo)"]
    colors = {
        "Transfermarkt Alone (spread=0)": "#c0392b",
        "XGBoost (current features)": "#95a5a6",
        "XGBoost (+ national-team Elo)": "#2ecc71",
    }
    df = fee_level_df.set_index("Model").loc[order].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.barplot(data=df, x="Model", y="R2 (log_fee)", hue="Model", palette=colors, legend=False, ax=axes[0])
    axes[0].set_title("R² on log(fee)\n(higher is better)")
    axes[0].set_xlabel("")
    axes[0].set_xticklabels(["Transfermarkt\nalone", "XGBoost\n(before)", "XGBoost\n(+ Elo)"])

    sns.barplot(data=df, x="Model", y="Median % Err", hue="Model", palette=colors, legend=False, ax=axes[1])
    axes[1].set_title("Median fee % error\n(lower is better)")
    axes[1].set_xlabel("")
    axes[1].set_xticklabels(["Transfermarkt\nalone", "XGBoost\n(before)", "XGBoost\n(+ Elo)"])

    for ax in axes:
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=9, padding=2)

    fig.suptitle("Effect of adding the national-team Elo feature")
    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_feature_importance(
    model, feature_names, highlight: str = "player_nation_elo",
    filename: str = "elo_feature_importance.png", top_n: int = 15,
):
    """Top-N feature importances of the model trained WITH the Elo feature,
    with the Elo bar highlighted so its rank is visible at a glance."""
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(top_n)
    colors = ["#2ecc71" if name == highlight else "#5b8bb0" for name in importances.index]

    plt.figure(figsize=(8, 6))
    plt.barh(importances.index[::-1], importances.values[::-1], color=colors[::-1])
    plt.title(f"Top {top_n} feature importances --- XGBoost (+ national-team Elo)")
    plt.xlabel("Importance")
    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


# ----------------------------------------------------------------------
# Club Elo (from transfermarkt data/games.csv), to test whether the selling
# and buying clubs' own sporting strength explains part of the fee, closer
# to Poli et al. (2024)'s "sporting level" idea than the national-team Elo.
# ----------------------------------------------------------------------

GAMES_CSV = PROJECT_ROOT / "transfermarkt data" / "games.csv"

# Only genuine club-vs-club competitive matches; "national_team_competition"
# rows in this file are actually country fixtures (mislabelled club IDs), and
# "other" is unclear, so both are excluded from the club Elo computation.
CLUB_COMPETITION_TYPES = ["domestic_league", "domestic_cup", "international_cup"]


def load_club_games() -> pd.DataFrame:
    games = pd.read_csv(GAMES_CSV, parse_dates=["date"])
    games = games[games["competition_type"].isin(CLUB_COMPETITION_TYPES)].copy()
    return games.sort_values("date").reset_index(drop=True)


def _club_k_factor(competition_type: str) -> float:
    return {"international_cup": 40.0, "domestic_league": 30.0, "domestic_cup": 25.0}.get(competition_type, 25.0)


def compute_club_elo_history(games: pd.DataFrame) -> pd.DataFrame:
    """Club Elo history (one rating per club_id), from transfermarkt data/games.csv.
    No neutral-ground adjustment: the file does not flag it, and the vast
    majority of club fixtures are played at one team's own stadium."""
    games = games.sort_values("date")
    k = games["competition_type"].apply(_club_k_factor).to_numpy()
    neutral = np.zeros(len(games), dtype=bool)
    history = _run_elo_engine(
        games["home_club_id"].to_numpy(), games["away_club_id"].to_numpy(),
        games["home_club_goals"].to_numpy(), games["away_club_goals"].to_numpy(),
        games["date"].to_numpy(), k, neutral,
    )
    return history.rename(columns={"entity": "club_id"})


def attach_club_elo_features(transfer_full: pd.DataFrame, club_elo_history: pd.DataFrame) -> pd.DataFrame:
    """For each transfer, looks up the selling club's and the buying club's
    Elo rating as of the most recent fixture up to and including the
    transfer date. Returns a DataFrame with two columns: from_club_elo,
    to_club_elo (NaN when a club has no match history in the file)."""
    elo_sorted = club_elo_history.rename(columns={"club_id": "_club_id"}).sort_values("date")

    def lookup(id_col: str, out_name: str) -> pd.Series:
        tf = transfer_full[[id_col, "date"]].copy()
        tf["_club_id"] = tf[id_col]
        tf["_orig_order"] = np.arange(len(tf))
        tf = tf.sort_values("date")
        merged = pd.merge_asof(
            tf, elo_sorted, on="date", by="_club_id", direction="backward", allow_exact_matches=True,
        )
        merged = merged.sort_values("_orig_order")
        return pd.Series(merged["elo_after"].values, index=transfer_full.index, name=out_name)

    return pd.DataFrame({
        "from_club_elo": lookup("from_club_id", "from_club_elo"),
        "to_club_elo": lookup("to_club_id", "to_club_elo"),
    })

"""Experimental script (branch `feature/national-team-elo`): tests whether a
per-player rating (regularised adjusted plus-minus, see src/player_rating.py)
improves the model on top of the national-team Elo.

CAVEAT: the player rating here is a single STATIC fit on each player's
entire match history, not re-estimated as of each transfer date like the
Elo features — so it has look-ahead leakage (ratings use future matches too).
This is a quick, deliberately optimistic read on whether a player-level
signal exists at all, before deciding whether the much larger effort of a
leak-free, time-varying version would be worth it. Does not modify the main
pipeline.

Usage:
    python test_player_rating_feature.py
"""

import time

from xgboost import XGBRegressor

from src import data_loading, dataset, elo, evaluation, features, player_rating
from src.config import TABLES_DIR
from src.models import XGBOOST_PARAMS


def main():
    print("=" * 70)
    print("1. Building the player rating (ridge APM on club lineups)")
    print("=" * 70)
    t0 = time.time()
    lineups, games = player_rating.load_lineups_and_games()
    print(f"{len(lineups):,} lineup rows, {len(games):,} club matches")
    X_pm, y_pm, player_ids = player_rating.build_design_matrix(lineups, games)
    print(f"Design matrix: {X_pm.shape[0]:,} games x {X_pm.shape[1]:,} players, nnz={X_pm.nnz:,}")
    ratings = player_rating.fit_player_ratings(X_pm, y_pm, player_ids)
    print(f"Fitted in {time.time() - t0:.0f}s. Rating distribution:\n{ratings.describe()}")

    print("\n" + "=" * 70)
    print("2. Reconstructing the transfer panel and attaching features")
    print("=" * 70)
    transfer_full_raw = data_loading.build_transfer_full()

    results = elo.load_match_results()
    national_elo_history = elo.compute_elo_history(results)
    national_elo_series = elo.attach_elo_feature(transfer_full_raw, national_elo_history)

    player_apm_series = transfer_full_raw["player_id"].map(ratings)
    print(f"Player rating coverage: {player_apm_series.notna().mean():.1%} of transfers")

    transfer_full = features.build_feature_table(transfer_full_raw.copy())
    transfer_full["player_nation_elo"] = national_elo_series
    transfer_full["is_missing_player_nation_elo"] = national_elo_series.isna().astype(float)
    transfer_full["player_apm_rating"] = player_apm_series
    transfer_full["is_missing_player_apm_rating"] = player_apm_series.isna().astype(float)

    final_data = dataset.build_final_data(transfer_full)
    split = dataset.build_model_split(final_data, transfer_full)

    print("\n" + "=" * 70)
    print("3. Training XGBoost: baseline vs. + national Elo vs. + national Elo + player rating")
    print("=" * 70)
    nat_cols = ["player_nation_elo", "is_missing_player_nation_elo"]
    apm_cols = ["player_apm_rating", "is_missing_player_apm_rating"]

    variants = {
        "XGBoost (current features)": (split.X_train.drop(columns=nat_cols + apm_cols), split.X_test.drop(columns=nat_cols + apm_cols)),
        "XGBoost (+ national Elo)": (split.X_train.drop(columns=apm_cols), split.X_test.drop(columns=apm_cols)),
        "XGBoost (+ player rating only)": (split.X_train.drop(columns=nat_cols), split.X_test.drop(columns=nat_cols)),
        "XGBoost (+ national Elo + player rating)": (split.X_train, split.X_test),
    }

    predictions = {}
    fitted_full_model = None
    for name, (X_tr, X_te) in variants.items():
        model = XGBRegressor(**XGBOOST_PARAMS)
        model.fit(X_tr, split.y_train)
        predictions[name] = model.predict(X_te)
        if name == "XGBoost (+ national Elo + player rating)":
            fitted_full_model = model
        print(f"Trained {name}")

    print("\n" + "=" * 70)
    print("4. Out-of-sample comparison (LEAKY player rating -- upper-bound read only)")
    print("=" * 70)
    results_df = evaluation.evaluate_regression_models(split.y_test, predictions)
    print(results_df.round(4))
    results_df.round(4).to_csv(TABLES_DIR / "player_rating_feature_comparison.csv", index=False)

    fee_level_df = evaluation.evaluate_fee_level_metrics(split.y_test, split.X_test, predictions)
    print("\n--- Fee-level comparison, with Transfermarkt benchmark ---")
    print(fee_level_df.round(3))
    fee_level_df.round(3).to_csv(TABLES_DIR / "player_rating_feature_fee_level_comparison.csv", index=False)

    importances = fitted_full_model.feature_importances_
    cols = list(split.X_train.columns)
    for feat in ["player_apm_rating", "player_nation_elo"]:
        rank = (-importances).argsort().tolist().index(cols.index(feat)) + 1
        print(f"{feat} feature-importance rank: {rank} / {len(cols)}")

    print("\nTerminé. Tableaux -> outputs/tables/player_rating_feature_*.csv")


if __name__ == "__main__":
    main()

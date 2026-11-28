"""Experimental script (branch `feature/national-team-elo`): tests whether
adding the selling and buying clubs' own Elo rating (computed from club
match results in `transfermarkt data/games.csv`, see src/elo.py) helps on
top of the national-team Elo tested in test_elo_feature.py.

Trains three variants on the identical chronological split: the current
feature set, + national-team Elo, and + national-team Elo + club Elo.
Does not modify the main pipeline.

Usage:
    python test_club_elo_feature.py
"""

from xgboost import XGBRegressor

from src import data_loading, dataset, elo, evaluation, features
from src.config import TABLES_DIR
from src.models import XGBOOST_PARAMS


def main():
    print("=" * 70)
    print("1. Building the national-team and club Elo rating histories")
    print("=" * 70)
    results = elo.load_match_results()
    national_elo_history = elo.compute_elo_history(results)

    games = elo.load_club_games()
    print(f"{len(games):,} club matches, {games['date'].min().date()} -> {games['date'].max().date()}")
    club_elo_history = elo.compute_club_elo_history(games)

    print("\n" + "=" * 70)
    print("2. Reconstructing the transfer panel and attaching both Elo features")
    print("=" * 70)
    transfer_full_raw = data_loading.build_transfer_full()
    national_elo_series = elo.attach_elo_feature(transfer_full_raw, national_elo_history)
    club_elo_df = elo.attach_club_elo_features(transfer_full_raw, club_elo_history)
    print(f"National-team Elo coverage: {national_elo_series.notna().mean():.1%}")
    print(f"From-club Elo coverage: {club_elo_df['from_club_elo'].notna().mean():.1%}")
    print(f"To-club Elo coverage: {club_elo_df['to_club_elo'].notna().mean():.1%}")

    transfer_full = features.build_feature_table(transfer_full_raw.copy())
    transfer_full["player_nation_elo"] = national_elo_series
    transfer_full["is_missing_player_nation_elo"] = national_elo_series.isna().astype(float)
    transfer_full["from_club_elo"] = club_elo_df["from_club_elo"]
    transfer_full["to_club_elo"] = club_elo_df["to_club_elo"]
    transfer_full["is_missing_from_club_elo"] = club_elo_df["from_club_elo"].isna().astype(float)
    transfer_full["is_missing_to_club_elo"] = club_elo_df["to_club_elo"].isna().astype(float)

    final_data = dataset.build_final_data(transfer_full)
    split = dataset.build_model_split(final_data, transfer_full)

    print("\n" + "=" * 70)
    print("3. Training XGBoost: baseline vs. + national Elo vs. + national Elo + club Elo")
    print("=" * 70)
    national_elo_cols = ["player_nation_elo", "is_missing_player_nation_elo"]
    club_elo_cols = ["from_club_elo", "to_club_elo", "is_missing_from_club_elo", "is_missing_to_club_elo"]

    all_elo_cols = national_elo_cols + club_elo_cols
    to_elo_cols = ["to_club_elo", "is_missing_to_club_elo"]
    from_elo_cols = ["from_club_elo", "is_missing_from_club_elo"]

    variants = {
        "XGBoost (current features)": (split.X_train.drop(columns=all_elo_cols), split.X_test.drop(columns=all_elo_cols)),
        "XGBoost (+ national Elo only)": (split.X_train.drop(columns=club_elo_cols), split.X_test.drop(columns=club_elo_cols)),
        "XGBoost (+ club Elo only, both clubs)": (split.X_train.drop(columns=national_elo_cols), split.X_test.drop(columns=national_elo_cols)),
        "XGBoost (+ to_club_elo only)": (split.X_train.drop(columns=national_elo_cols + from_elo_cols), split.X_test.drop(columns=national_elo_cols + from_elo_cols)),
        "XGBoost (+ from_club_elo only)": (split.X_train.drop(columns=national_elo_cols + to_elo_cols), split.X_test.drop(columns=national_elo_cols + to_elo_cols)),
        "XGBoost (+ national + club Elo)": (split.X_train, split.X_test),
        "XGBoost (+ national + to_club_elo)": (split.X_train.drop(columns=from_elo_cols), split.X_test.drop(columns=from_elo_cols)),
    }

    predictions = {}
    fitted_full_model = None
    for name, (X_tr, X_te) in variants.items():
        model = XGBRegressor(**XGBOOST_PARAMS)
        model.fit(X_tr, split.y_train)
        predictions[name] = model.predict(X_te)
        if name == "XGBoost (+ national + club Elo)":
            fitted_full_model = model
        print(f"Trained {name}")

    print("\n" + "=" * 70)
    print("4. Out-of-sample comparison")
    print("=" * 70)
    results_df = evaluation.evaluate_regression_models(split.y_test, predictions)
    print(results_df.round(4))
    results_df.round(4).to_csv(TABLES_DIR / "club_elo_feature_comparison.csv", index=False)

    fee_level_df = evaluation.evaluate_fee_level_metrics(split.y_test, split.X_test, predictions)
    print("\n--- Fee-level comparison, with Transfermarkt benchmark ---")
    print(fee_level_df.round(3))
    fee_level_df.round(3).to_csv(TABLES_DIR / "club_elo_feature_fee_level_comparison.csv", index=False)

    importances = fitted_full_model.feature_importances_
    cols = list(split.X_train.columns)
    for feat in ["from_club_elo", "to_club_elo", "player_nation_elo"]:
        rank = (-importances).argsort().tolist().index(cols.index(feat)) + 1
        print(f"{feat} feature-importance rank: {rank} / {len(cols)}")

    print("\nTerminé. Tableaux -> outputs/tables/club_elo_feature_*.csv")


if __name__ == "__main__":
    main()

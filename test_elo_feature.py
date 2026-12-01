"""Experimental script (branch `feature/national-team-elo`): tests whether
adding the player's national-team Elo rating (computed from international
match history, see src/elo.py) as a feature improves the tuned XGBoost model
out-of-sample, compared to the current feature set.

Trains both variants on the identical chronological split (same rows, same
order) so the only difference is the presence of the new column. Does not
modify the main pipeline.

Usage:
    python test_elo_feature.py
"""

import numpy as np
from xgboost import XGBRegressor

from src import data_loading, dataset, elo, evaluation, features
from src.config import TABLES_DIR
from src.models import XGBOOST_PARAMS


def main():
    print("=" * 70)
    print("1. Building the national-team Elo rating history")
    print("=" * 70)
    results = elo.load_match_results()
    print(f"{len(results):,} international matches, {results['date'].min().date()} -> {results['date'].max().date()}")
    elo_history = elo.compute_elo_history(results)

    print("\n" + "=" * 70)
    print("2. Reconstructing the transfer panel and attaching the Elo feature")
    print("=" * 70)
    transfer_full_raw = data_loading.build_transfer_full()
    elo_series = elo.attach_elo_feature(transfer_full_raw, elo_history)
    print(f"Coverage: {elo_series.notna().mean():.1%} of transfers matched to a national-team rating")

    transfer_full = features.build_feature_table(transfer_full_raw.copy())
    transfer_full["player_nation_elo"] = elo_series
    transfer_full["is_missing_player_nation_elo"] = elo_series.isna().astype(float)

    final_data = dataset.build_final_data(transfer_full)
    split = dataset.build_model_split(final_data, transfer_full)

    print("\n" + "=" * 70)
    print("3. Training XGBoost with vs. without the Elo feature (identical split)")
    print("=" * 70)
    # XGBoost handles missing values natively (same convention as the other
    # sparse features already in the pipeline, e.g. years_to_contract_expiration),
    # so the Elo column is left as-is, with its NaNs, rather than imputed.
    elo_cols = ["player_nation_elo", "is_missing_player_nation_elo"]
    X_train_base = split.X_train.drop(columns=elo_cols)
    X_test_base = split.X_test.drop(columns=elo_cols)
    X_train_elo = split.X_train
    X_test_elo = split.X_test

    model_base = XGBRegressor(**XGBOOST_PARAMS)
    model_base.fit(X_train_base, split.y_train)
    pred_base = model_base.predict(X_test_base)

    model_elo = XGBRegressor(**XGBOOST_PARAMS)
    model_elo.fit(X_train_elo, split.y_train)
    pred_elo = model_elo.predict(X_test_elo)

    print("\n" + "=" * 70)
    print("4. Out-of-sample comparison")
    print("=" * 70)
    predictions = {
        "XGBoost (current features)": pred_base,
        "XGBoost (+ national-team Elo)": pred_elo,
    }
    results_df = evaluation.evaluate_regression_models(split.y_test, predictions)
    print(results_df.round(4))
    results_df.round(4).to_csv(TABLES_DIR / "elo_feature_comparison.csv", index=False)

    fee_level_df = evaluation.evaluate_fee_level_metrics(split.y_test, split.X_test, predictions)
    print("\n--- Fee-level comparison, with Transfermarkt benchmark ---")
    print(fee_level_df.round(3))
    fee_level_df.round(3).to_csv(TABLES_DIR / "elo_feature_fee_level_comparison.csv", index=False)

    # Where does the Elo feature rank among the others, if included?
    importances = model_elo.feature_importances_
    elo_rank = (-importances).argsort().tolist().index(list(X_train_elo.columns).index("player_nation_elo")) + 1
    print(f"\nplayer_nation_elo feature-importance rank: {elo_rank} / {len(X_train_elo.columns)}")

    print("\n" + "=" * 70)
    print("5. Graphiques")
    print("=" * 70)
    elo.plot_before_after(fee_level_df)
    elo.plot_feature_importance(model_elo, X_train_elo.columns)

    print("\nTerminé.")
    print("  Tableaux -> outputs/tables/elo_feature_*.csv")
    print("  Graphiques -> outputs/figures/elo_feature_comparison.png, elo_feature_importance.png")


if __name__ == "__main__":
    main()

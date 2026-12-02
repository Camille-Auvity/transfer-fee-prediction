"""Script optionnel : reconstruit le pipeline principal (avec la feature Elo)
et trace un diagramme de Pareto des importances de variables du meilleur
modèle d'arbres (barres triées + courbe de pourcentage cumulé), pour le
rapport. N'écrit rien dans le pipeline principal ni dans main.py.

Usage:
    python plot_feature_importance_pareto.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import data_loading, dataset, elo, evaluation, features, models
from src.config import FIGURES_DIR, TABLES_DIR


def main():
    print("=" * 70)
    print("1. Reconstruction des données (avec la feature Elo) et du split")
    print("=" * 70)
    transfer_full = data_loading.build_transfer_full()
    transfer_full = features.build_feature_table(transfer_full)
    national_elo_history = elo.compute_elo_history(elo.load_match_results())
    national_elo_series = elo.attach_elo_feature(transfer_full, national_elo_history)
    transfer_full["player_nation_elo"] = national_elo_series
    transfer_full["is_missing_player_nation_elo"] = national_elo_series.isna().astype(float)

    final_data = dataset.build_final_data(transfer_full)
    split = dataset.build_model_split(final_data, transfer_full)

    print("\n" + "=" * 70)
    print("2. Entraînement des modèles")
    print("=" * 70)
    trained = models.train_all_models(split.X_train, split.y_train, split.X_test)
    results_df = evaluation.evaluate_regression_models(split.y_test, trained.predictions)

    print("\n" + "=" * 70)
    print("3. Importances de variables du meilleur modèle d'arbres")
    print("=" * 70)
    best_tree_name, feat_imp, _ = evaluation.plot_feature_importance(
        results_df, trained.fitted_models, trained.linear_models,
        split.X_train, split.X_test, split.y_test,
    )
    print(f"Meilleur modèle d'arbres : {best_tree_name}")

    # Toutes les variables (pas seulement le top 15), pour le % cumulé exact
    full_importances = trained.fitted_models[best_tree_name].feature_importances_
    full_feat_imp = pd.Series(full_importances, index=split.X_train.columns).sort_values(ascending=False)
    full_feat_imp.to_csv(TABLES_DIR / "feature_importance_full.csv", header=["importance"])

    top_n = 15
    top_feat_imp = full_feat_imp.head(top_n)
    cum_pct_top = 100 * top_feat_imp.cumsum() / full_feat_imp.sum()

    print("\n" + "=" * 70)
    print("4. Diagramme de Pareto")
    print("=" * 70)
    plt.rcParams["font.family"] = "sans-serif"
    pretty_labels = [f.replace("_", " ") for f in top_feat_imp.index]

    fig, ax1 = plt.subplots(figsize=(9.5, 6))
    x = np.arange(len(top_feat_imp))

    bar_colors = plt.cm.Blues(np.linspace(0.85, 0.4, len(top_feat_imp)))
    bars = ax1.bar(x, 100 * top_feat_imp.values / full_feat_imp.sum(), color=bar_colors,
                    edgecolor="white", linewidth=0.8, zorder=3, width=0.65)
    for bar, val in zip(bars, 100 * top_feat_imp.values / full_feat_imp.sum()):
        ax1.annotate(f"{val:.1f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center",
                     fontsize=8, color="#2c3e50")

    ax1.set_xticks(x)
    ax1.set_xticklabels(pretty_labels, rotation=42, ha="right", fontsize=9)
    ax1.set_ylabel("Share of total feature importance (%)", fontsize=10.5)
    ax1.set_title(f"Pareto chart of feature importance — {best_tree_name}",
                   fontsize=13, fontweight="bold", pad=14)
    ax1.yaxis.grid(True, linestyle="-", linewidth=0.5, color="#dddddd", zorder=0)
    ax1.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    ax1.spines["left"].set_color("#888888")
    ax1.spines["bottom"].set_color("#888888")
    ax1.tick_params(colors="#444444")

    ax2 = ax1.twinx()
    ax2.plot(x, cum_pct_top.values, color="#d1495b", marker="o", markersize=5,
              markerfacecolor="white", markeredgewidth=1.6, linewidth=2.2, zorder=4,
              label="Cumulative share")
    ax2.axhline(80, color="#999999", linestyle="--", linewidth=1, zorder=1)
    ax2.text(len(top_feat_imp) - 0.3, 81.5, "80% threshold", ha="right", fontsize=8.5,
              color="#777777", style="italic")
    ax2.set_ylabel("Cumulative share of total importance (%)", fontsize=10.5, color="#d1495b")
    ax2.set_ylim(0, 108)
    ax2.tick_params(axis="y", colors="#d1495b")
    for spine in ["top"]:
        ax2.spines[spine].set_visible(False)
    ax2.spines["right"].set_color("#d1495b")

    fig.tight_layout()
    out_path = FIGURES_DIR / "feature_importance_pareto.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    n_for_80 = int((cum_pct_top <= 80).sum()) + 1
    print(f"Graphique -> {out_path}")
    print(f"{n_for_80} variables cumulent déjà ~80% de l'importance totale du modèle.")
    print(f"Top 5 variables : {list(top_feat_imp.index[:5])}")


if __name__ == "__main__":
    main()

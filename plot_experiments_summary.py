"""Consolidates the three feature experiments on this branch (national-team
Elo, club Elo, player rating) into two summary figures for sharing with the
team. Reads the already-saved comparison tables, does not retrain anything.

Usage:
    python plot_experiments_summary.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TABLES_DIR

sns.set_theme(style="whitegrid", context="notebook")

FAMILY_COLORS = {
    "Benchmark": "#c0392b",
    "Baseline": "#95a5a6",
    "National Elo": "#2ecc71",
    "Club Elo": "#e67e22",
    "Player rating": "#9b59b6",
}

# Which family each model name belongs to, and a short display label.
VARIANT_INFO = {
    "Transfermarkt Alone (spread=0)": ("Benchmark", "Transfermarkt alone"),
    "XGBoost (current features)": ("Baseline", "Baseline (current features)"),
    "XGBoost (+ national Elo)": ("National Elo", "+ National-team Elo"),
    "XGBoost (+ national-team Elo)": ("National Elo", "+ National-team Elo"),
    "XGBoost (+ national Elo only)": ("National Elo", "+ National-team Elo"),
    "XGBoost (+ club Elo only, both clubs)": ("Club Elo", "+ Club Elo (both clubs)"),
    "XGBoost (+ to_club_elo only)": ("Club Elo", "+ Buying-club Elo only"),
    "XGBoost (+ from_club_elo only)": ("Club Elo", "+ Selling-club Elo only"),
    "XGBoost (+ national + club Elo)": ("Club Elo", "+ National + club Elo"),
    "XGBoost (+ national + to_club_elo)": ("Club Elo", "+ National + buying-club Elo"),
    "XGBoost (+ player rating only)": ("Player rating", "+ Player rating only"),
    "XGBoost (+ national Elo + player rating)": ("Player rating", "+ National Elo + player rating"),
}

def load_consolidated() -> pd.DataFrame:
    # Later files post-date a refactor of src/elo.py's internals and are the
    # canonical numbers where a model name (e.g. "national Elo") was re-run
    # across scripts; concatenation order + de-duplication on the normalised
    # Label (not the raw, inconsistently-worded Model string) keeps the last one.
    files = [
        "elo_feature_fee_level_comparison.csv",
        "club_elo_feature_fee_level_comparison.csv",
        "player_rating_feature_fee_level_comparison.csv",
    ]
    all_rows = pd.concat([pd.read_csv(TABLES_DIR / f) for f in files], ignore_index=True)

    all_rows["Family"] = all_rows["Model"].map(lambda m: VARIANT_INFO.get(m, ("Other", m))[0])
    all_rows["Label"] = all_rows["Model"].map(lambda m: VARIANT_INFO.get(m, ("Other", m))[1])

    df = all_rows.drop_duplicates(subset="Label", keep="last").reset_index(drop=True)
    return df


def _plot_metric_summary(
    df: pd.DataFrame, metric: str, higher_is_better: bool, fmt: str, title: str, xlabel: str, filename: str,
):
    """Generic horizontal-bar comparison of every tested variant on one metric,
    excluding the Transfermarkt benchmark and zooming the axis so the (small)
    differences between our own variants are actually visible."""
    df = df[df["Family"] != "Benchmark"].sort_values(metric, ascending=not higher_is_better)
    colors = [FAMILY_COLORS.get(f, "#34495e") for f in df["Family"]]

    plt.figure(figsize=(9, 6.5))
    bars = plt.barh(df["Label"], df[metric], color=colors)
    plt.bar_label(bars, fmt=fmt, padding=3, fontsize=9)

    baseline_val = df.loc[df["Family"] == "Baseline", metric].iloc[0]
    plt.axvline(baseline_val, color="#2c3e50", ls="--", lw=1.2)

    lo, hi = df[metric].min(), df[metric].max()
    pad = (hi - lo) * 0.15
    if higher_is_better:
        plt.xlim(lo - pad * 2.2, hi + pad)
    else:
        plt.xlim(lo - pad, hi + pad * 2.2)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values() if c != FAMILY_COLORS["Benchmark"]]
    labels = [k for k in FAMILY_COLORS if k != "Benchmark"]
    plt.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.18),
        ncol=4, fontsize=8, title="Method family", frameon=False,
    )

    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_median_error_summary(df: pd.DataFrame, filename: str = "experiments_summary_error.png"):
    return _plot_metric_summary(
        df, metric="Median % Err", higher_is_better=False, fmt="%.2f%%",
        title="Toutes nos variantes testées : erreur médiane sur le montant du transfert",
        xlabel="Median fee % error (lower is better) --- zoomed in, excludes Transfermarkt alone (47.1%)",
        filename=filename,
    )


def plot_r2_summary(df: pd.DataFrame, filename: str = "experiments_summary_r2.png"):
    return _plot_metric_summary(
        df, metric="R2 (log_fee)", higher_is_better=True, fmt="%.4f",
        title="Toutes nos variantes testées : R² sur log(montant du transfert)",
        xlabel="R² on log(fee) (higher is better) --- zoomed in, excludes Transfermarkt alone (0.738)",
        filename=filename,
    )


def plot_coverage_summary(filename: str = "experiments_summary_coverage.png"):
    coverage = pd.DataFrame({
        "Feature": ["National-team Elo", "Buying-club Elo", "Selling-club Elo", "Player rating (APM)"],
        "Coverage (%)": [100.0, 72.5, 63.4, 97.8],
        "Family": ["National Elo", "Club Elo", "Club Elo", "Player rating"],
    })
    colors = [FAMILY_COLORS[f] for f in coverage["Family"]]

    plt.figure(figsize=(7, 4.5))
    bars = plt.bar(coverage["Feature"], coverage["Coverage (%)"], color=colors)
    plt.bar_label(bars, fmt="%.1f%%", padding=3)
    plt.ylim(0, 110)
    plt.ylabel("Part des transferts couverts (%)")
    plt.title("Couverture de chaque donnée externe\n(part des transferts avec une valeur non manquante)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    out_path = FIGURES_DIR / filename
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def main():
    df = load_consolidated()
    print(df[["Model", "Family", "Median % Err", "R2 (log_fee)"]].sort_values("Median % Err"))

    p1 = plot_median_error_summary(df)
    p2 = plot_r2_summary(df)
    p3 = plot_coverage_summary()
    print(f"\nGraphiques -> {p1}, {p2}, {p3}")


if __name__ == "__main__":
    main()

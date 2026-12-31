import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    EDA_SUMMARY_PATH,
    TARGET_COLUMN,
    VISUALIZATIONS_DIR,
)
from src.data_preprocessing import load_processed_dataset
from src.model_evaluation import (
    ACCENT_COLOR,
    HIGHLIGHT_COLOR,
    PRIMARY_COLOR,
    configure_plot_style,
)


def compute_eda_summary(dataframe: pd.DataFrame) -> Dict:
    numeric_df = dataframe.select_dtypes(include="number")
    correlations = (
        numeric_df.corr()[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
    )
    bedroom_stats = (
        dataframe.groupby("bedrooms")[TARGET_COLUMN]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    return {
        "rows": int(dataframe.shape[0]),
        "columns": int(dataframe.shape[1]),
        "column_names": list(dataframe.columns),
        "dtypes": {col: str(dtype) for col, dtype in dataframe.dtypes.items()},
        "missing_values": {
            col: int(count) for col, count in dataframe.isna().sum().items()
        },
        "target_stats": {
            "mean": round(float(dataframe[TARGET_COLUMN].mean()), 2),
            "median": round(float(dataframe[TARGET_COLUMN].median()), 2),
            "std": round(float(dataframe[TARGET_COLUMN].std()), 2),
            "min": round(float(dataframe[TARGET_COLUMN].min()), 2),
            "max": round(float(dataframe[TARGET_COLUMN].max()), 2),
            "q25": round(float(dataframe[TARGET_COLUMN].quantile(0.25)), 2),
            "q75": round(float(dataframe[TARGET_COLUMN].quantile(0.75)), 2),
        },
        "unique_zipcodes": int(dataframe["zipcode"].nunique()),
        "top_correlations": {
            col: round(float(val), 4) for col, val in correlations.items()
        },
        "bedrooms_avg_price": [
            {
                "bedrooms": int(row["bedrooms"]),
                "count": int(row["count"]),
                "mean_price": round(float(row["mean"]), 2),
                "median_price": round(float(row["median"]), 2),
            }
            for _, row in bedroom_stats.iterrows()
        ],
    }


def save_price_distribution_plot(
    dataframe: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "price_distribution.png"

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    sns.histplot(dataframe[TARGET_COLUMN], bins=50, kde=True, color=PRIMARY_COLOR, ax=ax)
    mean_price = float(dataframe[TARGET_COLUMN].mean())
    median_price = float(dataframe[TARGET_COLUMN].median())
    ax.axvline(
        mean_price,
        color=HIGHLIGHT_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Mean: ${mean_price:,.0f}",
    )
    ax.axvline(
        median_price,
        color="#0D9488",
        linestyle="-.",
        linewidth=2,
        label=f"Median: ${median_price:,.0f}",
    )
    ax.set_title("Distribution of Residential Property Prices", pad=12)
    ax.set_xlabel("Property Price (USD)")
    ax.set_ylabel("Number of Properties")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}"))
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_correlation_heatmap(
    dataframe: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "correlation_heatmap.png"

    selected_columns = [
        TARGET_COLUMN,
        "sqft_living",
        "grade",
        "sqft_above",
        "sqft_living15",
        "bathrooms",
        "view",
        "bedrooms",
        "sqft_basement",
        "floors",
        "waterfront",
        "property_age",
        "condition",
        "lat",
    ]
    corr_matrix = dataframe[selected_columns].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    fig, ax = plt.subplots(figsize=(11.5, 9), dpi=150)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix with House Price", pad=14)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_sqft_vs_price_plot(
    dataframe: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sqft_living_vs_price.png"

    sample_df = dataframe.sample(n=min(3500, len(dataframe)), random_state=42)
    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=150)
    sns.regplot(
        data=sample_df,
        x="sqft_living",
        y=TARGET_COLUMN,
        scatter_kws={"alpha": 0.28, "s": 18, "color": ACCENT_COLOR},
        line_kws={"color": HIGHLIGHT_COLOR, "linewidth": 2.2},
        ax=ax,
    )
    ax.set_title("Living Area (sq ft) vs. House Price", pad=12)
    ax.set_xlabel("Living Area (sq ft)")
    ax.set_ylabel("Property Price (USD)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"{x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}"))
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_bedrooms_vs_avg_price_plot(
    dataframe: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "bedrooms_vs_avg_price.png"

    grouped = (
        dataframe.loc[dataframe["bedrooms"] <= 8]
        .groupby("bedrooms", as_index=False)[TARGET_COLUMN]
        .mean()
    )
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    bars = ax.bar(
        grouped["bedrooms"].astype(str),
        grouped[TARGET_COLUMN],
        color=PRIMARY_COLOR,
        width=0.62,
    )
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 12000,
            f"${height:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )
    ax.set_title("Average House Price by Bedroom Count", pad=12)
    ax.set_xlabel("Number of Bedrooms")
    ax.set_ylabel("Average Property Price (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}"))
    ax.set_ylim(0, grouped[TARGET_COLUMN].max() * 1.16)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_feature_boxplots(
    dataframe: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "feature_boxplots.png"

    features = [
        (TARGET_COLUMN, "Property Price (USD)"),
        ("sqft_living", "Living Area (sq ft)"),
        ("sqft_above", "Above-Ground Area (sq ft)"),
        ("property_age", "Property Age (Years)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=150)
    for ax, (col, label) in zip(axes.flat, features):
        sns.boxplot(x=dataframe[col], color=ACCENT_COLOR, ax=ax, fliersize=2.5)
        ax.set_title(f"Distribution & Outliers: {label}", pad=8)
        ax.set_xlabel(label)
        if col == TARGET_COLUMN:
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}"))
        else:
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"{x:,.0f}"))

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_price_by_grade_plot(
    dataframe: pd.DataFrame, output_dir: Path = VISUALIZATIONS_DIR
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "price_by_grade.png"

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    sns.boxplot(
        data=dataframe,
        x="grade",
        y=TARGET_COLUMN,
        color=PRIMARY_COLOR,
        fliersize=2,
        ax=ax,
    )
    ax.set_title("House Price Distribution by Construction Grade", pad=12)
    ax.set_xlabel("Construction Grade (1 = Low, 13 = High)")
    ax.set_ylabel("Property Price (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}"))
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_exploratory_analysis(
    dataframe: pd.DataFrame = None,
) -> Dict:
    data = dataframe if dataframe is not None else load_processed_dataset()
    summary = compute_eda_summary(data)

    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EDA_SUMMARY_PATH.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)

    save_price_distribution_plot(data)
    save_correlation_heatmap(data)
    save_sqft_vs_price_plot(data)
    save_bedrooms_vs_avg_price_plot(data)
    save_feature_boxplots(data)
    save_price_by_grade_plot(data)
    return summary


if __name__ == "__main__":
    eda_summary = run_exploratory_analysis()
    print(f"EDA completed for {eda_summary['rows']} rows.")
    print("Top 5 positive correlations with price:")
    for feat, corr in list(eda_summary["top_correlations"].items())[:5]:
        print(f"  {feat}: {corr}")

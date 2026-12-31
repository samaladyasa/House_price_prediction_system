from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import VISUALIZATIONS_DIR

PRIMARY_COLOR = "#1B365D"
ACCENT_COLOR = "#2B6CB0"
HIGHLIGHT_COLOR = "#D97706"
NEUTRAL_LINE = "#64748B"


def configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "font.family": "DejaVu Sans",
        }
    )


def compute_regression_metrics(
    y_true: pd.Series, y_pred: np.ndarray
) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2_score": round(r2, 4),
        "mape_percent": round(mape, 2),
    }


def save_actual_vs_predicted_plot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path = VISUALIZATIONS_DIR,
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "actual_vs_predicted.png"

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ax.scatter(
        y_true,
        y_pred,
        alpha=0.35,
        s=18,
        color=ACCENT_COLOR,
        edgecolors="none",
        label="Test Set Properties",
    )
    min_val = float(min(y_true.min(), y_pred.min()))
    max_val = float(max(y_true.max(), y_pred.max()))
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        color=HIGHLIGHT_COLOR,
        linewidth=2.0,
        linestyle="--",
        label="Perfect Prediction Line",
    )
    ax.set_title("Actual vs. Predicted House Prices (Test Set)", pad=12)
    ax.set_xlabel("Actual Price (USD)")
    ax.set_ylabel("Predicted Price (USD)")
    formatter = mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}")
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_residual_analysis_plot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_dir: Path = VISUALIZATIONS_DIR,
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "residual_analysis.png"

    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)

    axes[0].scatter(
        y_pred,
        residuals,
        alpha=0.32,
        s=16,
        color=PRIMARY_COLOR,
        edgecolors="none",
    )
    axes[0].axhline(0, color=HIGHLIGHT_COLOR, linestyle="--", linewidth=1.8)
    axes[0].set_title("Residuals vs. Predicted Price", pad=10)
    axes[0].set_xlabel("Predicted Price (USD)")
    axes[0].set_ylabel("Residual Error (Actual - Predicted, USD)")
    formatter = mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}")
    axes[0].xaxis.set_major_formatter(formatter)
    axes[0].yaxis.set_major_formatter(formatter)

    sns.histplot(
        residuals,
        bins=50,
        kde=True,
        color=ACCENT_COLOR,
        ax=axes[1],
    )
    axes[1].axvline(0, color=HIGHLIGHT_COLOR, linestyle="--", linewidth=1.8)
    axes[1].set_title("Distribution of Prediction Residuals", pad=10)
    axes[1].set_xlabel("Residual Error (USD)")
    axes[1].set_ylabel("Frequency")
    axes[1].xaxis.set_major_formatter(formatter)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_feature_coefficients_plot(
    coefficients_df: pd.DataFrame,
    output_dir: Path = VISUALIZATIONS_DIR,
    top_n: int = 16,
) -> Path:
    configure_plot_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "feature_coefficients.png"

    numeric_only = coefficients_df.loc[
        ~coefficients_df["feature"].str.startswith("zipcode_")
    ].copy()
    numeric_only["abs_coef"] = numeric_only["coefficient"].abs()
    top_features = numeric_only.sort_values("abs_coef", ascending=False).head(top_n)
    top_features = top_features.sort_values("coefficient", ascending=True)

    colors = [
        HIGHLIGHT_COLOR if value < 0 else PRIMARY_COLOR
        for value in top_features["coefficient"]
    ]

    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150)
    ax.barh(top_features["feature"], top_features["coefficient"], color=colors)
    ax.axvline(0, color=NEUTRAL_LINE, linewidth=1.2)
    ax.set_title("Standardized Linear Regression Coefficients (Numeric Features)", pad=12)
    ax.set_xlabel("Price Impact per 1 Standard Deviation Change (USD)")
    ax.set_ylabel("Feature")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f"${x:,.0f}"))
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path

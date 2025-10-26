# %%
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from statsmodels.tsa.seasonal import STL

# -----------------------------
# Paths / Dirs
# -----------------------------
RES_DIR = Path("results")
FIG_DIR = Path("figures")
FIG_PROD = FIG_DIR / "products"
for p in [RES_DIR, FIG_DIR, FIG_PROD]:
    p.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Families (granular)
# -----------------------------
MODEL_FAMILY: Dict[str, str] = {
    # Baseline
    "Naive": "Naive",
    # Markov
    "Markov-2": "Markov",
    "Markov-1 (by ent)": "Markov",
    "Markov-2 (by ent)": "Markov",
    "Markov-3 (by ent)": "Markov",
    # Econometric (statsmodels / panel-style)
    "AR-Logit (2 lags)": "Econometric",
    "AR-Logit (deep)": "Econometric",
    "Logit + roll": "Econometric",
    "Logit + spill": "Econometric",
    "Logit + time": "Econometric",
    "Logit + seas": "Econometric",
    "Logit + full econ": "Econometric",
    "LPMWithFE": "Econometric",
    "GEE": "Econometric",
    # Logistic (sklearn)
    "Logistic (no cat)": "Logistic (sklearn)",
    "Logistic (no cat + product encode)": "Logistic (sklearn)",
    "Logistic (no cat + product encode + category encode)": "Logistic (sklearn)",
    "Logistic (no cat + product encode + balanced)": "Logistic (sklearn)",
    # Tree-based ML
    "RandomForest (no cat)": "TreeML",
    "RandomForest (with category encode + retailer)": "TreeML",
    "RandomForest (with cat)": "TreeML",
    "RandomForest (with cat + product encode)": "TreeML",
    "LightGBM (no cat)": "TreeML",
    "LightGBM (with cat)": "TreeML",
    # "LightGBM (with cat + tweedie loss)": "TreeML",
    "LightGBM (with cat + product encode)": "TreeML",
}


# -----------------------------
# Small utilities
# -----------------------------
def _safe_auc(y_true: pd.Series, y_score: pd.Series) -> float:
    u = pd.unique(y_true)
    if len(u) < 2:
        return np.nan
    return roc_auc_score(y_true, y_score)


def _sanitize(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(s)).strip("_")


def _ensure_pred(df: pd.DataFrame, thresh: float = 0.5) -> pd.DataFrame:
    if "pred" not in df.columns:
        df = df.copy()
        df["pred"] = (df["proba"] >= thresh).astype(int)
    return df


# -----------------------------
# Load / Merge
# -----------------------------
df_all_preds = pd.read_csv("predictions.csv")
panel_raw = pd.read_csv("panel_data_raw.csv")
panel_features = pd.read_csv("panel_data_features.csv")

df_all_preds["week_start"] = pd.to_datetime(df_all_preds["week_start"])
panel_raw["week_start"] = pd.to_datetime(panel_raw["week_start"])

# Sample (2 entities per retailer)
entities = (
    panel_raw.groupby("retailer_group")["entity_id"]
    .unique()
    .apply(lambda x: x[:2])
    .explode()
    .reset_index()
)
df_sample = df_all_preds.merge(entities, on="entity_id", how="inner")
df_sample.to_csv("sample_predictions.csv", index=False)

panel_raw_sample = panel_raw.merge(entities, on="entity_id", how="inner")
panel_raw_sample.to_csv("sample_panel_raw.csv", index=False)

panel_features_sample = panel_features.merge(entities, on="entity_id", how="inner")
panel_features_sample.to_csv("sample_panel_features.csv", index=False)

# Train/Test split (for drivers etc.)
train = panel_raw[panel_raw.week_start < "2024-01-01"]
test = panel_raw[panel_raw.week_start >= "2024-01-01"]

# Attach ground truth + metadata to predictions
df_all_preds = df_all_preds.merge(
    test[
        [
            "entity_id",
            "product_id",
            "retailer_group",
            "week_start",
            "state",
            "discount_flag",
        ]
    ],
    on=["entity_id", "week_start"],
    how="left",
).rename(columns={"discount_flag": "true"})

product_details = panel_raw[
    ["product_id", "product_name", "category", "brand"]
].drop_duplicates()
df_all_preds = df_all_preds.merge(product_details, on=["product_id"], how="left")

# Drop rows without label (if any) and ensure pred col
df_all_preds = df_all_preds.dropna(subset=["true"]).reset_index(drop=True)
df_all_preds["true"] = df_all_preds["true"].astype(int)
df_all_preds = _ensure_pred(df_all_preds, 0.5)

# Drop rows with wrong models
df_all_preds = df_all_preds[
    ~df_all_preds["model"].isin(["LightGBM (with cat + tweedie loss)"])
].copy()

df_all_preds.to_csv(RES_DIR / "predictions_merged.csv", index=False)


# -----------------------------
# Metrics & Tables
# -----------------------------
def per_group_metrics(
    df: pd.DataFrame, group_cols: Sequence[str], csv_name: Optional[str] = None
) -> pd.DataFrame:
    """Return AUC, PREC, REC per group and save (optional)."""
    gb = df.groupby(list(group_cols), dropna=False)
    rows = []
    for keys, g in gb:
        y, p, pred = g["true"], g["proba"], g["pred"]
        auc = _safe_auc(y, p)
        prec = precision_score(y, pred, zero_division=0)
        rec = recall_score(y, pred, zero_division=0)
        row = dict(zip(group_cols, keys))
        row.update({"AUC": auc, "PREC": prec, "REC": rec, "n": int(len(g))})
        rows.append(row)
    out = pd.DataFrame(rows)
    if csv_name:
        out.to_csv(RES_DIR / csv_name, index=False)
    return out


def topline_weighted(
    df: pd.DataFrame, csv_name: str = "topline_weighted.csv"
) -> pd.DataFrame:
    """Weighted topline across categories; saves table."""
    pc = per_group_metrics(df, ["model", "category"], csv_name=None)
    w = df.groupby("category").size().rename("w").reset_index()
    pc = pc.merge(w, on="category", how="left")

    def wavg(x, w):
        try:
            return np.average(x, weights=w)
        except ZeroDivisionError:
            return np.nan

    top = (
        pc.groupby("model")
        .apply(
            lambda d: pd.Series(
                {
                    "AUC_w": wavg(d["AUC"], d["w"]),
                    "PREC_w": wavg(d["PREC"], d["w"]),
                    "REC_w": wavg(d["REC"], d["w"]),
                    "n": int(d["n"].sum()),
                }
            )
        )
        .reset_index()
        .sort_values("AUC_w", ascending=False)
    )
    top.to_csv(RES_DIR / csv_name, index=False)
    return top


def preselect_models(
    summary_df: pd.DataFrame,
    delta: float = 0.03,
    csv_name: str = "preselected_models.csv",
) -> List[str]:
    """Pick AUC leader per family + any top-3 with distinct PR profile; save list."""
    df = summary_df.copy()
    df["family"] = df["model"].map(MODEL_FAMILY).fillna("Other")
    chosen: List[str] = []
    for fam, sub in df.groupby("family"):
        sub = sub.sort_values("AUC_w", ascending=False)
        if sub.empty:
            continue
        lead = sub.iloc[0]
        chosen.append(lead["model"])
        for _, row in sub.iloc[1:3].iterrows():
            if (
                abs(row["PREC_w"] - lead["PREC_w"]) > delta
                or abs(row["REC_w"] - lead["REC_w"]) > delta
            ):
                chosen.append(row["model"])
    pd.Series(chosen, name="selected_model").to_csv(RES_DIR / csv_name, index=False)
    return chosen


def best_models_by_family(
    topline: pd.DataFrame,
    families: list[str] = ["Econometric", "Logistic (sklearn)", "TreeML", "Markov"],
    csv_name: str = "models_four.csv",
) -> list[str]:
    """
    Pick the AUC_w leader for each requested family from topline_weighted(); save list.
    Returns a list of model names in the same order as `families`.
    """
    df = topline.assign(family=topline["model"].map(MODEL_FAMILY).fillna("Other"))
    winners = []
    for fam in families:
        sub = df[df["family"] == fam].sort_values("AUC_w", ascending=False)
        if not sub.empty:
            winners.append(sub.iloc[0]["model"])
    pd.DataFrame({"family": families[: len(winners)], "model": winners}).to_csv(
        RES_DIR / csv_name, index=False
    )
    return winners


# -----------------------------
# Plots (all save to figures/ and write CSVs where useful)
# -----------------------------
def plot_pr_curves(
    df: pd.DataFrame,
    models: Optional[Sequence[str]] = None,
    fig_name: str = "pr_curves.png",
    csv_name: str = "average_precision.csv",
) -> pd.DataFrame:
    if models is None:
        models = df["model"].unique()
    plt.figure(figsize=(7, 6))
    aps = []
    for m in models:
        g = df[df.model == m]
        if g["true"].nunique() < 2:
            continue
        pr, rc, _ = precision_recall_curve(g["true"], g["proba"])
        ap = average_precision_score(g["true"], g["proba"])
        aps.append({"model": m, "AP": ap})
        plt.plot(rc, pr, label=f"{m} (AP={ap:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close()
    ap_df = pd.DataFrame(aps).sort_values("AP", ascending=False)
    ap_df.to_csv(RES_DIR / csv_name, index=False)
    return ap_df


def plot_category_heatmap(
    df_preds: pd.DataFrame,
    metric_fn,
    metric_name: Optional[str] = None,
    top_n: int = 10,
    use_pred: bool = False,
    vmin: float = 0.5,
    vmax: float = 1.0,
    fig_name: Optional[str] = None,
    csv_name: Optional[str] = None,
):
    """Heatmap by model × top-N categories; saves figure + pivot CSV."""
    if metric_name is None:
        metric_name = metric_fn.__name__.upper()
    score_col = "pred" if use_pred else "proba"

    agg = (
        df_preds.groupby(["model", "category"])
        .apply(lambda g: metric_fn(g["true"], g[score_col]))
        .reset_index(name=metric_name)
    )
    top_categories = df_preds["category"].value_counts().nlargest(top_n).index.tolist()
    matrix = (
        agg[agg["category"].isin(top_categories)]
        .pivot(index="model", columns="category", values=metric_name)
        .reindex(columns=top_categories)
    )
    model_order = matrix.mean(axis=1).sort_values().index
    matrix = matrix.reindex(index=model_order)

    plt.figure(
        figsize=(max(8, len(top_categories) * 0.6), max(6, len(model_order) * 0.4))
    )
    sns.heatmap(matrix, cmap="viridis", vmin=vmin, vmax=vmax)
    plt.title(f"{metric_name} for Top {top_n} Categories by Model")
    plt.tight_layout()
    if fig_name is None:
        base = f"hm_category_top{top_n}_{metric_name}{'_pred' if use_pred else ''}.png"
        fig_name = base
    plt.savefig(FIG_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close()

    if csv_name is None:
        csv_name = (
            f"hm_category_top{top_n}_{metric_name}{'_pred' if use_pred else ''}.csv"
        )
    matrix.to_csv(RES_DIR / csv_name)


def plot_retailer_heatmap(
    df_preds: pd.DataFrame,
    metric_fn,
    metric_name: Optional[str] = None,
    top_n: int = 10,
    use_pred: bool = False,
    vmin: float = 0.5,
    vmax: float = 1.0,
    fig_name: Optional[str] = None,
    csv_name: Optional[str] = None,
):
    """Heatmap by model × top-N retailers; saves figure + pivot CSV."""
    if metric_name is None:
        metric_name = metric_fn.__name__.upper()
    score_col = "pred" if use_pred else "proba"

    agg = (
        df_preds.groupby(["model", "retailer_group"])
        .apply(lambda g: metric_fn(g["true"], g[score_col]))
        .reset_index(name=metric_name)
    )
    top_retailers = (
        df_preds["retailer_group"].value_counts().nlargest(top_n).index.tolist()
    )
    matrix = (
        agg[agg["retailer_group"].isin(top_retailers)]
        .pivot(index="model", columns="retailer_group", values=metric_name)
        .reindex(columns=top_retailers)
    )
    model_order = matrix.mean(axis=1).sort_values().index
    matrix = matrix.reindex(index=model_order)

    plt.figure(
        figsize=(max(8, len(top_retailers) * 0.6), max(6, len(model_order) * 0.4))
    )
    sns.heatmap(matrix, cmap="viridis", vmin=vmin, vmax=vmax)
    plt.title(f"{metric_name} for Top {top_n} Retailers by Model")
    plt.tight_layout()
    if fig_name is None:
        fig_name = (
            f"hm_retailer_top{top_n}_{metric_name}{'_pred' if use_pred else ''}.png"
        )
    plt.savefig(FIG_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close()

    if csv_name is None:
        csv_name = (
            f"hm_retailer_top{top_n}_{metric_name}{'_pred' if use_pred else ''}.csv"
        )
    matrix.to_csv(RES_DIR / csv_name)


def plot_lift_curve(
    df_preds: pd.DataFrame,
    models: Optional[Sequence[str]] = None,
    fig_name: str = "lift_curves.png",
    csv_name: str = "lift_points.csv",
):
    """Lift(x) curves; saves figure + long CSV of (model, coverage, lift)."""
    if models is None:
        models = df_preds["model"].unique()

    plt.figure(figsize=(8, 6))
    long_rows = []
    for model in models:
        sub = (
            df_preds[df_preds["model"] == model]
            .copy()
            .sort_values("proba", ascending=False)
        )
        y = sub["true"].to_numpy(dtype=int)
        n = len(y)
        pos = y.sum()
        if pos == 0 or n == 0:
            continue
        cum_true = np.cumsum(y)
        population_rate = np.arange(1, n + 1) / n
        capture_rate = cum_true / pos
        lift = capture_rate / population_rate
        plt.plot(population_rate, lift, label=model)
        long_rows += [
            {
                "model": model,
                "coverage": float(population_rate[i]),
                "lift": float(lift[i]),
            }
            for i in range(len(lift))
        ]

    plt.plot([0, 1], [1, 1], "k--", label="Baseline")
    plt.xlim(0, 1)
    # Guard if nothing plotted
    try:
        max_lift = max(r["lift"] for r in long_rows)
        plt.ylim(0, max(1.2, max_lift * 1.05))
    except ValueError:
        plt.ylim(0, 1.2)
    plt.xlabel("Proportion of Population (sorted by score)")
    plt.ylabel("Lift")
    plt.title("Lift Curves by Model")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close()

    pd.DataFrame(long_rows).to_csv(RES_DIR / csv_name, index=False)


def plot_probability_histogram(
    df_preds: pd.DataFrame,
    models: Optional[Sequence[str]] = None,
    bins: int = 20,
    fig_name: str = "proba_hist.png",
    csv_name: str = "proba_hist_summary.csv",
):
    """Histogram of predicted probabilities; saves figure + per-model summary stats."""
    if models is None:
        models = df_preds["model"].unique()

    plt.figure(figsize=(8, 6))
    summaries = []
    for model in models:
        sub = df_preds[df_preds["model"] == model]
        if sub.empty:
            continue
        plt.hist(sub["proba"], bins=bins, alpha=0.5, density=True, label=model)
        summaries.append(
            {
                "model": model,
                "n": int(len(sub)),
                "mean": float(sub["proba"].mean()),
                "std": float(sub["proba"].std(ddof=0)),
                "p25": float(np.percentile(sub["proba"], 25)),
                "p50": float(np.percentile(sub["proba"], 50)),
                "p75": float(np.percentile(sub["proba"], 75)),
            }
        )

    plt.xlabel("Predicted probability")
    plt.ylabel("Density")
    plt.title("Predicted Probability Distribution")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(FIG_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close()

    pd.DataFrame(summaries).to_csv(RES_DIR / csv_name, index=False)


def plot_seasonal_performance(
    df_preds: pd.DataFrame,
    freq: str = "Q",
    metric_fn=roc_auc_score,
    metric_name: Optional[str] = None,
    fig_name: Optional[str] = None,
    csv_name: Optional[str] = None,
):
    """AUC (or other metric) by period; saves line plot + wide CSV."""
    df = df_preds.copy()
    df["week_start"] = pd.to_datetime(df["week_start"])
    if freq == "Q":
        df["period"] = df["week_start"].dt.to_period("Q").astype(str)
        title = "Quarter"
    elif freq == "M":
        df["period"] = df["week_start"].dt.to_period("M").astype(str)
        title = "Month"
    else:
        df["period"] = df["week_start"].dt.to_period(freq).astype(str)
        title = freq

    if metric_name is None:
        metric_name = metric_fn.__name__.upper()

    perf = (
        df.groupby(["period", "model"])
        .apply(lambda g: metric_fn(g["true"], g["proba"]))
        .reset_index(name=metric_name)
    )
    pivot = perf.pivot(index="period", columns="model", values=metric_name).sort_index()

    ax = pivot.plot(marker="o", figsize=(10, 6))
    ax.set_title(f"{metric_name} by {title}")
    ax.set_xlabel("Period")
    ax.set_ylabel(metric_name)
    plt.xticks(rotation=45)
    plt.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    if fig_name is None:
        fig_name = f"auc_by_{'quarter' if freq == 'Q' else 'month' if freq == 'M' else freq}.png"
    plt.savefig(FIG_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close()

    if csv_name is None:
        csv_name = f"auc_by_{'quarter' if freq == 'Q' else 'month' if freq == 'M' else freq}.csv"
    pivot.to_csv(RES_DIR / csv_name)


# -----------------------------
# Drivers & Seasonality
# -----------------------------
def compute_group_stats(
    train: pd.DataFrame,
    group: str,
    rolling_window: int = 12,
    csv_name: Optional[str] = None,
) -> pd.DataFrame:
    """Summary stats per group; optional CSV save."""
    train_stats = (
        train.groupby(group)["discount_flag"]
        .agg(n_obs="size", disc_rate="mean", disc_count="sum")
        .reset_index()
    )
    disc_mean = (
        train.groupby([group, "week_start"])["discount_flag"]
        .mean()
        .reset_index()
        .sort_values([group, "week_start"])
    )
    disc_vol = (
        disc_mean.groupby(group)["discount_flag"]
        .rolling(window=rolling_window, min_periods=4)
        .std()
    )
    vol_df = disc_vol.reset_index().rename(columns={"discount_flag": "disc_volatility"})
    vol_stats = vol_df.groupby(group)["disc_volatility"].mean().reset_index()

    stats = train_stats.merge(vol_stats, on=group)
    if csv_name:
        stats.to_csv(RES_DIR / csv_name, index=False)
    return stats


# -----------------------------
# Seasonality vs Predictability
# -----------------------------
def compute_category_seasonality(
    panel_raw: pd.DataFrame,
    period: int = 52,
    csv_name: str = "seasonality_category_amplitude.csv",
) -> pd.DataFrame:
    """STL seasonal amplitude per category; saves CSV."""
    weekly = (
        panel_raw.groupby(["category", "week_start"])["discount_flag"]
        .mean()
        .reset_index()
    )
    amps = []
    for cat, grp in weekly.groupby("category"):
        ts = (
            grp.set_index("week_start")["discount_flag"]
            .resample("W-MON")
            .mean()
            .fillna(0)
        )
        if len(ts) < period:  # guard for tiny samples
            continue
        res = STL(ts, period=period).fit()
        amp = float(res.seasonal.max() - res.seasonal.min())
        amps.append({"category": cat, "seasonal_amp": amp})
    out = pd.DataFrame(amps)
    out.to_csv(RES_DIR / csv_name, index=False)
    return out


def compute_category_auc(
    df_preds: pd.DataFrame, model: str, csv_name: Optional[str] = None
) -> pd.DataFrame:
    """AUC per category for a given model; optional CSV."""
    auc_df = (
        df_preds[df_preds["model"] == model]
        .groupby("category")
        .apply(lambda g: _safe_auc(g["true"], g["proba"]))
        .reset_index(name="AUC")
    )
    if csv_name:
        auc_df.to_csv(RES_DIR / csv_name, index=False)
    return auc_df


def compute_category_product_counts(
    panel_raw: pd.DataFrame, csv_name: str = "category_product_counts.csv"
) -> pd.DataFrame:
    out = (
        panel_raw.groupby("category")["product_id"]
        .nunique()
        .reset_index(name="n_products")
    )
    out.to_csv(RES_DIR / csv_name, index=False)
    return out


# -----------------------------
# Product selection & lines
# -----------------------------
def select_top_products(
    df_preds: pd.DataFrame,
    categories: List[str],
    n: int = 3,
    csv_name: str = "selected_products.csv",
) -> Dict[str, List[str]]:
    """Return {category: [product_id,...]} and save a long CSV with counts."""
    rows = []
    selected: Dict[str, List[str]] = {}
    for cat in categories:
        sub = df_preds[df_preds["category"] == cat]
        if sub.empty:
            selected[cat] = []
            continue
        retailer_counts = (
            sub[sub["true"] == 1]
            .groupby("product_id")["retailer_group"]
            .nunique()
            .rename("retailer_count")
        )
        total_counts = sub.groupby("product_id")["true"].sum().rename("total_discounts")
        stats = pd.concat([retailer_counts, total_counts], axis=1).fillna(0.0)
        stats["retailer_count"] = stats["retailer_count"].astype(int)
        stats["total_discounts"] = stats["total_discounts"].astype(int)
        stats = stats.sort_values(
            ["retailer_count", "total_discounts"], ascending=False
        )
        keep = stats.head(n).index.tolist()
        selected[cat] = keep
        for pid in keep:
            rows.append(
                {
                    "category": cat,
                    "product_id": pid,
                    "retailer_count": int(stats.loc[pid, "retailer_count"]),
                    "total_discounts": int(stats.loc[pid, "total_discounts"]),
                }
            )
    pd.DataFrame(rows).to_csv(RES_DIR / csv_name, index=False)
    return selected


def plot_selected_products(
    df_preds: pd.DataFrame, selected: Dict[str, List[str]], models: List[str]
):
    """Save one plot per (category, product_id, retailer)."""
    for category, product_ids in selected.items():
        for product_id in product_ids:
            df_prod = df_preds[
                (df_preds["category"] == category)
                & (df_preds["product_id"] == product_id)
            ]
            if df_prod.empty:
                continue
            product_name = df_prod["product_name"].iloc[0]
            brand = df_prod["brand"].iloc[0]
            for retailer in df_prod["retailer_group"].dropna().unique():
                df_ret = df_prod[df_prod["retailer_group"] == retailer].sort_values(
                    "week_start"
                )
                plt.figure(figsize=(12, 4))
                for model in models:
                    df_m = df_ret[df_ret["model"] == model]
                    if df_m.empty:
                        continue
                    plt.plot(
                        df_m["week_start"], df_m["proba"], label=model, linewidth=2
                    )
                discounts = df_ret[df_ret["true"] == 1]["week_start"]
                if len(discounts):
                    plt.scatter(
                        discounts,
                        np.ones(len(discounts)),
                        color="red",
                        label="Actual",
                        zorder=5,
                        s=50,
                    )
                title = f"{brand} {product_name} (ID: {product_id}) @ {retailer} [{category}]"
                plt.title(title)
                plt.xlabel("Week Start")
                plt.ylabel("Predicted probability")
                plt.ylim(-0.05, 1.05)
                plt.legend(loc="upper right")
                plt.tight_layout()

                fname = f"prod_{_sanitize(category)}__{_sanitize(product_id)}__{_sanitize(retailer)}.png"
                plt.savefig(FIG_PROD / fname, dpi=300, bbox_inches="tight")
                plt.close()


# %%

# --- Helper: annotate Pearson r on an axes ---
def _annotate_pearson(ax, x: pd.Series, y: pd.Series):
    # drop NA consistently
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 3:
        txt = "r = NA (N<3)"
    else:
        r = df["x"].corr(df["y"], method="pearson")
        txt = f"r = {r:.3f}  (N = {len(df)})"
    ax.text(
        0.02,
        0.98,
        txt,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox=dict(facecolor="white", edgecolor="0.7", boxstyle="round,pad=0.25"),
    )


# --- Build the per-model category-level merge once ---
def _struct_merge_by_category(
    df_all_preds: pd.DataFrame, train: pd.DataFrame, model: str
) -> pd.DataFrame:
    # AUC per category for this model
    auc_df = (
        df_all_preds[df_all_preds["model"] == model]
        .groupby("category")[["true", "proba"]]
        .apply(lambda g: roc_auc_score(g["true"], g["proba"]))
        .reset_index(name="AUC")
    )
    # structural stats from training
    stats = compute_group_stats(train, group="category", rolling_window=12)
    # join
    merged = auc_df.merge(stats, on="category", how="inner")
    return (
        merged  # columns: category, AUC, n_obs, disc_rate, disc_count, disc_volatility
    )


# --- 2×2: AUC vs discount volatility (category level), with Pearson r on each panel ---
def plot_struct_vol_category_2x2(
    df_all_preds: pd.DataFrame, train: pd.DataFrame, models_four: list[str]
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=False)
    axes = axes.ravel()
    for ax, m in zip(axes, models_four):
        merged = _struct_merge_by_category(df_all_preds, train, m)
        # scatter + simple linear fit
        sns.regplot(
            data=merged,
            x="disc_volatility",
            y="AUC",
            scatter_kws={"s": 30, "alpha": 0.7},
            line_kws={"linewidth": 1.5, "alpha": 0.9},
            ax=ax,
        )
        ax.set_title(m)
        ax.set_xlabel("12-week rolling volatility of discount rate (train)")
        ax.set_ylabel("Test AUC (2024)")
        _annotate_pearson(ax, merged["disc_volatility"], merged["AUC"])
    fig.suptitle(
        "AUC vs Discount Volatility (category level) — Pearson r annotated",
        y=0.98,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "struct_vol_category_2x2.png", dpi=300)
    plt.close(fig)


# --- 2×2: AUC vs mean discount rate (category level), with Pearson r on each panel ---
def plot_struct_rate_category_2x2(
    df_all_preds: pd.DataFrame, train: pd.DataFrame, models_four: list[str]
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=False)
    axes = axes.ravel()
    for ax, m in zip(axes, models_four):
        merged = _struct_merge_by_category(df_all_preds, train, m)
        sns.regplot(
            data=merged,
            x="disc_rate",
            y="AUC",
            scatter_kws={"s": 30, "alpha": 0.7},
            line_kws={"linewidth": 1.5, "alpha": 0.9},
            ax=ax,
        )
        ax.set_title(m)
        ax.set_xlabel("Mean discount rate (train)")
        ax.set_ylabel("Test AUC (2024)")
        _annotate_pearson(ax, merged["disc_rate"], merged["AUC"])
    fig.suptitle(
        "AUC vs Mean Discount Rate (category level) — Pearson r annotated",
        y=0.98,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "struct_rate_category_2x2.png", dpi=300)
    plt.close(fig)


# %%
def seasonality_multiplot(
    panel_raw: pd.DataFrame,
    df_preds: pd.DataFrame,
    models: list[str],
    period: int = 52,
    q: int = 4,
    layout: tuple[int, int] = (1, 3),
):
    """
    Create grid subplots (rows, cols) for:
      (a) Seasonality amplitude vs AUC (scatter)
      (b) Mean AUC by amplitude quartile (bars)
    Saves:
      figures/seasonality_scatter_{rows}x{cols}.png
      figures/seasonality_bars_{rows}x{cols}.png
    """
    rows, cols = layout
    tag = f"{rows}x{cols}"

    # Amplitudes once
    amps_df = compute_category_seasonality(
        panel_raw, period, csv_name="seasonality_category_amplitude.csv"
    )
    if amps_df.empty:
        return
    amps_df = amps_df.copy()
    amps_df["amp_q"] = pd.qcut(
        amps_df["seasonal_amp"], q, labels=[f"Q{i + 1}" for i in range(q)]
    )

    # --- Scatter grid
    # y_lo, y_hi = 1.0, 0.0
    # scat = {}
    # for m in models:
    #     auc_df = compute_category_auc(df_preds, m)
    #     d = amps_df.merge(auc_df, on="category")
    #     d.to_csv(RES_DIR / f"seasonality_scatter_{_sanitize(m)}.csv", index=False)
    #     scat[m] = d
    #     if not d.empty:
    #         y_lo = min(y_lo, d["AUC"].min())
    #         y_hi = max(y_hi, d["AUC"].max())

    # fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), sharey=True)
    # axarr = np.array(axes).reshape(-1)
    # for ax in axarr:
    #     ax.set_visible(False)
    # for ax, m in zip(axarr, models):
    #     d = scat[m]
    #     ax.set_visible(True)
    #     sns.regplot(
    #         data=d,
    #         x="seasonal_amp",
    #         y="AUC",
    #         scatter_kws={"s": 40, "alpha": 0.7},
    #         ax=ax,
    #     )
    #     ax.set_title(m, fontsize=10)
    #     ax.set_xlabel("STL Seasonal Amplitude")
    #     ax.set_ylabel("AUC")
    #     ax.set_ylim(max(0.0, y_lo - 0.02), min(1.0, y_hi + 0.02))
    #     ax.grid(True, alpha=0.3)
    # fig.suptitle("Category Seasonality vs Predictability", fontsize=12)
    # fig.tight_layout(rect=[0, 0, 1, 0.95])
    # fig.savefig(
    #     FIG_DIR / f"seasonality_scatter_{tag}.png", dpi=300, bbox_inches="tight"
    # )
    # plt.close(fig)

    # --- Bars grid
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), sharey=True)
    axarr = np.array(axes).reshape(-1)
    for ax in axarr:
        ax.set_visible(False)
    y_lo, y_hi = 1.0, 0.0
    for ax, m in zip(axarr, models):
        auc_df = compute_category_auc(df_preds, m)
        prod_ct = compute_category_product_counts(panel_raw)
        d = amps_df.merge(auc_df, on="category").merge(prod_ct, on="category")
        agg = (
            d.groupby("amp_q")
            .agg(mean_auc=("AUC", "mean"), n_products=("n_products", "sum"))
            .reset_index()
        )
        agg.to_csv(RES_DIR / f"seasonality_bars_{_sanitize(m)}.csv", index=False)
        ax.set_visible(True)
        sns.barplot(data=agg, x="amp_q", y="mean_auc", ax=ax)
        for idx, row in agg.iterrows():
            ax.text(
                idx,
                row["mean_auc"] + 0.005,
                f"{int(row['n_products'])}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("Seasonality Quartile (Low→High)")
        ax.set_ylabel("Mean AUC")
        y_lo = min(y_lo, agg["mean_auc"].min())
        y_hi = max(y_hi, agg["mean_auc"].max())
        ax.grid(True, axis="y", alpha=0.3)
    for ax in axarr:
        if ax.get_visible():
            ax.set_ylim(max(0.0, y_lo - 0.02), min(1.0, y_hi + 0.02))
    fig.suptitle(
        "Mean AUC by Seasonality Amplitude Quartile (counts on bars)", fontsize=12
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / f"seasonality_bars_{tag}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# %%
# -----------------------------
# Runner
# -----------------------------

# 1) Topline & preselection
topline = topline_weighted(df_all_preds)  # -> results/topline_weighted.csv
selected = preselect_models(topline, delta=0.03)  # -> results/preselected_models.csv
df_sel = df_all_preds[df_all_preds["model"].isin(selected)].copy()

# 2) PR curves / AP table
_ = plot_pr_curves(
    df_sel,
    models=selected,
    fig_name="pr_curves_selected.png",
    csv_name="average_precision_selected.csv",
)

# 3) Lift curves & probability histograms
plot_lift_curve(
    df_sel,
    models=selected,
    fig_name="lift_curves_selected.png",
    csv_name="lift_points_selected.csv",
)
# plot_probability_histogram(
#     df_sel,
#     models=selected,
#     bins=20,
#     fig_name="proba_hist_selected.png",
#     csv_name="proba_hist_summary_selected.csv",
# )

# 4) Temporal AUC (month)
plot_seasonal_performance(
    df_sel,
    freq="M",
    metric_fn=roc_auc_score,
    fig_name="auc_by_month.png",
    csv_name="auc_by_month.csv",
)

# 5) Subgroup heatmaps (AUC / PREC / REC)
recall_fn = lambda y_true, y_pred: recall_score(y_true, y_pred, zero_division=0)
precision_fn = lambda y_true, y_pred: precision_score(y_true, y_pred, zero_division=0)

plot_category_heatmap(
    df_sel,
    roc_auc_score,
    top_n=15,
    use_pred=False,
    fig_name="hm_category_auc.png",
    csv_name="hm_category_auc.csv",
)
# plot_category_heatmap(
#     df_sel,
#     recall_fn,
#     metric_name="RECALL",
#     top_n=15,
#     use_pred=True,
#     vmin=0.0,
#     vmax=1.0,
#     fig_name="hm_category_recall.png",
#     csv_name="hm_category_recall.csv",
# )
# plot_category_heatmap(
#     df_sel,
#     precision_fn,
#     metric_name="PRECISION",
#     top_n=15,
#     use_pred=True,
#     vmin=0.0,
#     vmax=1.0,
#     fig_name="hm_category_precision.png",
#     csv_name="hm_category_precision.csv",
# )

plot_retailer_heatmap(
    df_sel,
    roc_auc_score,
    top_n=5,
    use_pred=False,
    fig_name="hm_retailer_auc.png",
    csv_name="hm_retailer_auc.csv",
)
# plot_retailer_heatmap(
#     df_sel,
#     recall_fn,
#     metric_name="RECALL",
#     top_n=5,
#     use_pred=True,
#     vmin=0.0,
#     vmax=1.0,
#     fig_name="hm_retailer_recall.png",
#     csv_name="hm_retailer_recall.csv",
# )
# plot_retailer_heatmap(
#     df_sel,
#     precision_fn,
#     metric_name="PRECISION",
#     top_n=5,
#     use_pred=True,
#     vmin=0.0,
#     vmax=1.0,
#     fig_name="hm_retailer_precision.png",
#     csv_name="hm_retailer_precision.csv",
# )


# 6) Structural drivers & seasonality for best-in-family quartet (2x2 subplots)
quartet = best_models_by_family(
    topline,
    families=["Econometric", "Logistic (sklearn)", "TreeML", "Markov"],
    csv_name="models_four.csv",
)
print("Quartet (best AUC per family):", quartet)

# Category-level drivers (2x2)
plot_struct_vol_category_2x2(df_sel, train, quartet)
plot_struct_rate_category_2x2(df_sel, train, quartet)

# Seasonality (2x2): scatter + bars
seasonality_multiplot(panel_raw, df_sel, quartet, period=52, q=4, layout=(2, 2))


# 7) Product time series (tweak categories list as needed)
# categories_to_plot = sorted(df_sel["category"].dropna().unique())[
#     :4
# ]  # small subset by default
# selected_prod = select_top_products(df_sel, categories_to_plot, n=1)
# plot_selected_products(df_sel, selected_prod, models=selected)

print("Done. Tables -> ./results, Figures -> ./figures (incl. ./figures/products).")

# %%

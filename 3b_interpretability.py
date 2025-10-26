# %%
# interpretability.py
# Produces coefficient tables/plots for: LPMWithFE, Logistic (balanced),
# and SHAP summaries for LightGBM (with categorical features).
#
# Inputs:
#   - panel_data_features.csv
#   - panel_data_raw.csv   (for safety; not strictly required)
#
# Outputs (saved next to your other results):
#   results/coef_lpmfe.csv
#   results/coef_logistic_balanced.csv
#   results/shap_global_lightgbm_with_cat.csv
#   figures/coef_lpmfe_top20.png
#   figures/coef_logistic_top20.png
#   figures/shap_bar_lightgbm.png
#   figures/shap_beeswarm_lightgbm.png
#   figures/shap_dependence_grid_lightgbm.png
#
# Notes:
# - We scale numeric features so linear coefficients are "per +1 SD".
# - Logistic coefficients are reported as both beta (per +1 SD) and odds ratios.
# - SHAP is computed on a capped subsample for speed.

from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from pandas.api.types import is_numeric_dtype
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -------------------------
# Paths
# -------------------------
RES_DIR = Path("results")
RES_DIR.mkdir(exist_ok=True)
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# -------------------------
# Feature lists (mirror modelling.py)
# -------------------------
WEEKS_LAGS = [1, 2, 4, 8, 12]
ROLL_WINDOWS = [2, 4, 8, 12]
DECAY_ALPHAS = [0.05, 0.10, 0.20, 0.30]

basic_lag_feats = [f"discount_flag_lag_{l}w" for l in [1, 2]]
deep_lag_feats = [f"discount_flag_lag_{l}w" for l in WEEKS_LAGS]
roll_feats = [f"discount_flag_roll_sum_{w}w" for w in ROLL_WINDOWS]
spill_feats = [f"other_retailers_lag_{l}w" for l in WEEKS_LAGS]
time_since_feats = [
    "weeks_since_own_last_discount",
    "log_weeks_since_own_last_discount",
]
seas_feats = ["sin_woy", "cos_woy"]
group_feats = [
    f"{col}_lvl_discount_rate_lag_{l}w"
    for col in ["brand", "category"]
    for l in WEEKS_LAGS
] + [
    f"{col}_lvl_discount_rate_roll_mean_{w}w"
    for col in ["brand", "category"]
    for w in ROLL_WINDOWS
]
decay_feats = [f"discount_flag_decay_{a:.2f}" for a in DECAY_ALPHAS] + [
    f"other_retailers_decay_{a:.2f}" for a in DECAY_ALPHAS
]

categorical_feats_global = ["retailer_group", "category"]

all_features = (
    deep_lag_feats
    + roll_feats
    + spill_feats
    + time_since_feats
    + seas_feats
    + group_feats
    + decay_feats
    + categorical_feats_global
)

# LPMWithFE feature set (from your config): all econ features (no IDs as regressors)
LPM_FEATS = (
    deep_lag_feats
    + roll_feats
    + spill_feats
    + time_since_feats
    + seas_feats
    + group_feats
)

# Logistic (balanced) feature set (from your config)
LOGIT_BAL_FEATS = (
    deep_lag_feats
    + roll_feats
    + spill_feats
    + time_since_feats
    + seas_feats
    + group_feats
    + decay_feats
    + ["product_target_encode"]
)

# LightGBM (with cat) — same as training loop
LGBM_FEATS = all_features


# -------------------------
# Helpers
# -------------------------
def split_train_test(df: pd.DataFrame, cutoff: str = "2024-01-01"):
    train = df[df["week_start"] < cutoff].copy()
    test = df[df["week_start"] >= cutoff].copy()
    return train, test


def ensure_dtypes_cat(df: pd.DataFrame):
    for c in ["retailer_group", "state", "category", "brand"]:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


def add_target_encodings(
    train: pd.DataFrame, test: pd.DataFrame, m_prod: float = 10, m_cat: float = 10
):
    """Reproduce the target encodings used in your training loop."""
    μ = train["discount_flag"].mean()

    prod = (
        train.groupby("product_id")["discount_flag"]
        .agg(["sum", "count"])
        .assign(te=lambda d: (d["sum"] + m_prod * μ) / (d["count"] + m_prod))["te"]
    )
    train["product_target_encode"] = train["product_id"].map(prod).fillna(μ)
    test["product_target_encode"] = test["product_id"].map(prod).fillna(μ)

    cat = (
        train.groupby("category")["discount_flag"]
        .agg(["sum", "count"])
        .assign(te=lambda d: (d["sum"] + m_cat * μ) / (d["count"] + m_cat))["te"]
    )
    train["category_target_encode"] = train["category"].map(cat).fillna(μ)
    test["category_target_encode"] = test["category"].map(cat).fillna(μ)
    return train, test


def topk_hbar(
    names: list, values: np.ndarray, k: int, title: str, savepath: Path, xlabel: str
):
    idx = np.argsort(np.abs(values))[::-1][:k]
    v = values[idx]
    n = [names[i] for i in idx]
    plt.figure(figsize=(8, 6))
    y = np.arange(len(v))
    plt.barh(y, v)
    plt.yticks(y, n)
    plt.gca().invert_yaxis()
    plt.xlabel(xlabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(savepath, dpi=300)
    plt.close()


# -------------------------
# Load data
# -------------------------
panel_feat = pd.read_csv("panel_data_features.csv", parse_dates=["week_start"])
panel_feat = ensure_dtypes_cat(panel_feat)

# Safety check for required cols
required = {
    "discount_flag",
    "entity_id",
    "product_id",
    "retailer_group",
    "category",
    "week_start",
}
missing = required - set(panel_feat.columns)
if missing:
    raise ValueError(f"panel_data_features.csv is missing columns: {missing}")

# Split + encodings
train, test = split_train_test(panel_feat, cutoff="2024-01-01")
train, test = add_target_encodings(train, test)


# %%
# -------------------------
# 1) LPMWithFE: within (demeaned) OLS with robust/cluster-robust SE;
# VIF pruning; standardized betas (per +1 SD, pooled).
# -------------------------
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _vif_prune_numeric(X: pd.DataFrame, thresh: float = 10.0) -> list[str]:
    feats = list(X.columns)
    Xc = X.copy().astype(float)
    while True:
        vifs = []
        for i in range(len(feats)):
            try:
                v = variance_inflation_factor(Xc[feats].values, i)
            except Exception:
                v = np.inf
            vifs.append(v)
        v = pd.Series(vifs, index=feats).replace([np.inf, np.nan], thresh + 1.0)
        if v.max() <= thresh:
            break
        drop = v.idxmax()
        feats.remove(drop)
        Xc = Xc[feats]
    return feats


def lpm_fe_standardized_summary(
    train: pd.DataFrame,
    feat_cols: list[str],
    cluster: bool = True,
    vif_thresh: float = 10.0,
) -> pd.DataFrame:
    """
    - Standardize numeric features on pooled training distribution (per +1 SD).
    - Optional VIF pruning on the pooled (pre-FE) design, per methodology.
    - Within transform by entity_id.
    - OLS without intercept on demeaned data.
    - Robust SE (HC1) or cluster-robust by entity (recommended).
    """
    df = train.copy()
    df["y"] = df["discount_flag"].astype(float)

    # keep only numeric features
    num_feats = [f for f in feat_cols if f in df.columns and is_numeric_dtype(df[f])]
    if not num_feats:
        raise ValueError("No numeric features found for LPMWithFE interpretability.")

    # handle missing values defensively (your pipeline usually already does this)
    X = df[num_feats].astype(float).fillna(0.0)

    # VIF prune on pooled design
    kept = _vif_prune_numeric(X, thresh=vif_thresh)
    X = X[kept]

    # Standardize pooled (so beta = effect per +1 SD, comparable with logistic section)
    scaler = StandardScaler()
    Xs = pd.DataFrame(scaler.fit_transform(X), columns=kept, index=df.index)

    # Within transform by entity
    g = df.groupby("entity_id")
    yw = df["y"] - g["y"].transform("mean")
    Xw = Xs - g[kept].transform("mean")

    # Drop all-zero columns after demeaning
    nonzero = Xw.columns[(Xw.abs().sum() > 0)]
    Xw = Xw[nonzero]

    # Drop rows that are entirely zero in Xw (rare, but safe)
    row_nonzero = Xw.abs().sum(axis=1) > 0
    yw = yw[row_nonzero]
    Xw = Xw[row_nonzero]

    # Fit OLS without intercept; robust or cluster-robust SE
    if cluster:
        res = sm.OLS(yw.values, Xw.values).fit(
            cov_type="cluster",
            cov_kwds={"groups": train.loc[row_nonzero, "entity_id"].values},
        )
    else:
        res = sm.OLS(yw.values, Xw.values).fit(cov_type="HC1")

    out = (
        pd.DataFrame(
            {
                "feature": nonzero,
                "beta_std": res.params,
                "se_std": res.bse,
                "t": res.tvalues,
                "p": res.pvalues,
            }
        )
        .sort_values("beta_std", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )
    return out


# run LPMWithFE summary (clustered by entity; τ=10 per methodology)
coef_lpm = lpm_fe_standardized_summary(train, LPM_FEATS, cluster=True, vif_thresh=10.0)
coef_lpm.to_csv(RES_DIR / "coef_lpmfe.csv", index=False)
topk_hbar(
    names=coef_lpm["feature"].tolist(),
    values=coef_lpm["beta_std"].values,
    k=20,
    title="LPMWithFE (standardized) — Top 20 coefficients",
    savepath=FIG_DIR / "coef_lpmfe_top20.png",
    xlabel="Std. coefficient (per +1 SD)",
)


# %%
# -------------------------
# 2) Logistic (balanced): VIF + scaling (per your training), report beta (+1 SD) and OR
# -------------------------
def vif_drop(X: pd.DataFrame, thresh: float = 10.0) -> list[str]:
    """Simple iterative VIF pruning on numeric features."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    feats = list(X.columns)
    Xc = X.copy().astype(float)
    while True:
        vifs = []
        for i in range(len(feats)):
            try:
                v = variance_inflation_factor(Xc[feats].values, i)
            except Exception:
                v = np.inf
            vifs.append(v)
        v = pd.Series(vifs, index=feats).replace([np.inf, np.nan], thresh + 1.0)
        if v.max() <= thresh:
            break
        drop = v.idxmax()
        feats.remove(drop)
        Xc = Xc[feats]
    return feats


def logistic_balanced_summary(train: pd.DataFrame, feat_cols: list[str]):
    df = train.copy()
    y = df["discount_flag"].astype(int).values
    X = df[feat_cols].copy()

    # numeric only
    from pandas.api.types import is_numeric_dtype

    num = [c for c in X.columns if is_numeric_dtype(X[c])]
    Xnum = X[num].astype(float)

    # VIF prune
    sel = vif_drop(Xnum, thresh=10.0)
    Xnum = Xnum[sel]

    # Scale (per +1 SD)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xnum.values)

    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(Xs, y)

    beta_std = clf.coef_.ravel()
    or_per_sd = np.exp(beta_std)

    out = (
        pd.DataFrame(
            {
                "feature": sel,
                "beta_std": beta_std,
                "odds_ratio_per1sd": or_per_sd,
            }
        )
        .sort_values("beta_std", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )

    # Save SDs per feature (for per-unit conversion if needed)
    sds = pd.Series(scaler.scale_, index=sel, name="sd")

    return out, sds


coef_log, log_sds = logistic_balanced_summary(train, LOGIT_BAL_FEATS)
coef_log.to_csv(RES_DIR / "coef_logistic_balanced.csv", index=False)
log_sds.to_csv(RES_DIR / "coef_logistic_balanced_sds.csv")
topk_hbar(
    names=coef_log["feature"].tolist(),
    values=coef_log["beta_std"].values,
    k=20,
    title="Logistic (balanced, standardized) — Top 20 coefficients",
    savepath=FIG_DIR / "coef_logistic_top20.png",
    xlabel="Std. coefficient (per +1 SD)",
)


# %%
# -------------------------
# 3) LightGBM (with cat) — SHAP global and dependence
# -------------------------
def fit_lgbm_with_cat(train: pd.DataFrame, feat_cols: list[str]) -> lgb.LGBMClassifier:
    X = train[feat_cols].copy()
    y = train["discount_flag"].astype(int).values
    # LightGBM can accept pandas categoricals directly
    model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.01)
    model.fit(X, y)
    return model


lgbm = fit_lgbm_with_cat(train, LGBM_FEATS)

# SHAP on a capped subsample for speed
X_te = test[LGBM_FEATS].copy()
max_rows = 25000
if len(X_te) > max_rows:
    X_shap = X_te.sample(n=max_rows, random_state=42)
else:
    X_shap = X_te

expl = shap.TreeExplainer(lgbm)
shap_vals = expl.shap_values(X_shap)

# %%
# mean(|SHAP|) global ranking
mean_abs = np.abs(shap_vals).mean(axis=0)
global_imp = (
    pd.DataFrame({"feature": X_shap.columns, "mean_abs_shap": mean_abs})
    .sort_values("mean_abs_shap", ascending=False)
    .reset_index(drop=True)
)
global_imp.to_csv(RES_DIR / "shap_global_lightgbm_with_cat.csv", index=False)

# ----- NEW: restrict to top-K for plots -----
TOPK = 20
topk_feats = global_imp["feature"].head(TOPK).tolist()
topk_idx = [list(X_shap.columns).index(f) for f in topk_feats]
X_topk = X_shap[topk_feats]
shap_topk = shap_vals[:, topk_idx]

# Summary (bar) — top 20 only
plt.figure()
shap.summary_plot(shap_topk, X_topk, plot_type="bar", show=False, max_display=TOPK)
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_bar_lightgbm.png", dpi=300)  # same filename, now top-20
plt.close()

# Beeswarm — top 20 only
plt.figure()
shap.summary_plot(shap_topk, X_topk, show=False, max_display=TOPK)
plt.tight_layout()
plt.savefig(
    FIG_DIR / "shap_beeswarm_lightgbm.png", dpi=300
)  # same filename, now top-20
plt.close()

# Dependence plots for top-6 features (2x3 grid)
top6 = global_imp["feature"].head(6).tolist()
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, feat in zip(axes.ravel(), top6):
    shap.dependence_plot(feat, shap_vals, X_shap, ax=ax, show=False)
fig.tight_layout()
fig.savefig(FIG_DIR / "shap_dependence_grid_lightgbm.png", dpi=300)
plt.close(fig)

print("Done. Saved SHAP and coefficients to results/ and figures/.")


# %%
# -------------------------
# Diagnostics: agreement checks across models
# -------------------------


def sign_agreement_lpm_vs_logistic(
    coef_lpm: pd.DataFrame, coef_log: pd.DataFrame, topk: int = 30
) -> float:
    """Share of matching signs among top-|beta| features (by LPM magnitude) that are present in both models."""
    common = coef_lpm.merge(coef_log, on="feature", suffixes=("_lpm", "_log"))
    top = common.reindex(
        common["beta_std_lpm"].abs().sort_values(ascending=False).index
    ).head(topk)
    rate = (np.sign(top["beta_std_lpm"]) == np.sign(top["beta_std_log"])).mean()
    top.to_csv(RES_DIR / "coef_overlap_lpm_logistic.csv", index=False)
    return float(rate)


def spearman_vs_shap_abs(coef_df: pd.DataFrame, shap_global_csv: Path) -> float:
    """Spearman correlation between |beta| and mean|SHAP| on overlapping features."""
    shap_g = pd.read_csv(shap_global_csv)
    merged = coef_df.merge(shap_g, on="feature", how="inner")
    rho = merged["beta_std"].abs().corr(merged["mean_abs_shap"], method="spearman")
    merged.to_csv(RES_DIR / "coef_vs_shap_lightgbm.csv", index=False)
    return float(rho)


# Compute diagnostics
sign_rate = sign_agreement_lpm_vs_logistic(coef_lpm, coef_log, topk=30)
rho_shap = spearman_vs_shap_abs(coef_lpm, RES_DIR / "shap_global_lightgbm_with_cat.csv")

print(f"[DIAG] LPM vs Logistic sign agreement (top-30 LPM features): {sign_rate:.2f}")
print(f"[DIAG] Spearman(|LPM beta|, mean|SHAP|) on overlap: {rho_shap:.2f}")

# %%
# ----- Rank-based comparability helpers -----


def rank_corr(a: pd.Series, b: pd.Series) -> float:
    """Spearman correlation on the intersection of indices."""
    idx = a.index.intersection(b.index)
    if len(idx) < 3:
        return np.nan
    return a.loc[idx].rank().corr(b.loc[idx].rank(), method="spearman")


def topk_overlap(a: pd.Series, b: pd.Series, k: int = 20) -> float:
    """Jaccard overlap of top-k absolute-magnitude features."""
    A = set(a.abs().sort_values(ascending=False).head(k).index)
    B = set(b.abs().sort_values(ascending=False).head(k).index)
    return len(A & B) / max(1, len(A | B))


# Build comparable series:
lpm_s = coef_lpm.set_index("feature")["beta_std"].copy()
log_s = coef_log.set_index("feature")["beta_std"].copy()

# SHAP global importance (mean|φ|)
shap_g = pd.read_csv(RES_DIR / "shap_global_lightgbm_with_cat.csv")
shap_s = shap_g.set_index("feature")["mean_abs_shap"].copy()

# Optional: convert logistic β from per+1SD to per-unit (log-odds per unit)
# β_per_unit = β_std / sd
log_unit = (log_s / log_sds).dropna()

# Diagnostics (rank-based)
diag = {
    "spearman_LPM_vs_LogStd": rank_corr(lpm_s.abs(), log_s.abs()),
    "spearman_LPM_vs_LogUnit": rank_corr(lpm_s.abs(), log_unit.abs()),
    "spearman_LPM_vs_SHAP": rank_corr(lpm_s.abs(), shap_s),
    "spearman_LogStd_vs_SHAP": rank_corr(log_s.abs(), shap_s),
    "spearman_LogUnit_vs_SHAP": rank_corr(log_unit.abs(), shap_s),
    "jaccard_top20_LPM_LogStd": topk_overlap(lpm_s, log_s, k=20),
    "jaccard_top20_LPM_SHAP": topk_overlap(lpm_s, shap_s, k=20),
    "jaccard_top20_LogStd_SHAP": topk_overlap(log_s, shap_s, k=20),
}
pd.Series(diag).to_csv(RES_DIR / "interpretability_rank_diagnostics.csv")
print("[RANK DIAG]", diag)


# %%
# Map features → families (align with your feature naming)
def feature_family(name: str) -> str:
    if name.startswith("discount_flag_lag_"):
        return "lags"
    if name.startswith("discount_flag_roll_sum_"):
        return "rolling"
    if name.startswith("other_retailers_lag_"):
        return "spillover"
    if name in {"weeks_since_own_last_discount", "log_weeks_since_own_last_discount"}:
        return "time_since"
    if name in {"sin_woy", "cos_woy"}:
        return "seasonality"
    if "lvl_discount_rate_" in name:
        return "group_rates"
    if name.startswith("discount_flag_decay_"):
        return "decay_own"
    if name.startswith("other_retailers_decay_"):
        return "decay_other"
    if name in {"retailer_group", "category"}:
        return "categorical"
    if name == "product_target_encode":
        return "target_encode"
    return "other"


grouped = (
    shap_g.assign(family=lambda d: d["feature"].map(feature_family))
    .groupby("family")["mean_abs_shap"]
    .sum()
    .sort_values(ascending=False)
)
grouped.to_csv(RES_DIR / "shap_grouped_lightgbm.csv")

plt.figure(figsize=(7, 4))
grouped.plot(kind="bar")
plt.ylabel("Sum of mean|SHAP| (log-odds units)")
plt.title("LightGBM — SHAP importance by feature family")
plt.tight_layout()
plt.savefig(FIG_DIR / "shap_grouped_lightgbm.png", dpi=300)
plt.close()


# %%
def topk_matrix(series_dict: dict[str, pd.Series], k: int = 20) -> pd.DataFrame:
    # Binary matrix: features x models (1 = in model’s top-k by |value|)
    feats = set()
    tops = {}
    for m, s in series_dict.items():
        top = s.abs().sort_values(ascending=False).head(k).index.tolist()
        tops[m] = set(top)
        feats |= tops[m]
    feats = sorted(feats)
    M = pd.DataFrame(0, index=feats, columns=series_dict.keys())
    for m, S in tops.items():
        M.loc[list(S), m] = 1
    return M


M = topk_matrix({"LPM": lpm_s, "Logistic": log_s, "LightGBM_SHAP": shap_s}, k=20)
M.to_csv(RES_DIR / "topk_overlap_matrix.csv")

plt.figure(figsize=(8, 6))
import seaborn as sns

sns.heatmap(M, cmap="Blues", cbar=False)
plt.title("Top-20 feature overlap across models (1 = in top-20)")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(FIG_DIR / "topk_overlap_heatmap.png", dpi=300)
plt.close()

# %%

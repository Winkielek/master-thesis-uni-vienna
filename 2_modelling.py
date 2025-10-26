# %%
from typing import List, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# %%
WEEKS_LAGS = [1, 2, 4, 8, 12]
ROLL_WINDOWS = [2, 4, 8, 12]
DECAY_ALPHAS = [0.05, 0.1, 0.2, 0.3]

# %%
# --------------------------------
# Data Preparation
# --------------------------------


def preprocess_data(raw: pd.DataFrame) -> pd.DataFrame:
    yw = raw["year_week"].str.split("-", expand=True).astype(int)
    raw["week_start"] = pd.to_datetime(
        yw[0].astype(str) + "-W" + yw[1].astype(str) + "-1",
        format="%G-W%V-%u",
    )

    all_weeks = pd.date_range(
        raw["week_start"].min(), raw["week_start"].max(), freq="W-MON"
    )
    products = raw["product_id"].unique()
    retailers = raw["retailer_group"].unique()
    states = raw["state"].unique()

    mi = pd.MultiIndex.from_product(
        [all_weeks, products, retailers, states],
        names=["week_start", "product_id", "retailer_group", "state"],
    )
    full = pd.DataFrame(index=mi).reset_index()

    panel = full.merge(
        raw[["week_start", "product_id", "retailer_group", "state", "discount_flag"]],
        on=["week_start", "product_id", "retailer_group", "state"],
        how="left",
    ).fillna({"discount_flag": 0})

    panel["entity_id"] = (
        panel["product_id"].astype(str)
        + "_"
        + panel["retailer_group"]
        + "_"
        + panel["state"]
    )

    # identify entities with zero total discounts
    total_discounts = panel.groupby("entity_id")["discount_flag"].sum()
    no_disc = total_discounts[total_discounts == 0].index
    # filter them out
    panel = panel[~panel["entity_id"].isin(no_disc)].copy()

    static = (
        raw[["product_id", "product_name", "category_name", "brand_name"]]
        .rename(
            columns={
                "category_name": "category",
                "brand_name": "brand",
            }
        )
        .drop_duplicates()
    )
    panel = panel.merge(static, on="product_id", how="left")
    panel = panel.sort_values(
        ["product_id", "state", "retailer_group", "week_start"]
    ).reset_index(drop=True)

    return panel


# %%
# --------------------------------
# Feature Engineering
# --------------------------------


def add_lags(
    df: pd.DataFrame,
    col: str,
    lags: List[int] = WEEKS_LAGS,
    group_cols: List[str] = ["product_id", "retailer_group", "state"],
    fill_na: Optional[float] = None,
) -> pd.DataFrame:
    """
    Adds lag features for `col` over specified weeks with missing indicators.
    """
    grp = df.groupby(group_cols)[col]
    for lag in lags:
        lag_col = f"{col}_lag_{lag}w"
        miss_col = f"{lag_col}_missing"
        df[lag_col] = grp.shift(lag)
        df[miss_col] = df[lag_col].isna().astype(int)
    if fill_na is not None:
        df.fillna({f"{col}_lag_{lag}w": fill_na for lag in lags}, inplace=True)
    return df


def add_rolling(
    df: pd.DataFrame,
    col: str,
    windows: List[int],
    agg: str = "sum",
    group_cols: List[str] = ["product_id", "retailer_group", "state"],
) -> pd.DataFrame:
    """
    Rolling aggregation of `col` (t-1 backwards) over specified windows.
    """

    shifted = df.groupby(group_cols)[col].shift(1)
    for w in windows:
        feat = f"{col}_roll_{agg}_{w}w"
        df[feat] = shifted.rolling(window=w, min_periods=1).agg(agg).fillna(0)
    return df


def add_cross_retailer_spill(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute same-week total and last-week competitor discounts.
    """
    # Total across retailers
    total = (
        df.groupby(["product_id", "week_start", "state"])["discount_flag"]
        .sum()
        .rename("total_disc_t")
    )
    df = df.join(total, on=["product_id", "week_start", "state"])

    # Own retailer discounts
    own = df.groupby(["product_id", "retailer_group", "state"])["discount_flag"].shift(
        0
    )

    df["other_retailers"] = df["total_disc_t"] - own

    return df.drop(columns=["total_disc_t"])


def add_time_since_last_discount(
    df: pd.DataFrame,
    col: str = "discount_flag",
) -> pd.DataFrame:
    """
    Weeks since last `col` event and its log transform.
    """
    lag1 = df.groupby(["product_id", "retailer_group", "state"])[col].shift(1).fillna(0)
    df["weeks_since_own_last_discount"] = lag1.groupby((lag1 == 1).cumsum()).cumcount()
    df["log_weeks_since_own_last_discount"] = np.log1p(
        df["weeks_since_own_last_discount"]
    )

    lag1 = df.groupby(["product_id"])[col].shift(1).fillna(0)
    df["weeks_since_any_last_discount"] = lag1.groupby((lag1 == 1).cumsum()).cumcount()
    df["log_weeks_since_any_last_discount"] = np.log1p(
        df["weeks_since_any_last_discount"]
    )
    return df


def add_group_level_discount_rate(
    df: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """
    Rolling group-level discount rates for `group_col`.
    """
    weekly = (
        df.groupby([group_col, "week_start"])["discount_flag"]
        .mean()
        .rename(f"{group_col}_lvl_discount_rate")
    )
    return df.join(weekly, on=[group_col, "week_start"])


def add_seasonality(df: pd.DataFrame, period: int = 52) -> pd.DataFrame:
    """
    Add sine/cosine transforms of week-of-year.
    """
    df["week_of_year"] = df["week_start"].dt.isocalendar().week
    df["sin_woy"] = np.sin(2 * np.pi * df["week_of_year"] / period)
    df["cos_woy"] = np.cos(2 * np.pi * df["week_of_year"] / period)
    return df


def add_exponential_decay(
    df: pd.DataFrame,
    col: str,
    alphas: List[float] = DECAY_ALPHAS,
    group_cols: List[str] = ["product_id", "retailer_group", "state"],
) -> pd.DataFrame:
    """
    Apply exponential decay to `col` over specified alphas.
    """
    for alpha in alphas:
        df[f"{col}_decay_{alpha:.2f}"] = df.groupby(group_cols)[col].transform(
            lambda x: x.shift(1).ewm(alpha=alpha, adjust=False).mean().fillna(0)
        )
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all engineered features on panel DataFrame.
    """
    # 1) Lag features
    df = add_lags(df, "discount_flag")
    df = add_rolling(df, "discount_flag", ROLL_WINDOWS, agg="sum")
    df = add_exponential_decay(df, "discount_flag")

    # 4) Time since last discount
    df = add_time_since_last_discount(df)

    # 5) Cross-retailer spillover
    df = add_cross_retailer_spill(df)
    df = add_lags(df, "other_retailers", WEEKS_LAGS)
    df = add_rolling(df, "other_retailers", ROLL_WINDOWS, agg="sum")
    df = add_exponential_decay(df, "other_retailers")

    # 6) Seasonality
    df = add_seasonality(df)

    # 7) Brand and category group-level rates
    for col in ["brand", "category"]:
        df = add_group_level_discount_rate(df, col)
        df = add_lags(df, f"{col}_lvl_discount_rate", WEEKS_LAGS)
        df = add_rolling(
            df,
            f"{col}_lvl_discount_rate",
            ROLL_WINDOWS,
            agg="mean",
            group_cols=[col],
        )

    # Category features
    df[["retailer_group", "state", "category", "brand"]] = df[
        ["retailer_group", "state", "category", "brand"]
    ].astype("category")

    return df


# %%
# --------------------------------
# Model Definitions
# --------------------------------


class NaiveModel:
    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        p = (
            (X["other_retailers_lag_1w"] > 0).astype(int)
            * (X["discount_flag_lag_1w"] == 0).astype(int)
            * (X["discount_flag_lag_2w"] == 0).astype(int)
        )

        return np.vstack([1 - p, p]).T


class MarkovChain:
    """
    A flexible discrete‐time Markov chain classifier:
      - order: how many past lags to condition on
      - by_entity: whether to estimate one transition table per entity_id
      - alpha: additive smoothing (Laplace) toward the global mean
    """

    def __init__(self, order=1, by_entity=False, alpha: float = 0.0):
        self.order = order
        self.by_entity = by_entity
        self.alpha = alpha
        self.probs = {}  # maps (entity?,) + context -> P(y=1 | context)
        self.global_mean = None

    def fit(self, X, y):
        df = X.copy()
        df["y"] = y
        self.global_mean = y.mean()

        # Build column names for the last `order` lags
        lag_cols = [f"discount_flag_lag_{l}w" for l in WEEKS_LAGS[: self.order]]

        # Build a single “context” string (e.g. "1_0_1" for order=3)
        df["_ctx"] = df[lag_cols].astype(int).astype(str).agg("_".join, axis=1)

        # Decide grouping keys
        if self.by_entity:
            group_keys = ["entity_id", "_ctx"]
        else:
            group_keys = ["_ctx"]

        # Count and sum per context (and per-entity if requested)
        grp = df.groupby(group_keys)["y"]
        count = grp.count()
        summ = grp.sum()

        # Compute smoothed probabilities
        for key in count.index:
            n = count.loc[key]
            s = summ.loc[key]
            p = (s + self.alpha * self.global_mean) / (n + self.alpha)
            self.probs[key] = p

        return self

    def predict_proba(self, X):
        df = X.copy()
        lag_cols = [f"discount_flag_lag_{l}w" for l in WEEKS_LAGS[: self.order]]
        df["_ctx"] = df[lag_cols].astype(int).astype(str).agg("_".join, axis=1)

        p1_list = []
        for ent, ctx in zip(df.get("entity_id", [None] * len(df)), df["_ctx"]):
            key = (ent, ctx) if self.by_entity else (ctx,)
            p1_list.append(self.probs.get(key, self.global_mean))

        p1 = np.array(p1_list)
        return np.column_stack([1 - p1, p1])


class ARLogit:
    def __init__(self):
        self.res = None
        self.cols = None

    def fit(self, X, y):
        Xc = sm.add_constant(X).astype(float)
        self.res = sm.Logit(y.astype(float), Xc).fit(
            method="bfgs", maxiter=500, disp=False
        )
        self.cols = Xc.columns
        return self

    def predict_proba(self, X):
        Xc = sm.add_constant(X)[self.cols].astype(float)
        p = self.res.predict(Xc)
        return np.vstack([1 - p, p]).T


class LPMWithFEManual:
    def __init__(self):
        self.beta = None
        self.entity_offset = None
        self.global_offset = None
        self.feat_cols = None

    def fit(self, X, y):
        df = X.copy()
        df["y"] = y.astype(float)

        # 1) choose features (exclude the two non-numeric columns)
        self.feat_cols = [c for c in X.columns if c not in ("entity_id", "week_start")]

        # 2) cast all feature columns to float
        df[self.feat_cols] = df[self.feat_cols].astype(float)

        # 3) group for within‐transforms
        grouped = df.groupby("entity_id")

        # 4) compute within‐means
        X_mat = df[self.feat_cols]
        y_vec = df["y"]
        X_bar = grouped[self.feat_cols].transform("mean")
        y_bar = grouped["y"].transform("mean")

        # 5) demean and fit OLS *without* intercept
        X_dm = X_mat - X_bar
        y_dm = y_vec - y_bar
        # ensure pure numpy float
        X_dm = np.asarray(X_dm, dtype=float)
        y_dm = np.asarray(y_dm, dtype=float)
        ols = sm.OLS(y_dm, X_dm).fit()
        self.beta = pd.Series(ols.params, index=self.feat_cols)

        # 6) compute entity‐level offsets
        Xi_means = grouped[self.feat_cols].mean()
        yi_means = grouped["y"].mean()
        offs = yi_means - Xi_means.dot(self.beta)
        self.entity_offset = offs

        # 7) global fallback intercept
        overall_X_mean = X_mat.mean()
        overall_y_mean = y_vec.mean()
        self.global_offset = overall_y_mean - overall_X_mean.dot(self.beta)

        return self

    def predict_proba(self, X):
        df = X.copy()
        # linear term
        lin = df[self.feat_cols].astype(float).dot(self.beta)
        # add intercept per entity (or fallback)
        off = df["entity_id"].map(self.entity_offset).fillna(self.global_offset)
        p1 = (lin + off).clip(0, 1)
        return np.column_stack([1 - p1, p1])


# --------------------------------
# 3) GEE (population‐averaged Logit) with AR(1) within entity
# --------------------------------
class GEEModel:
    def __init__(self):
        self.res = None
        self.feat_cols = None

    def fit(self, X, y):
        # 1) Copy input and bind response
        df = X.copy()
        df["y"] = y.astype(float)

        # 2) Identify feature columns (exclude entity_id)
        self.feat_cols = [c for c in X.columns if c != "entity_id"]

        # 3) Cast all feature columns to plain float64
        df[self.feat_cols] = df[self.feat_cols].astype("float64")

        # 4) Also ensure y is float
        df["y"] = df["y"].astype("float64")

        # 5) Build formula
        formula = "y ~ " + " + ".join(self.feat_cols)

        # 6) Fit the GEE
        self.res = sm.GEE.from_formula(
            formula,
            groups="entity_id",
            data=df,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Independence(),
        ).fit(maxiter=300)

        return self

    def predict_proba(self, X):
        # 1) Copy & cast features again
        df = X.copy()
        df[self.feat_cols] = df[self.feat_cols].astype("float64")

        # 2) Predict — res.predict takes a DataFrame with the same columns
        p1 = self.res.predict(df).astype(float).clip(0, 1)

        # 3) Return the usual 2-col array
        return np.column_stack([1 - p1, p1])


def split_train_test(df: pd.DataFrame, cutoff: str = "2024-01-01"):
    return df[df.week_start < cutoff], df[df.week_start >= cutoff]


# %%
raw = pd.read_csv("time_series.csv")

# %%
panel = preprocess_data(raw)
panel = panel[panel["state"] == "Wien"].copy()
panel.to_csv("panel_data_raw.csv", index=False)

# %%
panel = create_features(panel)
panel.replace([np.inf, -np.inf], np.nan, inplace=True)
panel.dropna(inplace=True)

panel.to_csv("panel_data_features.csv", index=False)
# %%

# %%
# 1) Pure time–series inertia
basic_lag_feats = ["discount_flag_lag_1w", "discount_flag_lag_2w"]

# 2) Add more history depth
deep_lag_feats = [f"discount_flag_lag_{l}w" for l in WEEKS_LAGS]

# 3) Add rolling persistence
roll_feats = [f"discount_flag_roll_sum_{w}w" for w in ROLL_WINDOWS]

# 4) Add cross‐retailer spill
spill_feats = [f"other_retailers_lag_{l}w" for l in WEEKS_LAGS]

# 5) Add “time since last” dynamics
time_since_feats = [
    "weeks_since_own_last_discount",
    "log_weeks_since_own_last_discount",
]

# 6) Add seasonality
seas_feats = ["sin_woy", "cos_woy"]

# 7) Add brand/category group‐level rates
group_feats = [
    *[
        f"{col}_lvl_discount_rate_lag_{l}w"
        for col in ["brand", "category"]
        for l in WEEKS_LAGS
    ],
    *[
        f"{col}_lvl_discount_rate_roll_mean_{w}w"
        for col in ["brand", "category"]
        for w in ROLL_WINDOWS
    ],
]


# 8) Add decay features
decay_feats = [f"discount_flag_decay_{decay:.2f}" for decay in DECAY_ALPHAS] + [
    f"other_retailers_decay_{decay:.2f}" for decay in DECAY_ALPHAS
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

numeric_feats_global = [
    f
    for f in all_features + ["product_target_encode"]
    if f not in categorical_feats_global
]


import warnings

import numpy as np


class VIFSelector(BaseEstimator, TransformerMixin):
    """
    Iteratively drop numeric features whose VIF > thresh,
    caching results for repeated (feature_set, thresh) pairs.
    """

    # Shared cache mapping (frozenset(columns), thresh) -> surviving feature list
    _cache = {}

    def __init__(self, thresh: float = 5.0, verbose: bool = False):
        self.thresh = thresh
        self.verbose = verbose
        self.features_ = None

    def fit(self, X, y=None):
        # Copy & ensure floats
        df = X.copy().astype(float)
        feats = list(df.columns)
        key = (frozenset(feats), self.thresh)

        # If we've seen this exact set + thresh before, reuse it
        if key in VIFSelector._cache:
            self.features_ = VIFSelector._cache[key]
            return self

        # Otherwise, compute VIF drops
        while True:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                vif_vals = []
                for i in range(len(feats)):
                    try:
                        v = variance_inflation_factor(df[feats].values, i)
                    except Exception:
                        v = np.inf
                    vif_vals.append(v)

            # Map feature -> VIF, bump inf/nan above thresh
            vif = {
                feat: (val if np.isfinite(val) else self.thresh + 1.0)
                for feat, val in zip(feats, vif_vals)
            }
            max_feat, max_v = max(vif.items(), key=lambda kv: kv[1])

            # Stop if all VIFs <= threshold
            if max_v <= self.thresh:
                break

            # Drop the worst offender
            feats.remove(max_feat)
            df = df[feats]
            if self.verbose:
                print(f"Dropped {max_feat} (VIF={max_v:.1f})")

        # Cache and return
        self.features_ = feats
        VIFSelector._cache[key] = feats
        return self

    def transform(self, X):
        return X[self.features_]


def make_model_pipeline(
    model,
    feature_list: List[str],
    requires_encoding: bool,
    requires_scaling: bool,
    vif_thresh: Optional[float] = None,
):
    """
    Builds a Pipeline that:
      - Runs VIFSelector on numeric cols (if vif_thresh is set),
      - Then StandardScaler on numeric cols (if requires_scaling),
      - Then OneHotEncoder on categoricals (if requires_encoding),
      - Finally your estimator.
    """
    # if absolutely no preprocessing requested, just hand back the model
    if not requires_encoding and not requires_scaling and vif_thresh is None:
        return model

    # 1) split your features
    cats = [f for f in categorical_feats_global if f in feature_list]
    nums = [f for f in feature_list if f not in cats]

    transformers = []

    # 2) numeric pipeline
    if nums:
        num_steps = []
        if vif_thresh is not None:
            num_steps.append(("vif", VIFSelector(thresh=vif_thresh, verbose=True)))
        if requires_scaling:
            num_steps.append(("scale", StandardScaler()))
        else:
            num_steps.append(("pass", "passthrough"))
        # wrap into Pipeline, then ColumnTransformer
        transformers.append(("num", Pipeline(num_steps), nums))

    # 3) categorical pipeline
    if cats:
        if requires_encoding:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
        else:
            transformers.append(("cat", "drop", cats))

    preprocessor = ColumnTransformer(transformers, remainder="drop")

    return Pipeline(
        [
            ("prep", preprocessor),
            ("clf", model),
        ]
    )


class ScaledStatsModel:
    def __init__(
        self,
        estimator,
        numeric_features: List[str],
        vif_thresh: float = None,
        verbose: bool = True,
    ):
        self.estimator = estimator
        self.numeric_features = numeric_features
        self.vif_thresh = vif_thresh
        self.verbose = verbose
        self.scaler = StandardScaler()
        self.vif = (
            VIFSelector(thresh=vif_thresh, verbose=verbose)
            if vif_thresh is not None
            else None
        )

    def fit(self, X: pd.DataFrame, y):
        Xc = X.copy()

        # --- 1) VIF-based dropping only on truly numeric columns ---
        if self.vif:
            # pick only numeric columns out of the ones the user gave us
            num_feats = [f for f in self.numeric_features if is_numeric_dtype(Xc[f])]
            # run our VIFSelector on that subset
            X_num = Xc[num_feats]
            X_num_sel = pd.DataFrame(
                self.vif.fit_transform(X_num),
                columns=self.vif.features_,
                index=Xc.index,
            )
            # re-assemble: keep all other columns untouched
            Xc = pd.concat([X_num_sel, Xc.drop(columns=num_feats)], axis=1)
            # update which numeric_features we’ll scale/predict on next
            self.numeric_features = self.vif.features_

        # --- 2) scaling only those numeric_features surviving above ---
        if self.numeric_features:
            Xc[self.numeric_features] = self.scaler.fit_transform(
                Xc[self.numeric_features]
            )

        # --- 3) hand over the full DataFrame to the statsmodel estimator ---
        self.estimator.fit(Xc, y)
        return self

    def predict_proba(self, X: pd.DataFrame):
        Xc = X.copy()
        if self.numeric_features:
            Xc[self.numeric_features] = self.scaler.transform(Xc[self.numeric_features])
        return self.estimator.predict_proba(Xc)


def train_test_feature_engineering(
    train: pd.DataFrame,
    test: pd.DataFrame,
    m_prod: float = 10,
    m_cat: float = 10,
):
    train = train.copy()
    test = test.copy()

    # global mean of the target
    μ = train["discount_flag"].mean()

    # ---- product_id target encoding ----
    prod_agg = (
        train.groupby("product_id")["discount_flag"]
        .agg(["sum", "count"])
        .assign(te=lambda df: (df["sum"] + m_prod * μ) / (df["count"] + m_prod))["te"]
    )
    train["product_target_encode"] = train["product_id"].map(prod_agg).fillna(μ)
    test["product_target_encode"] = test["product_id"].map(prod_agg).fillna(μ)

    # ---- category target encoding ----
    cat_agg = (
        train.groupby("category")["discount_flag"]
        .agg(["sum", "count"])
        .assign(te=lambda df: (df["sum"] + m_cat * μ) / (df["count"] + m_cat))["te"]
    )
    train["category_target_encode"] = train["category"].map(cat_agg).fillna(μ)
    test["category_target_encode"] = test["category"].map(cat_agg).fillna(μ)

    return train, test


# %%
# name,          estimator,                                                                         features,                                                        needs_enc, needs_scl, vif_thresh
run_config = [
    # rule‐based
    (
        "Naive",
        NaiveModel(),
        ["other_retailers_lag_1w", "discount_flag_lag_1w", "discount_flag_lag_2w"],
        False,
        False,
        None,
    ),
    # Markov chains
    (
        "Markov-2",
        MarkovChain(order=2, by_entity=False),
        basic_lag_feats + deep_lag_feats,
        False,
        False,
        None,
    ),
    (
        "Markov-1 (by ent)",
        MarkovChain(order=1, by_entity=True),
        basic_lag_feats + deep_lag_feats + ["entity_id"],
        False,
        False,
        None,
    ),
    (
        "Markov-2 (by ent)",
        MarkovChain(order=2, by_entity=True),
        basic_lag_feats + deep_lag_feats + ["entity_id"],
        False,
        False,
        None,
    ),
    (
        "Markov-3 (by ent)",
        MarkovChain(order=3, by_entity=True),
        basic_lag_feats + deep_lag_feats + ["entity_id"],
        False,
        False,
        None,
    ),
    # AR-Logit variants (VIF + scale inside wrapper)
    (
        "AR-Logit (2 lags)",
        ScaledStatsModel(ARLogit(), basic_lag_feats, vif_thresh=10),
        basic_lag_feats,
        False,
        False,
        None,
    ),
    (
        "AR-Logit (deep)",
        ScaledStatsModel(ARLogit(), deep_lag_feats, vif_thresh=10),
        deep_lag_feats,
        False,
        False,
        None,
    ),
    (
        "Logit + roll",
        ScaledStatsModel(ARLogit(), deep_lag_feats + roll_feats, vif_thresh=10),
        deep_lag_feats + roll_feats,
        False,
        False,
        None,
    ),
    (
        "Logit + spill",
        ScaledStatsModel(
            ARLogit(), deep_lag_feats + roll_feats + spill_feats, vif_thresh=10
        ),
        deep_lag_feats + roll_feats + spill_feats,
        False,
        False,
        None,
    ),
    (
        "Logit + time",
        ScaledStatsModel(
            ARLogit(),
            deep_lag_feats + roll_feats + spill_feats + time_since_feats,
            vif_thresh=10,
        ),
        deep_lag_feats + roll_feats + spill_feats + time_since_feats,
        False,
        False,
        None,
    ),
    (
        "Logit + seas",
        ScaledStatsModel(
            ARLogit(),
            deep_lag_feats + roll_feats + spill_feats + time_since_feats + seas_feats,
            vif_thresh=10,
        ),
        deep_lag_feats + roll_feats + spill_feats + time_since_feats + seas_feats,
        False,
        False,
        None,
    ),
    (
        "Logit + full econ",
        ScaledStatsModel(
            ARLogit(),
            deep_lag_feats
            + roll_feats
            + spill_feats
            + time_since_feats
            + seas_feats
            + group_feats,
            vif_thresh=10,
        ),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats,
        False,
        False,
        None,
    ),
    # Linear FE / GEE (VIF + scale inside wrapper)
    (
        "LPMWithFE",
        ScaledStatsModel(
            LPMWithFEManual(),
            deep_lag_feats
            + roll_feats
            + spill_feats
            + time_since_feats
            + seas_feats
            + group_feats
            + ["entity_id", "week_start"],
            vif_thresh=10,
        ),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + ["entity_id", "week_start"],
        False,
        False,
        None,
    ),
    (
        "GEE",
        ScaledStatsModel(
            GEEModel(),
            deep_lag_feats
            + roll_feats
            + spill_feats
            + time_since_feats
            + seas_feats
            + group_feats
            + ["entity_id"],
            vif_thresh=10,
        ),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + ["entity_id"],
        False,
        False,
        None,
    ),
    # pure-sklearn linear classifiers (add VIFSelector in pipeline)
    (
        "Logistic (no cat)",
        LogisticRegression(max_iter=500),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats,
        False,
        True,
        10,
    ),
    (
        "Logistic (no cat + product encode)",
        LogisticRegression(max_iter=500),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats
        + ["product_target_encode"],
        False,
        True,
        10,
    ),
    (
        "Logistic (no cat + product encode + category encode)",
        LogisticRegression(max_iter=500),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats
        + ["product_target_encode", "category_target_encode"],
        False,
        True,
        10,
    ),
    (
        "Logistic (no cat + product encode + balanced)",
        LogisticRegression(max_iter=500, class_weight="balanced"),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats
        + ["product_target_encode"],
        False,
        True,
        10,
    ),
    # (
    #     "Lasso (no cat + product encode)",
    #     LogisticRegression(
    #         solver="saga",
    #         penalty="l1",
    #         max_iter=500,
    #         C=0.01,
    #     ),
    #     deep_lag_feats
    #     + roll_feats
    #     + spill_feats
    #     + time_since_feats
    #     + seas_feats
    #     + group_feats
    #     + decay_feats
    #     + ["product_target_encode"],
    #     False,
    #     True,
    #     10,
    # ),
    # tree-based (collinearity not a concern)
    (
        "RandomForest (no cat)",
        RandomForestClassifier(n_estimators=300, n_jobs=-1),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats,
        False,
        False,
        None,
    ),
    (
        "RandomForest (with category encode + retailer)",
        RandomForestClassifier(n_estimators=300, n_jobs=-1),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats
        + ["retailer_group", "category_target_encode"],
        True,
        False,
        None,
    ),
    (
        "RandomForest (with cat)",
        RandomForestClassifier(n_estimators=300, n_jobs=-1),
        all_features,
        True,
        False,
        None,
    ),
    (
        "RandomForest (with cat + product encode)",
        RandomForestClassifier(n_estimators=300, n_jobs=-1),
        all_features + ["product_target_encode"],
        True,
        False,
        None,
    ),
    (
        "LightGBM (no cat)",
        lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.01),
        deep_lag_feats
        + roll_feats
        + spill_feats
        + time_since_feats
        + seas_feats
        + group_feats
        + decay_feats,
        False,
        False,
        None,
    ),
    (
        "LightGBM (with cat)",
        lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.01),
        all_features,
        False,
        False,
        None,
    ),
    (
        "LightGBM (with cat + tweedie loss)",
        lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.01, objective="tweedie"),
        all_features,
        False,
        False,
        None,
    ),
    (
        "LightGBM (with cat + product encode)",
        lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.01),
        all_features + ["product_target_encode"],
        False,
        False,
        None,
    ),
]


# %%
train, test = split_train_test(panel)
y_train = train["discount_flag"]
y_test = test["discount_flag"]

train, test = train_test_feature_engineering(train, test)

# %%
# ==== Training loop ====

all_preds = {}
metrics = []
for name, raw_model, feats, enc, scl, vif_tsh in run_config:
    print(f"Running {name} model...")
    pipe = make_model_pipeline(raw_model, feats, enc, scl, vif_tsh)
    X_tr, X_te = train[feats], test[feats]

    pipe.fit(X_tr, y_train)
    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba > 0.5).astype(int)

    metrics.append(
        {
            "model": name,
            "auc": roc_auc_score(y_test, proba),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
        }
    )

    all_preds[name] = pd.DataFrame(
        {
            "entity_id": test["entity_id"],
            "week_start": test["week_start"],
            "model": name,
            "proba": proba,
            "pred": pred,
        }
    )

# %%
pd.DataFrame(metrics)

# %%
df_all_preds = pd.concat(all_preds.values(), ignore_index=True)

# %%
df_all_preds.to_csv("predictions.csv", index=False)


# %%
import matplotlib.pyplot as plt
import shap

best_lgbm = lgb.LGBMClassifier(
    n_estimators=1000, learning_rate=0.01, objective="tweedie"
)

best_lgbm.fit(train[all_features], y_train)

# 2) Create a SHAP explainer
explainer = shap.TreeExplainer(best_lgbm)

# 3) Compute SHAP values on your test set
X_test = test[all_features]
shap_values = explainer.shap_values(X_test)

# 4a) Summary bar plot (mean absolute SHAP values)
shap.summary_plot(shap_values, X_test, plot_type="bar")
plt.tight_layout()

# 4b) Beeswarm plot (showing direction + density)
shap.summary_plot(shap_values, X_test)
plt.tight_layout()

# %%
shap.dependence_plot("discount_flag_decay_0.05", shap_values, X_test)

# %%
shap.dependence_plot("other_retailers_decay_0.30", shap_values, X_test)

# %%
# pick, say, the top 5 most common categories in your test set
top_cats = X_test["category"].value_counts().nlargest(5).index.tolist()

for cat in top_cats:
    X_sub = X_test[X_test["category"] == cat]
    if X_sub.shape[0] < 5:
        continue  # skip tiny groups

    shap_vals_sub = explainer.shap_values(X_sub)

    # bar plot of mean(|SHAP|) for this category
    plt.figure(figsize=(6, 4))
    shap.summary_plot(shap_vals_sub, X_sub, plot_type="bar", show=False)
    plt.title(f"Mean(|SHAP|) for Category = {cat}")
    plt.tight_layout()
    plt.show()

    # beeswarm if you want the full distribution
    plt.figure(figsize=(6, 4))
    shap.summary_plot(shap_vals_sub, X_sub, show=False)
    plt.title(f"Beeswarm SHAP for Category = {cat}")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 4))
    shap.dependence_plot("discount_flag_decay_0.10", shap_vals_sub, X_sub, show=False)
    plt.title(f"SHAP dependence for decay (α=0.10) in category '{cat}'")
    plt.tight_layout()
    plt.show()

# %%

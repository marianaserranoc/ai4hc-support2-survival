"""
utils.py - helper functions for the SUPPORT2 in-hospital mortality project
(AI for Healthcare group assignment).

Kept out of the notebook so the analysis reads cleanly. Every function is
deterministic given its inputs and seed.

Sections
--------
1. Data provenance and cohort helpers
2. Preprocessing pipelines
3. Survival helpers (KM, CIF, RMST, Cox -> CIF)
4. Fixed-horizon labels and metrics
5. Calibration
6. Uncertainty (bootstrap)
7. Decision analysis (net benefit, workload)
8. Subgroups
9. Plotting
10. Final deployable model
11. Model card generator

Changes in the merged version: predict_cif_from_csh uses the discrete Aalen-Johansen form
(reproduces the population curve exactly); fine_gray_frame added; recalibration hierarchy
(Recalibrator, crossfit_predict, choose_recalibration) added; render_model_card added.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# 1. Data provenance and cohort helpers
# --------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    """SHA-256 checksum of a file on disk (data provenance)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_frame(df: pd.DataFrame) -> str:
    """Order-independent-of-memory checksum of a DataFrame's CSV text."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


class CohortFlow:
    """Records each exclusion step with counts, for a cohort flow table."""

    def __init__(self, df: pd.DataFrame, label: str = "Source data"):
        self.rows = [{"step": label, "excluded": 0, "remaining": len(df)}]
        self.df = df

    def exclude(self, mask_keep: pd.Series, reason: str) -> pd.DataFrame:
        n_before = len(self.df)
        self.df = self.df.loc[mask_keep].copy()
        self.rows.append({"step": reason, "excluded": n_before - len(self.df),
                          "remaining": len(self.df)})
        return self.df

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def missingness_table(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame({
        "n_missing": df[cols].isna().sum(),
        "pct_missing": (100 * df[cols].isna().mean()).round(1),
    })
    return out.sort_values("pct_missing", ascending=False)


def table_one(df: pd.DataFrame, group: str, num_cols: Sequence[str],
              cat_cols: Sequence[str]) -> pd.DataFrame:
    """Baseline table by outcome group: median [IQR] for numeric, n (%) for categorical."""
    rows = []
    groups = list(df[group].dropna().unique())
    groups.sort()
    for c in num_cols:
        r = {"variable": c, "level": ""}
        for g in groups:
            s = df.loc[df[group] == g, c].dropna()
            r[str(g)] = f"{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}]" if len(s) else "-"
        r["% missing"] = round(100 * df[c].isna().mean(), 1)
        rows.append(r)
    for c in cat_cols:
        for lev in df[c].dropna().unique():
            r = {"variable": c, "level": str(lev)}
            for g in groups:
                sub = df.loc[df[group] == g, c]
                k = int((sub == lev).sum())
                r[str(g)] = f"{k} ({100 * k / max(len(sub), 1):.1f}%)"
            r["% missing"] = round(100 * df[c].isna().mean(), 1)
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Preprocessing pipelines (fit on training data only)
# --------------------------------------------------------------------------

def make_preprocessor(num_cols: Sequence[str], cat_cols: Sequence[str],
                      scale: bool = True) -> ColumnTransformer:
    """Median imputation (+ missing indicators) and optional scaling for numeric;
    most-frequent imputation and one-hot encoding for categorical."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first",
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", num_pipe, list(num_cols)),
                              ("cat", cat_pipe, list(cat_cols))],
                             verbose_feature_names_out=False)


def transformed_frame(pre: ColumnTransformer, X: pd.DataFrame) -> pd.DataFrame:
    """Apply a fitted preprocessor and return a DataFrame with feature names."""
    arr = pre.transform(X)
    return pd.DataFrame(arr, columns=pre.get_feature_names_out(), index=X.index)


# --------------------------------------------------------------------------
# 3. Survival helpers
# --------------------------------------------------------------------------

def rmst_from_km(kmf, tau: float) -> float:
    """Restricted mean survival time up to tau from a fitted lifelines KM."""
    from lifelines.utils import restricted_mean_survival_time
    return float(restricted_mean_survival_time(kmf, t=tau))


def rmst_bootstrap_ci(durations: np.ndarray, events: np.ndarray, tau: float,
                      n_boot: int = 300, seed: int = 0) -> Tuple[float, float, float]:
    """RMST with a percentile bootstrap 95% CI."""
    from lifelines import KaplanMeierFitter
    rng = np.random.default_rng(seed)
    d = np.asarray(durations, float)
    e = np.asarray(events, int)
    km = KaplanMeierFitter().fit(d, e)
    est = rmst_from_km(km, tau)
    vals = []
    n = len(d)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(rmst_from_km(KaplanMeierFitter().fit(d[idx], e[idx]), tau))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def cif_at(ajf, t: float) -> float:
    """Read an AalenJohansenFitter cumulative incidence at time t."""
    s = ajf.cumulative_density_.iloc[:, 0]
    s = s[s.index <= t]
    return float(s.iloc[-1]) if len(s) else 0.0


def predict_cif_from_csh(cph_event, cph_competing, X_df: pd.DataFrame,
                         times: Iterable[float]) -> pd.DataFrame:
    """Patient-level cumulative incidence of the event of interest from two
    cause-specific Cox models (event of interest, competing event).

    Discrete (product-limit) Aalen-Johansen form:
        F(t) = sum_j S(t_j-) * dH_event(t_j),  S(t_j) = prod (1 - dH_event - dH_competing)
    Adapted from the course utils. The course version uses S = exp(-H) and
    1 - exp(-dH), which under-counts events when many happen on the same day
    (follow-up here is in whole days). With no covariates this version
    reproduces the Aalen-Johansen (population) curve exactly.
    """
    H0e = cph_event.baseline_cumulative_hazard_.iloc[:, 0]
    H0c = cph_competing.baseline_cumulative_hazard_.iloc[:, 0]
    grid = np.union1d(H0e.index.values.astype(float), H0c.index.values.astype(float))
    H0e_g = H0e.reindex(grid).ffill().fillna(0.0).to_numpy()
    H0c_g = H0c.reindex(grid).ffill().fillna(0.0).to_numpy()
    ph_e = np.asarray(cph_event.predict_partial_hazard(X_df)).ravel()
    ph_c = np.asarray(cph_competing.predict_partial_hazard(X_df)).ravel()
    dHe = np.outer(ph_e, np.diff(H0e_g, prepend=0.0))
    dHc = np.outer(ph_c, np.diff(H0c_g, prepend=0.0))
    tot = dHe + dHc
    scale = np.where(tot > 1, 1 / np.where(tot > 0, tot, 1), 1.0)   # keep step probabilities <= 1
    dHe, dHc = dHe * scale, dHc * scale
    S = np.cumprod(1 - dHe - dHc, axis=1)
    S_prev = np.hstack([np.ones((len(X_df), 1)), S[:, :-1]])
    F = np.cumsum(S_prev * dHe, axis=1)
    out = {}
    for t in times:
        j = int(np.clip(np.searchsorted(grid, float(t), side="right") - 1, 0, grid.size - 1))
        out[f"CIF_{int(t)}d"] = F[:, j]
    return pd.DataFrame(out, index=X_df.index)


def fine_gray_frame(duration: np.ndarray, event_code: np.ndarray) -> pd.DataFrame:
    """Fine-Gray set-up for a dataset with NO censoring (every stay ends in death or
    discharge). In the subdistribution risk set, patients with the competing event
    (discharge alive) stay "at risk" forever with weight 1. That is exactly a Cox
    model in which discharged patients get a follow-up time beyond the last death
    and no event, so lifelines' CoxPHFitter can fit it directly."""
    d = np.asarray(duration, float)
    e = np.asarray(event_code, int)
    big = float(d.max()) + 1.0
    return pd.DataFrame({"T_fg": np.where(e == 2, big, d), "E_fg": (e == 1).astype(int)})


def net_risk_from_cox(cph_event, X_df: pd.DataFrame, t: float) -> np.ndarray:
    """1 - S_event(t | x) from the event-only Cox model (ignores the competing event)."""
    sf = cph_event.predict_survival_function(X_df, times=[t])
    return 1 - sf.to_numpy().ravel()


# --------------------------------------------------------------------------
# 4. Fixed-horizon labels and metrics
# --------------------------------------------------------------------------

def fixed_horizon_label(duration: np.ndarray, event_code: np.ndarray,
                        horizon: float, event_value: int = 1) -> np.ndarray:
    """1 if the event of interest happened on or before the horizon, else 0.

    Subjects with the competing event (discharge alive) before the horizon are a
    KNOWN 0: they can no longer die in hospital. Uses only (duration, event) -
    information that is fully observed by the horizon in this dataset because
    every stay ends in death or discharge (no loss to follow-up).
    """
    d = np.asarray(duration, float)
    e = np.asarray(event_code, int)
    return ((d <= horizon) & (e == event_value)).astype(int)


def metrics_binary(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    """AUROC, AUPRC, prevalence, Brier and Brier skill score vs average-risk baseline.
    The baseline predicts the observed prevalence for everyone."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    prev = y.mean()
    brier = brier_score_loss(y, p)
    brier_ref = brier_score_loss(y, np.full_like(p, prev))
    return {"n": len(y), "events": int(y.sum()), "prevalence": prev,
            "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "Brier": brier, "BSS": 1 - brier / brier_ref}


def cal_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Calibration slope (b) and calibration-in-the-large (observed - expected
    event rate). Slope from an (effectively) unpenalised logistic fit on logit(p)."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp, y)
    slope = float(lr.coef_[0, 0])
    citl = float(np.mean(y) - np.mean(p))
    return citl, slope


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-frequency bins."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / g["n"].sum())


# --------------------------------------------------------------------------
# 5. Calibration
# --------------------------------------------------------------------------

def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-frequency bins with observed rate and Wilson 95% interval."""
    df = pd.DataFrame({"y": np.asarray(y, int), "p": np.asarray(p, float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(n=("y", "size"), events=("y", "sum"),
                              mean_pred=("p", "mean"), obs_rate=("y", "mean"))
    z = 1.96
    n, ph = g["n"], g["obs_rate"]
    centre = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    g["obs_lo"], g["obs_hi"] = centre - half, centre + half
    return g.reset_index()


class Recalibrator:
    """Recalibration learned on validation data only.
    method: 'none' | 'intercept' (shift on the logit scale) | 'platt' (shift + stretch)
            | 'isotonic' (flexible, monotone). Listed from simplest to most flexible."""

    def __init__(self, method: str = "none"):
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        y = np.asarray(y, int)
        lp = np.log(p / (1 - p))
        if self.method == "intercept":
            # find a so that mean(sigmoid(lp + a)) == mean(y) (calibration-in-the-large = 0)
            from scipy.optimize import brentq
            self.a_ = brentq(lambda a: np.mean(1 / (1 + np.exp(-(lp + a)))) - y.mean(), -10, 10)
        elif self.method == "platt":
            self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
        elif self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        lp = np.log(p / (1 - p))
        if self.method == "intercept":
            return 1 / (1 + np.exp(-(lp + self.a_)))
        if self.method == "platt":
            return self.lr_.predict_proba(lp.reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return self.iso_.predict(p)
        return p


RECAL_ORDER = ("none", "intercept", "platt", "isotonic")


def crossfit_predict(y: np.ndarray, p: np.ndarray, method: str, k: int = 5,
                     seed: int = 0) -> np.ndarray:
    """Out-of-fold recalibrated predictions on validation: each patient is
    recalibrated by a mapping that never saw that patient."""
    from sklearn.model_selection import StratifiedKFold
    y, p = np.asarray(y, int), np.asarray(p, float)
    out = np.zeros_like(p)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(p, y):
        out[te] = Recalibrator(method).fit(p[tr], y[tr]).transform(p[te])
    return out


def choose_recalibration(y: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Recalibration hierarchy with the same standard as model choice: a method is
    kept only if its cross-fitted Brier improvement over 'none' has a paired-bootstrap
    95% CI entirely above zero. Among methods that pass, the SIMPLEST is chosen.
    Returns (chosen method, comparison table, dict of out-of-fold predictions)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    oof = {m: (p if m == "none" else crossfit_predict(y, p, m, seed=seed)) for m in RECAL_ORDER}
    rng = np.random.default_rng(seed)
    n = len(y)
    idxs = [rng.integers(0, n, n) for _ in range(n_boot)]
    rows, passing = [], []
    for m in RECAL_ORDER:
        citl, slope = cal_slope_intercept(y, oof[m])
        row = {"method": m, "Brier": brier_score_loss(y, oof[m]), "ECE": ece(y, oof[m]),
               "calibration-in-the-large": citl, "slope": slope}
        if m == "none":
            row.update({"Brier gain vs none": 0.0, "ci_low": np.nan, "ci_high": np.nan, "kept?": "reference"})
        else:
            gain = brier_score_loss(y, p) - brier_score_loss(y, oof[m])
            boots = [brier_score_loss(y[i], p[i]) - brier_score_loss(y[i], oof[m][i]) for i in idxs]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            ok = bool(lo > 0)
            if ok:
                passing.append(m)
            row.update({"Brier gain vs none": gain, "ci_low": lo, "ci_high": hi,
                        "kept?": "passes (CI > 0)" if ok else "no proven gain"})
        rows.append(row)
    chosen = passing[0] if passing else "none"
    return chosen, pd.DataFrame(rows).set_index("method"), oof


# --------------------------------------------------------------------------
# 6. Uncertainty
# --------------------------------------------------------------------------

def bootstrap_metrics(y: np.ndarray, preds: Dict[str, np.ndarray], n_boot: int = 1000,
                      seed: int = 0) -> pd.DataFrame:
    """Percentile 95% CIs for AUROC, AUPRC, Brier and BSS of several models,
    resampling the SAME patients for every model (paired)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    n = len(y)
    rows = []
    point = {m: metrics_binary(y, p) for m, p in preds.items()}
    boots = {m: [] for m in preds}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for m, p in preds.items():
            boots[m].append(metrics_binary(y[idx], np.asarray(p)[idx]))
    for m in preds:
        b = pd.DataFrame(boots[m])
        for k in ["AUROC", "AUPRC", "Brier", "BSS"]:
            lo, hi = np.percentile(b[k], [2.5, 97.5])
            rows.append({"model": m, "metric": k, "estimate": point[m][k],
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def paired_bootstrap_diff(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                          n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Difference A - B in AUROC, AUPRC and Brier on the same resampled patients.
    An interval that crosses zero is not a win."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    n = len(y)
    fns = {"AUROC": roc_auc_score, "AUPRC": average_precision_score,
           "Brier": brier_score_loss}
    diffs = {k: [] for k in fns}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for k, f in fns.items():
            diffs[k].append(f(y[idx], p_a[idx]) - f(y[idx], p_b[idx]))
    rows = []
    for k, f in fns.items():
        lo, hi = np.percentile(diffs[k], [2.5, 97.5])
        rows.append({"metric": k, "diff_A_minus_B": f(y, p_a) - f(y, p_b),
                     "ci_low": lo, "ci_high": hi,
                     "crosses_zero": bool(lo <= 0 <= hi)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 7. Decision analysis
# --------------------------------------------------------------------------

def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: Sequence[float]) -> pd.DataFrame:
    """Net benefit of model, treat-all and treat-none across thresholds."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n = len(y)
    prev = y.mean()
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = np.sum(flag & (y == 1))
        fp = np.sum(flag & (y == 0))
        w = t / (1 - t)
        rows.append({"threshold": t,
                     "nb_model": tp / n - fp / n * w,
                     "nb_all": prev - (1 - prev) * w,
                     "nb_none": 0.0})
    return pd.DataFrame(rows)


def workload_table(y: np.ndarray, p: np.ndarray, thresholds: Sequence[float],
                   per: int = 100) -> pd.DataFrame:
    """Alerts, events found and events missed per `per` patients at each threshold."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n = len(y)
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = int(np.sum(flag & (y == 1)))
        fp = int(np.sum(flag & (y == 0)))
        fn = int(np.sum(~flag & (y == 1)))
        rows.append({"threshold": t,
                     f"alerts_per_{per}": per * flag.mean(),
                     f"deaths_found_per_{per}": per * tp / n,
                     f"deaths_missed_per_{per}": per * fn / n,
                     "sensitivity": tp / max(tp + fn, 1),
                     "PPV": tp / max(tp + fp, 1),
                     "alerts_per_death_found": (tp + fp) / max(tp, 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 8. Subgroups
# --------------------------------------------------------------------------

def subgroup_table(df: pd.DataFrame, group_col: str, y: np.ndarray, p: np.ndarray,
                   threshold: float, min_events: int = 10) -> pd.DataFrame:
    """Per-subgroup n, events, observed vs mean predicted risk, AUROC and
    sensitivity at the threshold. Groups with < min_events events are flagged
    'too small to judge', never 'fair'."""
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    rows = []
    for g, idx in df.groupby(group_col, observed=True).indices.items():
        yy, pp = y[idx], p[idx]
        ev = int(yy.sum())
        auc = roc_auc_score(yy, pp) if 0 < ev < len(yy) else np.nan
        flag = pp >= threshold
        sens = (flag & (yy == 1)).sum() / ev if ev else np.nan
        rows.append({"variable": group_col, "subgroup": str(g), "n": len(idx),
                     "events": ev, "observed_risk": yy.mean(),
                     "mean_predicted_risk": pp.mean(),
                     "O_minus_E": yy.mean() - pp.mean(),
                     "AUROC": auc, "sensitivity": sens,
                     "alerts_per_100": 100 * flag.mean(),
                     "flag": "too small to judge (<10 events)" if ev < min_events else ""})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 9. Plotting
# --------------------------------------------------------------------------

def plot_reliability(ax, tables: Dict[str, pd.DataFrame], title: str = ""):
    """Reliability diagram from reliability_table outputs (one per model)."""
    lim = max(max(t["mean_pred"].max(), t["obs_hi"].max()) for t in tables.values())
    lim = min(1.0, lim * 1.05)
    ax.plot([0, lim], [0, lim], ls="--", c="grey", lw=1, label="Perfect calibration")
    for name, t in tables.items():
        ax.errorbar(t["mean_pred"], t["obs_rate"],
                    yerr=[t["obs_rate"] - t["obs_lo"], t["obs_hi"] - t["obs_rate"]],
                    marker="o", ms=4, capsize=2, lw=1.2, label=name)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Mean predicted risk (decile bin)")
    ax.set_ylabel("Observed in-hospital death rate (95% CI)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return ax


def plot_decision_curve(ax, curves: Dict[str, pd.DataFrame], agreed: Optional[float] = None,
                        title: str = ""):
    first = next(iter(curves.values()))
    ax.plot(first["threshold"], first["nb_all"], c="grey", lw=1, label="Treat all")
    ax.axhline(0, c="black", lw=1, label="Treat none")
    for name, c in curves.items():
        ax.plot(c["threshold"], c["nb_model"], lw=1.6, label=name)
    if agreed is not None:
        ax.axvline(agreed, ls=":", c="red", label=f"Threshold {agreed:.2f}")
    top = max(c["nb_model"].max() for c in curves.values())
    ax.set_ylim(-0.02, top * 1.15)
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return ax


# --------------------------------------------------------------------------
# 10. Final deployable model
# --------------------------------------------------------------------------

class FinalRiskModel:
    """Bundles the fitted sklearn pipeline, the optional recalibrator learned on
    validation data, the agreed threshold and the expected input columns."""

    def __init__(self, pipeline, recalibrator, threshold: float, features: List[str],
                 horizon_days: int, metadata: Optional[dict] = None):
        self.pipeline = pipeline
        self.recalibrator = recalibrator
        self.threshold = threshold
        self.features = list(features)
        self.horizon_days = horizon_days
        self.metadata = metadata or {}

    def predict_risk(self, X: pd.DataFrame) -> np.ndarray:
        p = self.pipeline.predict_proba(X[self.features])[:, 1]
        return self.recalibrator.transform(p) if self.recalibrator is not None else p

    def predict_alert(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_risk(X) >= self.threshold).astype(int)


# --------------------------------------------------------------------------
# 11. Model card (generated from the notebook's own results)
# --------------------------------------------------------------------------

def _ci(est, lo, hi, nd=3, pct=False):
    if pct:
        return f"{100 * est:.{nd}f} % ({100 * lo:.{nd}f}-{100 * hi:.{nd}f})"
    return f"{est:.{nd}f} ({lo:.{nd}f}-{hi:.{nd}f})"


def render_model_card(c: dict) -> str:
    """Fill the course model-card template with numbers computed in the notebook.
    `c` is a dict built in Step 15; every number below comes from it."""
    H = f"{c['horizon']}d"
    m = c["master"]
    fin = [x for x in m.model.unique() if str(x).startswith("FINAL")][0]

    def row(model, metric, h=H, nd=3):
        r = m[(m.horizon == h) & (m.model == model) & (m.metric == metric)].iloc[0]
        return _ci(r.estimate, r.ci_low, r.ci_high, nd)

    prev = c["test_events"] / c["test_n"]
    wl = c["workload"]
    w = lambda k, nd=1: f"{wl.loc[k, 'estimate']:.{nd}f} ({wl.loc[k, 'ci_low']:.{nd}f}-{wl.loc[k, 'ci_high']:.{nd}f})"
    cal = c["cal"]
    st = c["sub_test"].copy()
    gaps = st[(st.events >= 10) & (st.sensitivity < c["overall_sens"] - 0.15)]
    gap_txt = "; ".join(f"{r.variable} = {r.subgroup}: sensitivity {100 * r.sensitivity:.0f} % "
                        f"({int(r.events)} deaths, n = {int(r.n)})" for r in gaps.itertuples()) or "none"
    small = st[st.events < 10]
    small_txt = ", ".join(f"{r.variable} = {r.subgroup} ({int(r.events)} deaths)" for r in small.itertuples()) or "none"
    sub_rows = "\n".join(
        f"| {r.variable}: {r.subgroup} | {int(r.n)} | {int(r.events)} | {100 * r.observed_risk:.1f} % vs "
        f"{100 * r.mean_predicted_risk:.1f} % | "
        f"{'' if pd.isna(r.AUROC) else f'{r.AUROC:.2f}'} / {'' if pd.isna(r.sensitivity) else f'{100 * r.sensitivity:.0f} %'} "
        f"| {r.flag or ''} |" for r in st.itertuples())
    fl = c["flow"]
    flow_txt = (f"{int(fl.remaining.iloc[0]):,} patients in the source file; " +
                "; ".join(f"{r.step.split(' (')[0].lower()}: {int(r.excluded):,} excluded" for r in fl.itertuples() if r.excluded > 0) +
                f" -> **{int(fl.remaining.iloc[-1]):,} patients** in the analysis cohort")
    sp = c["split"]
    bt = c["bench_test"]
    bench_txt = "; ".join(f"{r.benchmark} AUROC {r._4:.3f} vs final model {r._5:.3f} "
                          f"(difference {r._6:+.3f}, 95 % CI {r.ci_low:+.3f} to {r.ci_high:+.3f}, n = {r.patients})"
                          for r in bt.itertuples())
    v = c["versions"]
    recal = "not recalibrated (no recalibration method gave a proven improvement, Step 11)" if c["recal"] == "none" \
        else f"recalibrated on validation with the '{c['recal']}' method (Step 11)"
    thr_reason = ("the agreed harm-based threshold fitted within capacity" if abs(c["threshold"] - c["agreed"]) < 1e-9 else
                  f"the agreed {c['agreed']:.2f} produced more alerts than the capacity of {c['capacity']} per 100 on "
                  f"validation, so it was raised to the capacity limit by the rule agreed in Step 1")

    return f"""# Model card: {c['horizon']}-day in-hospital death risk on day 3, palliative-care screening (SUPPORT2)

A light model card focused on Responsible AI, written for a clinician with five minutes. **Generated automatically by the notebook (Step 15)**, so every number matches the analysis. CI = 95 % bootstrap confidence interval (1,000 resamples); n = patients.

| Field | Value |
|---|---|
| Version and date | v1.0, {c['date']} |
| Authors and contact | Karim, Yacine, Yassin, Khaled and Mariana (AI4HC group, IE University); contact via https://github.com/marianaserranoc/ai4hc-support2-survival |
| Notebook and saved model | `AI4HC_SUPPORT2_survival.ipynb`; `artifacts/final_model.joblib` (sha256 `{c['model_sha'][:16]}…`) |
| Data and split fingerprints | data sha256 `{c['data_sha'][:16]}…` (Step 3); split manifest sha256 `{c['split_sha'][:16]}…` (Step 5) |
| Software | Python {v['python']}, scikit-learn {v['scikit-learn']}, lifelines {v['lifelines']}, scikit-survival {v['scikit-survival']} |

## 1. Model details (Transparency)

- **Model type and inputs:** {c['final_model'].lower()} (settings {c['best_params']}, tuned by 5-fold cross-validation on training patients) on {c['n_features']} variables available on day 3: age, sex, diagnosis group, cancer status, comorbidities, diabetes, dementia, days in hospital before study entry, APACHE III acute physiology score, coma score, vital signs, blood gases, laboratory values, urine output and two daily-function scores. Missing values are filled with the training median plus a "was missing" flag, inside the pipeline. {recal[0].upper() + recal[1:]}
- **Outcome and horizon:** death in hospital within {c['horizon']} days of study entry (prediction made on day 3)
- **Time origin and what ends follow-up:** study entry. Discharge alive is a **competing event**: a patient discharged before day {c['horizon']} is a known "no". Every stay ends in death or discharge, so there is no censoring
- **Reference model:** two cause-specific Cox models combined into a cumulative incidence (plus a Fine-Gray model), used to explain risk factors over time

*Notebook source: Steps 2, 5, 7, 8 and 10*

## 2. Intended use (Usefulness)

- **Decision supported and action triggered:** on day 3, an alert asks the palliative-care team to see the patient within 48 hours for a goals-of-care conversation. It **never** limits or withdraws treatment
- **Intended users and setting:** palliative-care consult team and attending physicians caring for seriously ill adults in acute hospitals, after local validation
- **Out-of-scope uses:** withholding or rationing treatment, ICU triage, DNR decisions, insurance decisions; patients under 18 or in the first 3 days of a stay; conditions outside the nine SUPPORT disease groups; death *after* discharge; any hospital without local validation and recalibration; using the score as the **only** route to palliative care for the groups listed in Section 5
- **Human oversight:** the palliative-care clinician reviews every alert and decides whether and how to approach the patient and family; any clinician can dismiss an alert or refer a patient who was not flagged; patients and families can decline

*Notebook source: Step 1*

## 3. Data (Security and privacy, Transparency)

- **Source:** SUPPORT2, 9,105 seriously ill adults, 5 US teaching hospitals, 1989-1994. Public and de-identified (UCI Machine Learning Repository id 880; Vanderbilt Department of Biostatistics)
- **Cohort:** {flow_txt}
- **Split (60/20/20, one row per patient, stratified):** train {int(sp.loc['train', 'n'])}, validation {int(sp.loc['validation', 'n'])}, test {int(sp.loc['test', 'n'])}. Test: {c['test_events']} deaths in hospital by day {c['horizon']} ({100 * prev:.1f} %)
- **Known gaps:** heavy, informative missingness (patient-reported daily function 62 %, urine 53 %, glucose 49 %); few Hispanic, Asian and "other" patients; data are 30+ years old; the outcome is death *in hospital*, so patients discharged to die at home or in hospice count as "no"

*Notebook source: Steps 3, 4 and 5*

## 4. Performance on the test set (opened once) (Usefulness)

| Metric ({c['horizon']} days, n = {c['test_n']}, {c['test_events']} deaths) | Final model, value (95 % CI) | Reference |
|---|---|---|
| AUROC (ranking) | {row(fin, 'AUROC')} | APACHE III alone {row('APACHE III only', 'AUROC')}; Cox CIF {row('Cox (CIF)', 'AUROC')} |
| AUPRC | {row(fin, 'AUPRC')} | prevalence {prev:.3f} |
| Brier score / Brier skill score | {row(fin, 'Brier')} / {row(fin, 'BSS')} | average-risk baseline (skill 0) |
| Calibration | mean predicted {100 * cal['mean predicted']:.1f} % vs observed {100 * cal['observed']:.1f} %; slope {cal['slope']:.2f}; ECE {cal['ECE']:.3f} | perfect: slope 1, ECE 0 |
| Cox model C-index (whole stay) | {c['cox_c']:.3f} | |
| Versus human and published judgement | {bench_txt} | ranking only; benchmarks estimate 2-month survival |

*Notebook source: Steps 10, 11 and 14*

## 5. Fairness and subgroups (Fairness)

Test set, at the locked threshold. Observed vs predicted risk; AUROC / sensitivity (share of deaths flagged). Groups with fewer than 10 deaths are **too small to judge**, never "fair".

| Subgroup | n | Deaths | Observed vs predicted | AUROC / sensitivity | Flag |
|---|---|---|---|---|---|
{sub_rows}

- **Clear gaps (sensitivity more than 15 points below the overall {100 * c['overall_sens']:.0f} %, at least 10 deaths):** {gap_txt}. Their deaths are rarer and look less abnormal on day 3, so few cross a single threshold. **Mitigation:** keep criteria-based palliative referral for these groups alongside the alert, and track sensitivity by diagnosis group
- **Too small to judge:** {small_txt}

*Notebook source: Steps 13 and 14*

## 6. Decision threshold and workload (Safety)

- **Threshold {c['threshold']:.3f}**, locked before the test set: {thr_reason}. The agreed trade-off is about 3 conversations with patients who survive for every 1 with a patient who dies
- **Per 100 patients on day 3 (test):** {w('alerts_per_100')} alerts; {w('deaths_found_per_100')} deaths flagged; {w('deaths_missed_per_100')} deaths missed; sensitivity {100 * wl.loc['sensitivity', 'estimate']:.0f} %; {100 * wl.loc['PPV', 'estimate']:.0f} % of alerts are patients who die
- **Net benefit:** {wl.loc['net benefit (model)', 'estimate']:.3f} for the model versus {wl.loc['net benefit (refer everyone)', 'estimate']:.3f} for referring everyone and 0 for referring no one

*Notebook source: Steps 12 and 14*

## 7. Limitations and risks (Safety, Transparency)

- **Shortcut:** "patient-reported daily function is missing" is one of the strongest inputs. It means the patient could not be interviewed (too sick), not a biological effect. A hospital that records function differently could shift the model. Replace it with an explicit item such as "able to communicate" before deployment
- **Associations, not causes:** no input should be read as something to change; e.g. diabetes appears protective only because of who was enrolled
- **Harms and mitigation:** missed deaths (keep other referral routes); unnecessary, possibly distressing conversations (frame alerts as offers to talk); alert fatigue (threshold tied to capacity); self-fulfilling prophecy if a score leads to less treatment (the alert never limits care); unequal coverage (Section 5)
- **Old data from one country:** care and palliative practice have changed since 1994

*Notebook source: Steps 6, 7, 9 and 14*

## 8. Monitoring and maintenance (Safety)

- **Track monthly:** in-hospital death rate, case mix (diagnosis, age, APACHE III), share of missing daily-function interviews, calibration-in-the-large, alerts per 100, and sensitivity by diagnosis group, sex, age band and race
- **Triggers:** recalibrate if observed and mean predicted risk differ by more than 3 percentage points, or alerts exceed capacity, for 2 consecutive months; retrain if AUROC on recent data falls below 0.80 or practice changes (e.g. a new palliative pathway). The palliative-care clinical lead and the hospital AI governance group decide
- **Next validation step:** temporal or external validation and recalibration on recent local data, then a silent (shadow-mode) pilot before any live use

*Notebook source: Step 14*

---
Based on Mitchell et al. (2019) Model Cards for Model Reporting, Sendak et al. (2020) Model Facts labels and the CHAI Applied Model Card (2024 draft), as adapted for the AI4HC group assignment.
"""

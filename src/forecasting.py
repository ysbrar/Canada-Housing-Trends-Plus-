"""
forecasting.py — Time-series forecasting for the Canada Housing Trends dashboard.

Models available
────────────────
1. SARIMA  — Auto-selects (p,d,q)(P,D,Q,12) order by AIC from a candidate grid.
             Falls back to (1,1,1) if fitting fails.

2. ETS     — Holt-Winters Exponential Smoothing (additive trend + additive/
             multiplicative seasonality). Auto-selects best variant by AIC.

Both return a 12-month forecast with 95 % confidence/prediction intervals.
A `compare_models` helper runs both and returns the one with lower hold-out RMSE.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# ── SARIMA ─────────────────────────────────────────────────────────────────────

# Candidate (p, d, q) non-seasonal orders tested during auto-selection
_SARIMA_CANDIDATES = [
    (1, 1, 1),
    (0, 1, 1),
    (1, 1, 0),
    (2, 1, 1),
    (1, 1, 2),
    (0, 1, 2),
    (2, 1, 0),
]


def _fit_one_sarima(
    series: pd.Series,
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int],
) -> Optional[object]:
    try:
        m = SARIMAX(
            series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return m.fit(disp=False, maxiter=200)
    except Exception:
        return None


def fit_sarima(
    series: pd.Series,
    steps: int = 12,
    auto_order: bool = True,
) -> Tuple[object, pd.DataFrame, Dict]:
    """
    Fit a SARIMA model on *series* and return a *steps*-step forecast.

    Parameters
    ----------
    series     : monthly pd.Series with DatetimeIndex (MS frequency preferred)
    steps      : forecast horizon in months (default 12)
    auto_order : if True, scan candidate orders and pick the one with lowest AIC

    Returns
    -------
    result   : fitted SARIMAXResults object
    fc_df    : DataFrame with columns [date, forecast, lower, upper]
    meta     : dict with keys  order, seasonal_order, aic, model_name
    """
    s = _prep_series(series)
    use_seasonal = len(s) >= 36

    best_result = None
    best_aic    = np.inf
    best_order  = (1, 1, 1)
    best_seas   = (1, 1, 1, 12) if use_seasonal else (0, 0, 0, 0)

    if auto_order:
        for order in _SARIMA_CANDIDATES:
            seas = (1, 1, 1, 12) if use_seasonal else (0, 0, 0, 0)
            r = _fit_one_sarima(s, order, seas)
            if r is not None and r.aic < best_aic:
                best_aic    = r.aic
                best_result = r
                best_order  = order
                best_seas   = seas
    else:
        best_order  = (1, 1, 1)
        best_seas   = (1, 1, 1, 12) if use_seasonal else (0, 0, 0, 0)
        best_result = _fit_one_sarima(s, best_order, best_seas)

    # Hard fallback: try bare (1,1,1) if everything failed
    if best_result is None:
        best_order  = (1, 1, 1)
        best_seas   = (0, 0, 0, 0)
        best_result = _fit_one_sarima(s, best_order, best_seas)
        if best_result is None:
            raise RuntimeError("SARIMA fitting failed for all candidate orders.")
        best_aic = best_result.aic

    fc_df = _sarima_forecast_df(best_result, s, steps)
    meta  = {
        "model_name":     "SARIMA",
        "order":          best_order,
        "seasonal_order": best_seas,
        "aic":            round(best_aic, 2),
    }
    return best_result, fc_df, meta


def _sarima_forecast_df(result, series: pd.Series, steps: int) -> pd.DataFrame:
    fc  = result.get_forecast(steps=steps)
    idx = pd.date_range(
        series.index.max() + pd.offsets.MonthBegin(1),
        periods=steps,
        freq="MS",
    )
    ci  = fc.conf_int()
    return pd.DataFrame(
        {
            "date":     idx,
            "forecast": fc.predicted_mean.values,
            "lower":    ci.iloc[:, 0].values,
            "upper":    ci.iloc[:, 1].values,
        }
    )


# ── Holt-Winters ETS ───────────────────────────────────────────────────────────

def fit_ets(
    series: pd.Series,
    steps: int = 12,
) -> Tuple[object, pd.DataFrame, Dict]:
    """
    Fit a Holt-Winters Exponential Smoothing model.

    Tries additive and (where appropriate) multiplicative seasonality,
    picks the variant with lower AIC.

    Returns
    -------
    result : fitted ETSResults / HoltWintersResults
    fc_df  : DataFrame with [date, forecast, lower, upper]
    meta   : dict with model details
    """
    s = _prep_series(series)

    candidates = []
    for trend in ("add",):                           # multiplicative trend unstable for monthly NHPI
        for seasonal in ("add", "mul"):
            try:
                m = ExponentialSmoothing(
                    s,
                    trend=trend,
                    seasonal=seasonal,
                    seasonal_periods=12,
                    initialization_method="estimated",
                )
                r = m.fit(optimized=True, remove_bias=True)
                candidates.append((r.aic, seasonal, r))
            except Exception:
                continue

    if not candidates:
        # Ultimate fallback: no seasonality
        m = ExponentialSmoothing(s, trend="add", initialization_method="estimated")
        r = m.fit(optimized=True)
        candidates.append((r.aic, "none", r))

    _, best_seasonal, best_result = min(candidates, key=lambda x: x[0])

    fc_mean = best_result.forecast(steps)
    idx     = pd.date_range(
        s.index.max() + pd.offsets.MonthBegin(1),
        periods=steps,
        freq="MS",
    )

    # Approximate 95 % prediction interval using residual std
    resid_std = float(np.std(best_result.resid))
    z95       = 1.96
    fc_df     = pd.DataFrame(
        {
            "date":     idx,
            "forecast": fc_mean.values,
            "lower":    fc_mean.values - z95 * resid_std,
            "upper":    fc_mean.values + z95 * resid_std,
        }
    )
    meta = {
        "model_name": "Holt-Winters ETS",
        "seasonal":   best_seasonal,
        "aic":        round(best_result.aic, 2),
    }
    return best_result, fc_df, meta


# ── Back-test / model comparison ───────────────────────────────────────────────

def compare_models(
    series: pd.Series,
    holdout_months: int = 12,
    steps: int = 12,
) -> Dict:
    """
    Fit both SARIMA and ETS on the training portion (excluding *holdout_months*),
    evaluate RMSE on the held-out period, then fit final models on the full series.

    Returns a dict:
      best_model  : "SARIMA" | "Holt-Winters ETS"
      sarima_rmse : float
      ets_rmse    : float
      sarima_fc   : forecast DataFrame (full-series fit)
      ets_fc      : forecast DataFrame (full-series fit)
      sarima_meta : meta dict
      ets_meta    : meta dict
    """
    s = _prep_series(series)

    if len(s) <= holdout_months + 12:
        # Not enough data to back-test; just fit on full series
        _, sarima_fc, sarima_meta = fit_sarima(s, steps=steps)
        _, ets_fc,    ets_meta    = fit_ets(s,    steps=steps)
        return {
            "best_model":  "SARIMA",
            "sarima_rmse": np.nan,
            "ets_rmse":    np.nan,
            "sarima_fc":   sarima_fc,
            "ets_fc":      ets_fc,
            "sarima_meta": sarima_meta,
            "ets_meta":    ets_meta,
        }

    train = s.iloc[:-holdout_months]
    test  = s.iloc[-holdout_months:]

    # --- SARIMA holdout ---
    sarima_rmse = np.nan
    try:
        _, sarima_hold_fc, _ = fit_sarima(train, steps=holdout_months)
        sarima_rmse = float(
            np.sqrt(np.mean((test.values - sarima_hold_fc["forecast"].values) ** 2))
        )
    except Exception:
        pass

    # --- ETS holdout ---
    ets_rmse = np.nan
    try:
        _, ets_hold_fc, _ = fit_ets(train, steps=holdout_months)
        ets_rmse = float(
            np.sqrt(np.mean((test.values - ets_hold_fc["forecast"].values) ** 2))
        )
    except Exception:
        pass

    best_model = "SARIMA"
    if not np.isnan(ets_rmse) and not np.isnan(sarima_rmse):
        best_model = "SARIMA" if sarima_rmse <= ets_rmse else "Holt-Winters ETS"
    elif np.isnan(sarima_rmse):
        best_model = "Holt-Winters ETS"

    # Final models on full series
    _, sarima_fc, sarima_meta = fit_sarima(s, steps=steps)
    _, ets_fc,    ets_meta    = fit_ets(s,    steps=steps)

    sarima_meta["holdout_rmse"] = round(sarima_rmse, 4) if not np.isnan(sarima_rmse) else "N/A"
    ets_meta["holdout_rmse"]    = round(ets_rmse, 4)    if not np.isnan(ets_rmse)    else "N/A"

    return {
        "best_model":  best_model,
        "sarima_rmse": sarima_rmse,
        "ets_rmse":    ets_rmse,
        "sarima_fc":   sarima_fc,
        "ets_fc":      ets_fc,
        "sarima_meta": sarima_meta,
        "ets_meta":    ets_meta,
    }


# ── Utility ────────────────────────────────────────────────────────────────────

def _prep_series(series: pd.Series) -> pd.Series:
    """Drop NaNs, ensure monthly start frequency, pad short series."""
    s = series.dropna().sort_index()
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index)

    # Regularise to monthly start frequency
    s = s.resample("MS").mean()

    if len(s) < 12:
        s = s.reindex(
            pd.date_range(s.index.min(), periods=12, freq="MS"), method="ffill"
        )
    return s


# ── Convenience wrapper (kept for backward-compat with original app.py) ────────

def fit_arima(series: pd.Series, seasonal: bool = True) -> Tuple[object, pd.DataFrame]:
    """Legacy wrapper — returns (result, fc_df) like the original forecasting.py."""
    _, fc_df, _ = fit_sarima(series, steps=12, auto_order=True)
    return None, fc_df

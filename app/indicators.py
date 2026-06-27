"""Precise technical-indicator computation.

Primary implementation uses ``pandas-ta`` (vectorised, well-tested formulas).
Every indicator is wrapped so that, if pandas-ta is unavailable or changes its
return shape, a mathematically-equivalent manual fallback keeps the pipeline
running. All functions take an OHLCV DataFrame with columns:
``Open, High, Low, Close, Volume``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:  # pandas-ta is the preferred engine
    import pandas_ta as ta  # type: ignore
    _HAS_TA = True
except Exception:  # pragma: no cover - fallback path
    ta = None
    _HAS_TA = False


# ── Building blocks ───────────────────────────────────────────────────
def _ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def vwap(df: pd.DataFrame) -> pd.Series:
    """Rolling Volume-Weighted Average Price (typical price weighted)."""
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    cum_vol = df["Volume"].cumsum().replace(0, np.nan)
    return (typical * df["Volume"]).cumsum() / cum_vol


def rsi(df: pd.DataFrame, length: int = 14) -> pd.Series:
    if _HAS_TA:
        out = ta.rsi(df["Close"], length=length)
        if out is not None:
            return out
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Return MACD line, signal line and histogram (divergence)."""
    if _HAS_TA:
        out = ta.macd(df["Close"], fast=fast, slow=slow, signal=signal)
        if out is not None and out.shape[1] >= 3:
            out.columns = ["macd", "histogram", "signal"]
            return out[["macd", "signal", "histogram"]]
    macd_line = _ema(df["Close"], fast) - _ema(df["Close"], slow)
    signal_line = _ema(macd_line, signal)
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "signal": signal_line, "histogram": hist})


def bollinger(df: pd.DataFrame, length: int = 20, std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands plus %B and bandwidth (for squeeze/expansion)."""
    mid = df["Close"].rolling(length).mean()
    dev = df["Close"].rolling(length).std(ddof=0)
    upper, lower = mid + std * dev, mid - std * dev
    width = (upper - lower) / mid.replace(0, np.nan)
    pct_b = (df["Close"] - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {"bb_upper": upper, "bb_mid": mid, "bb_lower": lower,
         "bb_width": width, "bb_pct_b": pct_b}
    )


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Average True Range (Wilder)."""
    if _HAS_TA:
        out = ta.atr(df["High"], df["Low"], df["Close"], length=length)
        if out is not None:
            return out
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - prev_close).abs(),
         (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / length, adjust=False).mean()


def keltner(df: pd.DataFrame, length: int = 20, mult: float = 2.0) -> pd.DataFrame:
    """Keltner Channels — ATR-scaled envelope around an EMA."""
    mid = _ema(df["Close"], length)
    rng = atr(df, length)
    return pd.DataFrame(
        {"kc_upper": mid + mult * rng, "kc_mid": mid, "kc_lower": mid - mult * rng}
    )


def stochastic(df: pd.DataFrame, k: int = 14, d: int = 3, smooth_k: int = 3) -> pd.DataFrame:
    """Slow Stochastic Oscillator (%K, %D)."""
    low_k = df["Low"].rolling(k).min()
    high_k = df["High"].rolling(k).max()
    fast_k = 100 * (df["Close"] - low_k) / (high_k - low_k).replace(0, np.nan)
    slow_k = fast_k.rolling(smooth_k).mean()
    slow_d = slow_k.rolling(d).mean()
    return pd.DataFrame({"stoch_k": slow_k, "stoch_d": slow_d})


def ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    """Ichimoku Cloud components (tenkan, kijun, spans A/B)."""
    high, low = df["High"], df["Low"]
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2)
    span_b = (high.rolling(52).max() + low.rolling(52).min()) / 2
    return pd.DataFrame(
        {"tenkan": tenkan, "kijun": kijun, "span_a": span_a, "span_b": span_b}
    )


def volume_profile(df: pd.DataFrame, lookback: int = 20) -> dict:
    """Up/down volume split — a proxy for net buying vs selling pressure."""
    window = df.tail(lookback)
    direction = np.sign(window["Close"].diff().fillna(0.0))
    buy_vol = float(window["Volume"][direction > 0].sum())
    sell_vol = float(window["Volume"][direction < 0].sum())
    total = buy_vol + sell_vol
    pressure = (buy_vol - sell_vol) / total if total else 0.0
    return {"buy_volume": buy_vol, "sell_volume": sell_vol, "buy_pressure": pressure}

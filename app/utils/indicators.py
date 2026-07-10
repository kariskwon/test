"""Native pandas/numpy technical-indicator library.

`pandas-ta` is used opportunistically (see `try_pandas_ta`) when installed,
but every indicator required by TechIndicator_ExpertAgent is also
implemented natively here so the service has zero hard dependency on a
package that, at the time of writing, only ships wheels for Python>=3.12.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import pandas_ta as pta  # type: ignore

    HAS_PANDAS_TA = True
except Exception:  # pragma: no cover - optional dependency
    pta = None
    HAS_PANDAS_TA = False


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    if HAS_PANDAS_TA:
        try:
            out = pta.rsi(close, length=length)
            if out is not None:
                return out
        except Exception:
            pass
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    if HAS_PANDAS_TA:
        try:
            out = pta.macd(close, fast=fast, slow=slow, signal=signal)
            if out is not None:
                out.columns = ["macd", "macd_hist", "macd_signal"]
                return out
        except Exception:
            pass
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "macd_hist": hist, "macd_signal": signal_line})


def detect_bullish_divergence(close: pd.Series, rsi_series: pd.Series, lookback: int = 20) -> bool:
    """Classic RSI 강세 다이버전스: 가격 저점 하락 + RSI 저점 상승."""
    window_close = close.tail(lookback)
    window_rsi = rsi_series.tail(lookback)
    if len(window_close) < 5:
        return False
    mid = len(window_close) // 2
    price_first_min = window_close.iloc[:mid].min()
    price_second_min = window_close.iloc[mid:].min()
    rsi_first_min = window_rsi.iloc[:mid].min()
    rsi_second_min = window_rsi.iloc[mid:].min()
    return bool(price_second_min < price_first_min and rsi_second_min > rsi_first_min)


def bollinger_bands(close: pd.Series, length: int = 20, std_mult: float = 2.0) -> pd.DataFrame:
    mid = close.rolling(length).mean()
    std = close.rolling(length).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    bandwidth = (upper - lower) / mid.replace(0, np.nan)
    percent_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_bandwidth": bandwidth, "bb_percent_b": percent_b}
    )


def is_squeeze(bandwidth: pd.Series, lookback: int = 120, quantile: float = 0.2) -> bool:
    """밴드폭이 최근 구간 하위 분위(디폴트 20%) 이하로 축소되면 스퀴즈로 판단."""
    series = bandwidth.dropna().tail(lookback)
    if len(series) < 20:
        return False
    threshold = series.quantile(quantile)
    return bool(series.iloc[-1] <= threshold)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    ranges = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    if HAS_PANDAS_TA:
        try:
            out = pta.atr(high, low, close, length=length)
            if out is not None:
                return out
        except Exception:
            pass
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()


def keltner_channel(
    high: pd.Series, low: pd.Series, close: pd.Series, length: int = 20, atr_length: int = 10, mult: float = 1.5
) -> pd.DataFrame:
    mid = close.ewm(span=length, adjust=False).mean()
    atr_series = atr(high, low, close, length=atr_length)
    upper = mid + mult * atr_series
    lower = mid - mult * atr_series
    return pd.DataFrame({"kc_mid": mid, "kc_upper": upper, "kc_lower": lower})


def ichimoku(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.DataFrame:
    """일목균형표: 전환선(9), 기준선(26), 선행스팬 A/B(26 선행), 후행스팬(26 후행)."""
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    chikou = close.shift(-26)
    return pd.DataFrame(
        {
            "tenkan": tenkan,
            "kijun": kijun,
            "senkou_a": senkou_a,
            "senkou_b": senkou_b,
            "chikou": chikou,
        }
    )


def ichimoku_signals(ichi: pd.DataFrame, close: pd.Series) -> dict:
    """전환선-기준선 골든크로스 및 (근사) 후행스팬의 구름대 상향 돌파 여부."""
    valid = ichi.dropna(subset=["tenkan", "kijun"])
    golden_cross = False
    if len(valid) >= 2:
        prev_diff = valid["tenkan"].iloc[-2] - valid["kijun"].iloc[-2]
        curr_diff = valid["tenkan"].iloc[-1] - valid["kijun"].iloc[-1]
        golden_cross = bool(prev_diff <= 0 and curr_diff > 0)

    # Chikou span is plotted 26 periods in the past vs. price; since our
    # frame is not shifted for display we approximate "chikou above cloud"
    # by comparing current price against the cloud computed 26 periods ago.
    cloud_top = np.maximum(ichi["senkou_a"], ichi["senkou_b"])
    cloud_lookback = cloud_top.shift(26)  # cloud value as it was formed for "today - 26"
    cloud_breakout = False
    if len(close) > 26 and not cloud_lookback.dropna().empty:
        recent_cloud = cloud_lookback.iloc[-26:].dropna()
        if not recent_cloud.empty:
            idx = recent_cloud.index[-1]
            if not pd.isna(close.loc[idx]) and not pd.isna(cloud_lookback.loc[idx]):
                cloud_breakout = bool(close.loc[idx] > cloud_lookback.loc[idx])
    return {"golden_cross": golden_cross, "cloud_breakout": cloud_breakout}

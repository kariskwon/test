import numpy as np
import pandas as pd

from app.utils import indicators as ind


def _sample_ohlc(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    shocks = rng.normal(0.001, 0.02, size=n)
    close = 50000 * np.exp(np.cumsum(shocks))
    high = close * (1 + np.abs(rng.normal(0.005, 0.003, size=n)))
    low = close * (1 - np.abs(rng.normal(0.005, 0.003, size=n)))
    return pd.DataFrame({"close": close, "high": high, "low": low})


def test_rsi_bounded_0_100():
    df = _sample_ohlc()
    r = ind.rsi(df["close"])
    assert r.dropna().between(0, 100).all()


def test_macd_hist_is_macd_minus_signal():
    df = _sample_ohlc()
    m = ind.macd(df["close"])
    diff = (m["macd"] - m["macd_signal"] - m["macd_hist"]).dropna()
    assert np.allclose(diff, 0, atol=1e-6)


def test_bollinger_upper_above_lower():
    df = _sample_ohlc()
    bb = ind.bollinger_bands(df["close"])
    valid = bb.dropna()
    assert (valid["bb_upper"] >= valid["bb_lower"]).all()


def test_atr_non_negative():
    df = _sample_ohlc()
    a = ind.atr(df["high"], df["low"], df["close"])
    assert (a.dropna() >= 0).all()


def test_keltner_mid_between_bands():
    df = _sample_ohlc()
    kc = ind.keltner_channel(df["high"], df["low"], df["close"])
    valid = kc.dropna()
    assert (valid["kc_upper"] >= valid["kc_mid"]).all()
    assert (valid["kc_mid"] >= valid["kc_lower"]).all()


def test_ichimoku_signals_return_booleans():
    df = _sample_ohlc()
    ichi = ind.ichimoku(df["high"], df["low"], df["close"])
    sig = ind.ichimoku_signals(ichi, df["close"])
    assert isinstance(sig["golden_cross"], bool)
    assert isinstance(sig["cloud_breakout"], bool)

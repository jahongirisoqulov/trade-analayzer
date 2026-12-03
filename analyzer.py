"""Bozor ma'lumotlarini olish, texnik indikatorlarni hisoblash va savdo tahlili moduli."""

from __future__ import annotations

import hashlib
import html
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

import config
from config import AssetConfig, TimeframeConfig

logger = logging.getLogger(__name__)

REQUIRED_OHLCV_COLS = ("timestamp", "open", "high", "low", "close", "volume")
OPTIONAL_FLOW_COLS = ("trades", "taker_buy_vol")


@dataclass
class OHLCVResult:
    """OHLCV ma'lumotlari va manba haqida metama'lumot."""

    df: pd.DataFrame
    source: str
    is_fallback: bool = False
    warning: str | None = None


@dataclass
class HistoricalSimilarity:
    """O'xshash bozor holatlarining tarixiy statistikasi."""

    samples: int
    bullish_pct: float
    bearish_pct: float
    avg_return_pct: float
    horizon_bars: int


@dataclass
class TradeFlowStats:
    """Avvalgi 1-minutlik shamchalar va savdo oqimi (order-flow) tahlili."""

    has_order_flow: bool
    buy_pressure_3m_pct: float
    buy_pressure_10m_pct: float
    volume_ratio: float
    trades_ratio: float
    green_streak: int
    last_candle_summary: str


@dataclass
class HorizonForecast:
    """1, 2, 3, 4, 5 daqiqalik gorizontlar uchun BUY/SELL prognozi."""

    minutes: int
    direction: str  # "BUY" | "SELL"
    confidence_pct: int
    hist_samples: int
    hist_win_rate_pct: float
    knn_win_rate_pct: float
    expected_return_pct: float
    projected_price: float
    edge_score: float


@dataclass
class AnalysisResult:
    """Yakuniy texnik tahlil natijasi."""

    asset: AssetConfig
    timeframe: TimeframeConfig
    source: str
    is_fallback: bool
    warning: str | None
    last_timestamp: str
    last_price: float
    prev_close: float
    change_pct: float
    ema_fast: float
    ema_slow: float
    sma_trend: float | None
    rsi: float
    atr: float
    atr_pct: float
    volatility_label: str
    macd_line: float
    macd_signal: float
    macd_hist: float
    momentum_pct: float
    support: float
    resistance: float
    window_low: float
    window_high: float
    similarity: HistoricalSimilarity
    trend_summary: str
    signal: str  # "BUY", "SELL", "KUTISH"
    directional_bias: str  # "BUY" | "SELL"
    confidence_pct: int
    score: float
    stop_loss: float | None
    take_profit: float | None
    reasons: list[str] = field(default_factory=list)
    trade_flow: TradeFlowStats | None = None
    horizons: list[HorizonForecast] = field(default_factory=list)
    best_horizon_minutes: int | None = None
    trajectory_summary: str | None = None
    ollama_note: str | None = None


# ---------------------------------------------------------------------------
# 1. Ma'lumot olish qatlami (Modulli providerlar)
# ---------------------------------------------------------------------------


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV jadvalini yagona formatga keltiradi va tozalaydi."""
    renamed = {col: str(col).strip().lower() for col in df.columns}
    df = df.rename(columns=renamed)

    for alias in ("date", "datetime", "time"):
        if "timestamp" not in df.columns and alias in df.columns:
            df = df.rename(columns={alias: "timestamp"})

    if "volume" not in df.columns:
        df["volume"] = 0.0

    missing = [col for col in ("open", "high", "low", "close") if col not in df.columns]
    if missing:
        raise ValueError(f"OHLCV ustunlari yetishmayapti: {', '.join(missing)}")

    if "timestamp" not in df.columns:
        df["timestamp"] = pd.RangeIndex(start=0, stop=len(df))
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for opt_col in OPTIONAL_FLOW_COLS:
        if opt_col in df.columns:
            df[opt_col] = pd.to_numeric(df[opt_col], errors="coerce").fillna(0.0)

    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

    cols = list(REQUIRED_OHLCV_COLS) + [c for c in OPTIONAL_FLOW_COLS if c in df.columns]
    df = df[cols].reset_index(drop=True)
    return df


def load_csv_ohlcv(
    asset: AssetConfig,
    timeframe: TimeframeConfig,
    data_dir: Path | None = None,
) -> OHLCVResult | None:
    """Lokal data/ papkasidan mos CSV fayl mavjud bo'lsa o'qiydi."""
    base_dir = data_dir or config.DATA_DIR
    candidates = [
        base_dir / f"{asset.csv_prefix}_{timeframe.code}.csv",
        base_dir / f"{asset.csv_prefix}.csv",
    ]

    for csv_path in candidates:
        if csv_path.is_file():
            raw = pd.read_csv(csv_path)
            df = _normalize_ohlcv_df(raw)
            if len(df) >= timeframe.min_bars:
                return OHLCVResult(
                    df=df,
                    source=f"Lokal CSV ({csv_path.name})",
                    is_fallback=False,
                )
            logger.warning(
                "CSV fayl %s topildi, lekin shamchalar soni kam (%d < %d).",
                csv_path,
                len(df),
                timeframe.min_bars,
            )
    return None


async def fetch_yahoo_ohlcv(
    asset: AssetConfig,
    timeframe: TimeframeConfig,
    timeout: float = config.HTTP_TIMEOUT,
) -> OHLCVResult:
    """Yahoo Finance ochiq chart API orqali OHLCV oladi (API kalitsiz)."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    last_error: Exception | None = None

    async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
        for symbol in asset.yahoo_symbols:
            for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
                url = f"https://{host}/v8/finance/chart/{symbol}"
                params = {
                    "interval": timeframe.yahoo_interval,
                    "range": timeframe.yahoo_range,
                }
                try:
                    resp = await client.get(url, params=params)
                    resp.raise_for_status()
                    payload = resp.json()

                    chart = payload.get("chart") or {}
                    if chart.get("error"):
                        raise ValueError(f"Yahoo API xatosi: {chart['error']}")

                    results = chart.get("result") or []
                    if not results:
                        raise ValueError("Yahoo API bo'sh natija qaytardi.")

                    item = results[0]
                    timestamps = item.get("timestamp") or []
                    quote = ((item.get("indicators") or {}).get("quote") or [{}])[0]

                    df = _normalize_ohlcv_df(
                        pd.DataFrame(
                            {
                                "timestamp": pd.to_datetime(timestamps, unit="s", utc=True),
                                "open": quote.get("open", []),
                                "high": quote.get("high", []),
                                "low": quote.get("low", []),
                                "close": quote.get("close", []),
                                "volume": quote.get("volume", []),
                            }
                        )
                    )

                    if len(df) >= timeframe.min_bars:
                        return OHLCVResult(
                            df=df,
                            source=f"Yahoo Finance ({symbol})",
                            is_fallback=False,
                        )
                    last_error = ValueError(
                        f"{symbol} uchun yetarli shamcha kelmadi ({len(df)} < {timeframe.min_bars})."
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    logger.debug("Yahoo (%s / %s) xatoligi: %s", host, symbol, exc)

    raise RuntimeError(f"Yahoo Finance ulanishi muvaffaqiyatsiz: {last_error}")


async def fetch_binance_ohlcv(
    asset: AssetConfig,
    timeframe: TimeframeConfig,
    timeout: float = config.HTTP_TIMEOUT,
) -> OHLCVResult:
    """Binance public klines API orqali zaxira jonli OHLCV oladi."""
    if not asset.binance_symbol:
        raise RuntimeError(f"{asset.short_name} uchun Binance juftligi ko'rsatilmagan.")

    endpoints = (
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    )
    params = {
        "symbol": asset.binance_symbol,
        "interval": timeframe.binance_interval,
        "limit": timeframe.binance_limit,
    }

    rows = None
    last_error: Exception | None = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for url in endpoints:
            try:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                rows = resp.json()
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.debug("Binance (%s) xatoligi: %s", url, exc)

    if rows is None:
        raise RuntimeError(f"Binance ulanishi muvaffaqiyatsiz: {last_error}")

    if not isinstance(rows, list) or len(rows) < timeframe.min_bars:
        raise RuntimeError("Binance API yetarli shamcha qaytarmadi.")

    df = _normalize_ohlcv_df(
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime([r[0] for r in rows], unit="ms", utc=True),
                "open": [float(r[1]) for r in rows],
                "high": [float(r[2]) for r in rows],
                "low": [float(r[3]) for r in rows],
                "close": [float(r[4]) for r in rows],
                "volume": [float(r[5]) for r in rows],
                "trades": [float(r[8]) for r in rows],
                "taker_buy_vol": [float(r[9]) for r in rows],
            }
        )
    )
    return OHLCVResult(
        df=df,
        source=f"Binance Public ({asset.binance_symbol})",
        is_fallback=False,
    )


def generate_demo_ohlcv(
    asset: AssetConfig,
    timeframe: TimeframeConfig,
    bars: int = 240,
    reason: str | None = None,
) -> OHLCVResult:
    """Aloqa bo'lmaganda yoki test rejimida deterministik demo OHLCV yaratadi."""
    bars = max(bars, timeframe.sma_trend + 140)
    seed_bytes = hashlib.sha256(f"{asset.code}:{timeframe.code}".encode()).digest()
    seed = int.from_bytes(seed_bytes[:4], "big")
    rng = np.random.default_rng(seed)

    if timeframe.code == "1m":
        step = timedelta(minutes=1)
        volatility = 0.0012
        end_time = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    elif timeframe.code == "1d":
        step = timedelta(hours=1)
        volatility = 0.0055
        end_time = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    else:
        step = timedelta(days=1)
        volatility = 0.016
        end_time = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    timestamps = [end_time - step * (bars - 1 - i) for i in range(bars)]

    prices = [asset.base_price]
    for i in range(1, bars):
        # Siklik bozor to'lqini + tasodifiy tebranish
        cycle = 0.0018 * np.sin(i / 18.0)
        shock = rng.normal(loc=cycle, scale=volatility)
        next_price = max(prices[-1] * (1.0 + shock), asset.base_price * 0.25)
        prices.append(float(next_price))

    opens = [prices[0]] + prices[:-1]
    highs = []
    lows = []
    volumes = []
    trades_list = []
    taker_buys = []
    for o, c in zip(opens, prices):
        wick_up = abs(rng.normal(0, volatility * 0.6)) * max(o, c)
        wick_dn = abs(rng.normal(0, volatility * 0.6)) * max(o, c)
        highs.append(max(o, c) + wick_up)
        lows.append(max(min(o, c) - wick_dn, 0.0001))
        vol = float(rng.uniform(800, 3500))
        volumes.append(vol)
        trades_list.append(float(rng.integers(120, 650)))
        buy_share = 0.58 if c >= o else 0.42
        taker_buys.append(vol * buy_share)

    df = _normalize_ohlcv_df(
        pd.DataFrame(
            {
                "timestamp": timestamps,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": prices,
                "volume": volumes,
                "trades": trades_list,
                "taker_buy_vol": taker_buys,
            }
        )
    )

    warning = reason or (
        "Jonli bozor ma'lumotlariga ulanib bo'lmadi; zaxira/test rejimi ishlatildi."
    )
    return OHLCVResult(
        df=df,
        source="Zaxira / Test rejimi (Demo OHLCV)",
        is_fallback=True,
        warning=warning,
    )


async def get_ohlcv_data(
    asset: AssetConfig,
    timeframe: TimeframeConfig,
    data_mode: str | None = None,
    data_dir: Path | None = None,
) -> OHLCVResult:
    """Konfiguratsiya rejimiga ko'ra OHLCV ma'lumotlarini oladi."""
    mode = (data_mode or config.DATA_MODE).lower()

    if mode == "demo":
        return generate_demo_ohlcv(
            asset,
            timeframe,
            reason="DATA_MODE=demo yoqilgani uchun test ma'lumotlari ishlatildi.",
        )

    if mode in ("auto", "csv"):
        try:
            csv_res = load_csv_ohlcv(asset, timeframe, data_dir=data_dir)
            if csv_res is not None:
                return csv_res
        except Exception as exc:  # noqa: BLE001
            logger.warning("CSV o'qishda xatolik (%s): %s", asset.code, exc)
            if mode == "csv":
                return generate_demo_ohlcv(
                    asset,
                    timeframe,
                    reason=f"Lokal CSV o'qishda xatolik ({exc}); zaxira/test rejimi ishlatildi.",
                )

        if mode == "csv":
            return generate_demo_ohlcv(
                asset,
                timeframe,
                reason=(
                    f"data/{asset.csv_prefix}_{timeframe.code}.csv topilmadi; "
                    "zaxira/test rejimi ishlatildi."
                ),
            )

    errors: list[str] = []
    prefer_binance = bool(
        asset.binance_symbol
        and (config.PREFER_BINANCE_FIRST or timeframe.code == "1m")
    )

    if prefer_binance:
        try:
            return await fetch_binance_ohlcv(asset, timeframe)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Binance: {exc}")
            logger.warning("Binance ma'lumot xatosi (%s): %s", asset.code, exc)

    try:
        return await fetch_yahoo_ohlcv(asset, timeframe)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Yahoo: {exc}")
        logger.warning("Yahoo ma'lumot xatosi (%s): %s", asset.code, exc)

    if asset.binance_symbol and not prefer_binance:
        try:
            return await fetch_binance_ohlcv(asset, timeframe)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Binance: {exc}")
            logger.warning("Binance ma'lumot xatosi (%s): %s", asset.code, exc)

    return generate_demo_ohlcv(
        asset,
        timeframe,
        reason=(
            "Jonli API bilan aloqa bo'lmadi ("
            + "; ".join(errors)
            + "). Zaxira/test ma'lumotlari bilan tahlil qilindi."
        ),
    )


# ---------------------------------------------------------------------------
# 2. Texnik indikatorlar va narx harakati statistikasi
# ---------------------------------------------------------------------------


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Eksponensial harakatlanuvchi o'rtacha (EMA)."""
    return series.ewm(span=period, adjust=False).mean()


def compute_sma(series: pd.Series, period: int) -> pd.Series:
    """Oddiy harakatlanuvchi o'rtacha (SMA)."""
    return series.rolling(window=period, min_periods=period).mean()


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder usulidagi RSI indikatori (0..100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Agar yo'qotish 0 va o'sish > 0 bo'lsa RSI=100; ikkisi ham 0 bo'lsa 50
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.where(~only_gain, 100.0).where(~both_zero, 50.0)
    return rsi.fillna(50.0)


def compute_wilder_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Wilder usulidagi Average True Range (ATR) volatillik indikatori."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD chizig'i, signal chizig'i va gistogramma."""
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_support_resistance(
    df: pd.DataFrame,
    current_price: float,
    lookback: int,
) -> tuple[float, float, float, float]:
    """Oxirgi swing nuqtalar va oyna chegaralari asosida S/R darajalarini topadi."""
    recent = df.tail(max(lookback, 10)).reset_index(drop=True)
    window_low = float(recent["low"].min())
    window_high = float(recent["high"].max())

    swing_lows: list[float] = []
    swing_highs: list[float] = []

    lows = recent["low"].to_numpy()
    highs = recent["high"].to_numpy()
    for i in range(2, len(recent) - 2):
        if lows[i] <= lows[i - 1] and lows[i] <= lows[i - 2] and lows[i] <= lows[i + 1] and lows[i] <= lows[i + 2]:
            swing_lows.append(float(lows[i]))
        if highs[i] >= highs[i - 1] and highs[i] >= highs[i - 2] and highs[i] >= highs[i + 1] and highs[i] >= highs[i + 2]:
            swing_highs.append(float(highs[i]))

    supports_below = [lvl for lvl in swing_lows if lvl < current_price]
    resistances_above = [lvl for lvl in swing_highs if lvl > current_price]

    support = max(supports_below) if supports_below else window_low
    resistance = min(resistances_above) if resistances_above else window_high

    if support >= current_price:
        support = float(recent["low"].quantile(0.15))
    if resistance <= current_price:
        resistance = float(recent["high"].quantile(0.85))

    return support, resistance, window_low, window_high


def _rsi_zone(rsi_val: float) -> str:
    if rsi_val < 40.0:
        return "low"
    if rsi_val > 60.0:
        return "high"
    return "mid"


def compute_historical_similarity(
    close: pd.Series,
    ema_fast: pd.Series,
    ema_slow: pd.Series,
    rsi: pd.Series,
    horizon: int,
    warmup: int,
) -> HistoricalSimilarity:
    """Hozirgi trend va RSI zonasiga o'xshash tarixiy shamchalar natijasini hisoblaydi."""
    n = len(close)
    if n <= warmup + horizon + 2:
        return HistoricalSimilarity(
            samples=0,
            bullish_pct=50.0,
            bearish_pct=50.0,
            avg_return_pct=0.0,
            horizon_bars=horizon,
        )

    cur_trend = 1 if float(ema_fast.iloc[-1]) > float(ema_slow.iloc[-1]) else -1
    cur_zone = _rsi_zone(float(rsi.iloc[-1]))

    exact_returns: list[float] = []
    trend_returns: list[float] = []

    end_idx = n - horizon - 1
    for i in range(warmup, end_idx):
        entry = float(close.iloc[i])
        exit_p = float(close.iloc[i + horizon])
        if entry <= 0:
            continue
        fwd_ret = ((exit_p - entry) / entry) * 100.0
        hist_trend = 1 if float(ema_fast.iloc[i]) > float(ema_slow.iloc[i]) else -1
        if hist_trend == cur_trend:
            trend_returns.append(fwd_ret)
            if _rsi_zone(float(rsi.iloc[i])) == cur_zone:
                exact_returns.append(fwd_ret)

    chosen = exact_returns if len(exact_returns) >= 5 else trend_returns
    if not chosen:
        return HistoricalSimilarity(
            samples=0,
            bullish_pct=50.0,
            bearish_pct=50.0,
            avg_return_pct=0.0,
            horizon_bars=horizon,
        )

    arr = np.array(chosen, dtype=float)
    bullish_pct = float(np.mean(arr > 0.0) * 100.0)
    bearish_pct = float(np.mean(arr < 0.0) * 100.0)
    avg_ret = float(np.mean(arr))

    return HistoricalSimilarity(
        samples=len(chosen),
        bullish_pct=bullish_pct,
        bearish_pct=bearish_pct,
        avg_return_pct=avg_ret,
        horizon_bars=horizon,
    )


def compute_stochastic(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 9,
    d_period: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Stochastic Oscillator (%K va %D)."""
    lowest_low = low.rolling(window=k_period, min_periods=1).min()
    highest_high = high.rolling(window=k_period, min_periods=1).max()
    denom = (highest_high - lowest_low).replace(0.0, np.nan)
    k = (((close - lowest_low) / denom) * 100.0).fillna(50.0)
    d = k.rolling(window=d_period, min_periods=1).mean().fillna(50.0)
    return k, d


def compute_bollinger_zscore(close: pd.Series, period: int = 20) -> pd.Series:
    """Bollinger Band Z-score (narx o'rtachadan necha og'ish uzoqligini ko'rsatadi)."""
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std().replace(0.0, np.nan)
    return ((close - mid) / std).fillna(0.0)


def analyze_trade_flow(df: pd.DataFrame) -> TradeFlowStats:
    """Oxirgi 1-minutlik shamchalar va savdo (order-flow) bosimini hisoblaydi."""
    vol = df["volume"].astype(float)
    has_order_flow = (
        "taker_buy_vol" in df.columns
        and float(df["taker_buy_vol"].tail(10).sum()) > 0.0
        and float(vol.tail(10).sum()) > 0.0
    )

    if has_order_flow:
        buy_vol = df["taker_buy_vol"].astype(float)
        v3 = float(vol.tail(3).sum())
        v10 = float(vol.tail(10).sum())
        buy_3m = (float(buy_vol.tail(3).sum()) / v3 * 100.0) if v3 > 0 else 50.0
        buy_10m = (float(buy_vol.tail(10).sum()) / v10 * 100.0) if v10 > 0 else 50.0
    else:
        rng = (df["high"] - df["low"]).replace(0.0, np.nan)
        candle_pos = ((df["close"] - df["low"]) / rng).fillna(0.5).clip(0.0, 1.0)
        buy_3m = float(candle_pos.tail(3).mean() * 100.0)
        buy_10m = float(candle_pos.tail(10).mean() * 100.0)

    # Joriy shamcha endigina ochilgan bo'lsa (hajmi mediananing 35% idan kam),
    # hajm/savdo nisbati uchun oxirgi 3 ta yopilgan shamchani olamiz.
    median_vol = float(vol.tail(20).median()) if len(vol) >= 20 else float(vol.median())
    use_closed = len(df) >= 25 and median_vol > 0 and float(vol.iloc[-1]) < 0.35 * median_vol
    recent_slice = slice(-4, -1) if use_closed else slice(-3, None)
    prior_slice = slice(-24, -4) if use_closed else slice(-23, -3)

    prior_vol = float(vol.iloc[prior_slice].mean()) if len(vol) >= 24 else float(vol.mean())
    recent_vol = float(vol.iloc[recent_slice].mean())
    volume_ratio = (recent_vol / prior_vol) if prior_vol > 0 else 1.0

    if "trades" in df.columns and float(df["trades"].tail(10).sum()) > 0.0:
        tr = df["trades"].astype(float)
        prior_tr = float(tr.iloc[prior_slice].mean()) if len(tr) >= 24 else float(tr.mean())
        recent_tr = float(tr.iloc[recent_slice].mean())
        trades_ratio = (recent_tr / prior_tr) if prior_tr > 0 else 1.0
    else:
        trades_ratio = volume_ratio

    # Ketma-ket yashil/qizil shamchalar soni
    streak = 0
    for i in range(len(df) - 1, -1, -1):
        c = float(df["close"].iloc[i])
        o = float(df["open"].iloc[i])
        if c > o:
            if streak < 0:
                break
            streak += 1
        elif c < o:
            if streak > 0:
                break
            streak -= 1
        else:
            break

    last_o = float(df["open"].iloc[-1])
    last_h = float(df["high"].iloc[-1])
    last_l = float(df["low"].iloc[-1])
    last_c = float(df["close"].iloc[-1])
    total_range = max(last_h - last_l, 1e-9)
    body = abs(last_c - last_o)
    upper_wick = last_h - max(last_o, last_c)
    lower_wick = min(last_o, last_c) - last_l

    if lower_wick >= max(body * 1.6, total_range * 0.42):
        last_summary = "Pastki soya uzun — xaridorlar bosimi (qaytish signali)"
    elif upper_wick >= max(body * 1.6, total_range * 0.42):
        last_summary = "Yuqori soya uzun — sotuvchilar qarshiligi"
    elif last_c > last_o and body >= total_range * 0.55:
        last_summary = "Kuchli yashil shamcha (xaridorlar nazorati)"
    elif last_c < last_o and body >= total_range * 0.55:
        last_summary = "Kuchli qizil shamcha (sotuvchilar nazorati)"
    elif last_c > last_o:
        last_summary = "Yashil shamcha (mo‘tadil o‘sish)"
    elif last_c < last_o:
        last_summary = "Qizil shamcha (mo‘tadil pasayish)"
    else:
        last_summary = "Neytral shamcha (Doji — muvozanat)"

    return TradeFlowStats(
        has_order_flow=has_order_flow,
        buy_pressure_3m_pct=buy_3m,
        buy_pressure_10m_pct=buy_10m,
        volume_ratio=volume_ratio,
        trades_ratio=trades_ratio,
        green_streak=streak,
        last_candle_summary=last_summary,
    )


def _scalp_rsi_zone(val: float) -> str:
    if val < 35.0:
        return "low"
    if val > 65.0:
        return "high"
    return "mid"


def compute_5bar_knn_stats(
    df: pd.DataFrame,
    atr_s: pd.Series,
    window_len: int = 5,
    top_k: int = 25,
) -> dict[int, tuple[float, float]]:
    """Oxirgi 5 ta 1-minutlik shamcha shakliga eng o'xshash Top-K tarixiy namunalardan
    +1..+5 daqiqa uchun o'sish ehtimoli (%) va kutilayotgan qaytish (%) ni hisoblaydi.
    """
    n = len(df)
    if n < window_len + 30:
        return {h: (50.0, 0.0) for h in (1, 2, 3, 4, 5)}

    closes = df["close"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    atrs = atr_s.to_numpy(dtype=float)

    def _vec(idx: int) -> np.ndarray | None:
        a = atrs[idx]
        if not np.isfinite(a) or a <= 0:
            return None
        c_slice = closes[idx - window_len : idx + 1]
        o_slice = opens[idx - window_len + 1 : idx + 1]
        rets = np.diff(c_slice) / a
        bodies = (c_slice[1:] - o_slice) / a
        return np.concatenate([rets, bodies])

    now_vec = _vec(n - 1)
    if now_vec is None or np.linalg.norm(now_vec) < 1e-8:
        return {h: (50.0, 0.0) for h in (1, 2, 3, 4, 5)}

    now_norm = float(np.linalg.norm(now_vec))
    candidates: list[tuple[float, int]] = []
    for i in range(max(25, window_len), n - 6):
        v = _vec(i)
        if v is None:
            continue
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-8:
            continue
        cos_sim = float(np.dot(now_vec, v) / (now_norm * v_norm))
        if cos_sim <= 0.0:
            continue
        dist = float(np.linalg.norm(now_vec - v))
        sim_weight = cos_sim / (1.0 + dist)
        candidates.append((sim_weight, i))

    if len(candidates) < 5:
        return {h: (50.0, 0.0) for h in (1, 2, 3, 4, 5)}

    candidates.sort(key=lambda item: item[0], reverse=True)
    top = candidates[:top_k]

    results: dict[int, tuple[float, float]] = {}
    for h in (1, 2, 3, 4, 5):
        total_w = 0.0
        bull_w = 0.0
        weighted_rets: list[tuple[float, float]] = []
        for w, idx in top:
            entry = closes[idx]
            exit_p = closes[idx + h]
            if entry <= 0:
                continue
            ret_pct = ((exit_p - entry) / entry) * 100.0
            total_w += w
            if exit_p > entry:
                bull_w += w
            weighted_rets.append((ret_pct, w))

        if total_w > 0 and weighted_rets:
            bull_pct = (bull_w / total_w) * 100.0
            exp_ret = sum(r * w for r, w in weighted_rets) / total_w
            results[h] = (bull_pct, exp_ret)
        else:
            results[h] = (50.0, 0.0)

    return results


def analyze_1m_horizons(
    df: pd.DataFrame,
    ema_fast_s: pd.Series,
    ema_slow_s: pd.Series,
    sma_trend_s: pd.Series | None,
    rsi_s: pd.Series,
    stoch_k_s: pd.Series,
    stoch_d_s: pd.Series,
    macd_hist_s: pd.Series,
    bb_z_s: pd.Series,
    atr_s: pd.Series,
    trade_flow: TradeFlowStats,
) -> list[HorizonForecast]:
    """Avvalgi 1-minutlik shamchalar asosida 1, 2, 3, 4, 5 daqiqalik BUY/SELL aniqlaydi."""
    close = df["close"]
    n = len(df)
    warmup = 50

    last_price = float(close.iloc[-1])
    ema_fast = float(ema_fast_s.iloc[-1])
    ema_slow = float(ema_slow_s.iloc[-1])
    sma_trend = (
        float(sma_trend_s.iloc[-1])
        if sma_trend_s is not None and pd.notna(sma_trend_s.iloc[-1])
        else None
    )
    rsi = float(rsi_s.iloc[-1])
    stoch_k = float(stoch_k_s.iloc[-1])
    stoch_d = float(stoch_d_s.iloc[-1])
    macd_hist = float(macd_hist_s.iloc[-1])
    prev_macd_hist = float(macd_hist_s.iloc[-2])
    bb_z = float(bb_z_s.iloc[-1])
    atr = float(atr_s.iloc[-1])

    # Umumiy mikro-komponentlar
    ema_gap = abs(ema_fast - ema_slow)
    if ema_gap < max(atr * 0.15, last_price * 0.00015):
        trend_comp = 0.0
    elif ema_fast > ema_slow and last_price > ema_fast:
        trend_comp = 1.0
    elif ema_fast > ema_slow:
        trend_comp = 0.35
    elif ema_fast < ema_slow and last_price < ema_fast:
        trend_comp = -1.0
    else:
        trend_comp = -0.35

    if sma_trend is not None:
        trend_comp += 0.25 if last_price > sma_trend else -0.25

    # Savdo oqimi (order-flow) komponenti [-1.2 .. +1.2]
    flow_delta = (trade_flow.buy_pressure_3m_pct - 50.0) * 0.65 + (
        trade_flow.buy_pressure_10m_pct - 50.0
    ) * 0.35
    flow_boost = 1.25 if max(trade_flow.volume_ratio, trade_flow.trades_ratio) >= 1.2 else 1.0
    flow_comp = float(np.clip((flow_delta / 16.0) * flow_boost, -1.2, 1.2))

    # Tezkor ossillyatorlar (Stochastic + RSI(7) + Bollinger mean-reversion/momentum)
    osc_comp = 0.0
    if rsi <= 28.0:
        osc_comp += 0.9
    elif rsi >= 72.0:
        osc_comp -= 0.9
    elif rsi >= 54.0:
        osc_comp += 0.45
    elif rsi <= 46.0:
        osc_comp -= 0.45

    if stoch_k > stoch_d and stoch_k < 80.0:
        osc_comp += 0.55
    elif stoch_k < stoch_d and stoch_k > 20.0:
        osc_comp -= 0.55

    if bb_z <= -1.8:
        osc_comp += 0.75
    elif bb_z >= 1.8:
        osc_comp -= 0.75

    # Shamcha tuzilmasi (soya va ketma-ketlik)
    candle_comp = 0.0
    if "Pastki soya" in trade_flow.last_candle_summary:
        candle_comp += 0.7
    elif "Yuqori soya" in trade_flow.last_candle_summary:
        candle_comp -= 0.7
    elif "Kuchli yashil" in trade_flow.last_candle_summary:
        candle_comp += 0.45
    elif "Kuchli qizil" in trade_flow.last_candle_summary:
        candle_comp -= 0.45

    if trade_flow.green_streak >= 4:
        candle_comp -= 0.5
    elif trade_flow.green_streak <= -4:
        candle_comp += 0.5

    # MACD slope
    if macd_hist > 0 and macd_hist >= prev_macd_hist:
        macd_comp = 0.9
    elif macd_hist > 0:
        macd_comp = 0.35
    elif macd_hist < 0 and macd_hist <= prev_macd_hist:
        macd_comp = -0.9
    else:
        macd_comp = -0.35

    # 1..5 daqiqa uchun tarixiy rejim + Top-25 5-shamchali shakl KNN + gorizont og'irliklari
    cur_trend = 1 if ema_fast > ema_slow else -1
    cur_zone = _scalp_rsi_zone(rsi)
    knn_stats = compute_5bar_knn_stats(df, atr_s, window_len=5, top_k=25)
    atr_pct_now = (atr / last_price * 100.0) if last_price > 0 else 0.05
    forecasts: list[HorizonForecast] = []

    for h in (1, 2, 3, 4, 5):
        exact_outcomes: list[tuple[float, float, float]] = []
        trend_outcomes: list[tuple[float, float, float]] = []

        end_idx = n - h - 1
        for i in range(warmup, end_idx):
            entry = float(close.iloc[i])
            exit_p = float(close.iloc[i + h])
            if entry <= 0 or exit_p == entry:
                continue
            ret_pct = ((exit_p - entry) / entry) * 100.0
            is_up = 1.0 if exit_p > entry else 0.0
            weight = 2.0 if i >= (n - 120) else 1.0
            hist_trend = 1 if float(ema_fast_s.iloc[i]) > float(ema_slow_s.iloc[i]) else -1
            if hist_trend == cur_trend:
                trend_outcomes.append((is_up, weight, ret_pct))
                if _scalp_rsi_zone(float(rsi_s.iloc[i])) == cur_zone:
                    exact_outcomes.append((is_up, weight, ret_pct))

        chosen = exact_outcomes if len(exact_outcomes) >= 10 else trend_outcomes
        if chosen:
            total_w = sum(w for _, w, _ in chosen)
            bull_rate = (sum(val * w for val, w, _ in chosen) / total_w) * 100.0
            regime_ret = sum(ret * w for _, w, ret in chosen) / total_w
            samples = len(chosen)
        else:
            bull_rate = 50.0
            regime_ret = 0.0
            samples = 0

        knn_bull_pct, knn_ret_pct = knn_stats.get(h, (50.0, 0.0))

        # 1-2m da order-flow va shamcha tuzilmasi kuchliroq, 3-5m da trend va MACD kuchliroq
        w_trend = 0.65 + 0.14 * h
        w_flow = 1.35 - 0.12 * h
        w_osc = 1.15 - 0.08 * h
        w_candle = 1.15 - 0.15 * h
        w_macd = 0.55 + 0.12 * h
        max_h_score = (1.25 * w_trend) + (1.2 * w_flow) + (2.2 * w_osc) + (1.2 * w_candle) + (0.9 * w_macd)

        raw_h_score = (
            trend_comp * w_trend
            + flow_comp * w_flow
            + osc_comp * w_osc
            + candle_comp * w_candle
            + macd_comp * w_macd
        )
        # Gorizontga mos qisqa momentum (h shamchalik)
        mom_h = (last_price - float(close.iloc[-1 - h])) / float(close.iloc[-1 - h]) * 100.0
        if abs(mom_h) > 0.01:
            raw_h_score += float(np.clip(mom_h / max(atr_pct_now, 0.05), -1.0, 1.0)) * 0.45
            max_h_score += 0.45

        norm_ind = float(np.clip(raw_h_score / max(max_h_score, 1.0), -1.0, 1.0))
        ind_buy_prob = 50.0 + norm_ind * 36.0

        # Uch mustaqil manba sintezi: Indikatorlar (55%) + Rejim backtest (20%) + 5-shamchali KNN (25%)
        w_reg = 0.20 if samples >= 10 else 0.0
        w_knn = 0.25
        w_ind = 1.0 - w_reg - w_knn
        buy_prob = w_ind * ind_buy_prob + w_reg * bull_rate + w_knn * knn_bull_pct
        sell_prob = 100.0 - buy_prob

        # Kutilayotgan narx siljishi (%): KNN + rejim o'rtachasi + indikator drifti (ATR bilan cheklangan)
        ind_drift_pct = norm_ind * atr_pct_now * (0.28 * (h ** 0.5))
        raw_exp_ret = 0.45 * knn_ret_pct + 0.25 * regime_ret + 0.30 * ind_drift_pct
        max_reasonable_ret = atr_pct_now * (1.35 * (h ** 0.5))
        expected_return_pct = float(np.clip(raw_exp_ret, -max_reasonable_ret, max_reasonable_ret))
        projected_price = last_price * (1.0 + expected_return_pct / 100.0)

        if buy_prob >= sell_prob:
            direction = "BUY"
            conf = int(round(max(51.0, min(86.0, buy_prob))))
            win_rate = bull_rate
            knn_wr = knn_bull_pct
            edge_score = round(buy_prob - 50.0, 2)
        else:
            direction = "SELL"
            conf = int(round(max(51.0, min(86.0, sell_prob))))
            win_rate = 100.0 - bull_rate
            knn_wr = 100.0 - knn_bull_pct
            edge_score = round(sell_prob - 50.0, 2)

        forecasts.append(
            HorizonForecast(
                minutes=h,
                direction=direction,
                confidence_pct=conf,
                hist_samples=samples,
                hist_win_rate_pct=win_rate,
                knn_win_rate_pct=knn_wr,
                expected_return_pct=expected_return_pct,
                projected_price=projected_price,
                edge_score=edge_score,
            )
        )

    return forecasts


def _classify_volatility(atr_pct: float, timeframe_code: str) -> str:
    if timeframe_code == "1m":
        if atr_pct < 0.06:
            return "Past"
        if atr_pct <= 0.22:
            return "O‘rtacha"
        return "Yuqori"

    if timeframe_code == "1d":
        if atr_pct < 0.35:
            return "Past"
        if atr_pct <= 1.10:
            return "O‘rtacha"
        return "Yuqori"

    if atr_pct < 1.20:
        return "Past"
    if atr_pct <= 3.50:
        return "O‘rtacha"
    return "Yuqori"


# ---------------------------------------------------------------------------
# 3. Qaror qabul qilish va tahlil dvigateli
# ---------------------------------------------------------------------------


def evaluate_indicators(
    ohlcv: OHLCVResult,
    asset: AssetConfig,
    timeframe: TimeframeConfig,
) -> AnalysisResult:
    """OHLCV jadvalidan indikatorlar, statistika va BUY/SELL/KUTISH signalini hisoblaydi."""
    df = ohlcv.df
    if len(df) < timeframe.min_bars:
        raise ValueError(
            f"Tahlil uchun kamida {timeframe.min_bars} ta shamcha kerak, "
            f"hozir {len(df)} ta mavjud."
        )

    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast_s = compute_ema(close, timeframe.ema_fast)
    ema_slow_s = compute_ema(close, timeframe.ema_slow)
    sma_trend_s = (
        compute_sma(close, timeframe.sma_trend)
        if len(df) >= timeframe.sma_trend
        else None
    )
    rsi_s = compute_wilder_rsi(close, timeframe.rsi_period)
    atr_s = compute_wilder_atr(high, low, close, timeframe.atr_period)
    macd_line_s, macd_signal_s, macd_hist_s = compute_macd(close)

    last_price = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    change_pct = ((last_price - prev_close) / prev_close) * 100.0 if prev_close else 0.0

    ema_fast = float(ema_fast_s.iloc[-1])
    ema_slow = float(ema_slow_s.iloc[-1])
    sma_trend = (
        float(sma_trend_s.iloc[-1])
        if sma_trend_s is not None and pd.notna(sma_trend_s.iloc[-1])
        else None
    )
    rsi = float(rsi_s.iloc[-1])
    atr = float(atr_s.iloc[-1])
    atr_pct = (atr / last_price) * 100.0 if last_price else 0.0
    volatility_label = _classify_volatility(atr_pct, timeframe.code)

    macd_line = float(macd_line_s.iloc[-1])
    macd_signal = float(macd_signal_s.iloc[-1])
    macd_hist = float(macd_hist_s.iloc[-1])
    prev_macd_hist = float(macd_hist_s.iloc[-2])

    mom_base = float(close.iloc[-1 - timeframe.momentum_bars])
    momentum_pct = ((last_price - mom_base) / mom_base) * 100.0 if mom_base else 0.0

    support, resistance, window_low, window_high = compute_support_resistance(
        df, last_price, timeframe.sr_lookback
    )

    warmup = max(timeframe.ema_slow, timeframe.rsi_period, 26)
    similarity = compute_historical_similarity(
        close=close,
        ema_fast=ema_fast_s,
        ema_slow=ema_slow_s,
        rsi=rsi_s,
        horizon=timeframe.sim_horizon,
        warmup=warmup,
    )

    # --- Ball tizimi (mutlaqo matematik qoidalar asosida) ---
    score = 0.0
    max_possible_score = 5.25
    reasons: list[str] = []

    # 1) EMA trend (ATR ga nisbatan juda yaqin bo'lsa yonlama/konsolidatsiya)
    ema_gap = abs(ema_fast - ema_slow)
    ema_flat_threshold = max(atr * 0.25, last_price * 0.0005)
    if ema_gap < ema_flat_threshold:
        trend_summary = (
            f"Yonlama harakat / konsolidatsiya (EMA{timeframe.ema_fast} va "
            f"EMA{timeframe.ema_slow} deyarli ustma-ust)"
        )
        reasons.append(
            f"EMA{timeframe.ema_fast} va EMA{timeframe.ema_slow} oralig‘i tor — trend kuchsiz (0.0)"
        )
    elif ema_fast > ema_slow and last_price > ema_fast:
        score += 2.0
        trend_summary = (
            f"Ko‘tariluvchi trend (narx EMA{timeframe.ema_fast} va "
            f"EMA{timeframe.ema_slow} dan yuqorida)"
        )
        reasons.append(f"EMA{timeframe.ema_fast} > EMA{timeframe.ema_slow} va narx yuqorida (+2.0)")
    elif ema_fast > ema_slow:
        score += 0.75
        trend_summary = (
            f"Yuqori trend ichida korreksiya (EMA{timeframe.ema_fast} > "
            f"EMA{timeframe.ema_slow}, narx pastroqda)"
        )
        reasons.append(f"EMA{timeframe.ema_fast} > EMA{timeframe.ema_slow}, lekin narx qaytilgan (+0.75)")
    elif ema_fast < ema_slow and last_price < ema_fast:
        score -= 2.0
        trend_summary = (
            f"Pasayuvchi trend (narx EMA{timeframe.ema_fast} va "
            f"EMA{timeframe.ema_slow} dan pastda)"
        )
        reasons.append(f"EMA{timeframe.ema_fast} < EMA{timeframe.ema_slow} va narx pastda (-2.0)")
    else:
        score -= 0.75
        trend_summary = (
            f"Pasayuvchi trend ichida tiklanish urinishi "
            f"(EMA{timeframe.ema_fast} < EMA{timeframe.ema_slow})"
        )
        reasons.append(f"EMA{timeframe.ema_fast} < EMA{timeframe.ema_slow}, qisqa tiklanish (-0.75)")

    # 2) Uzoq SMA filtri
    if sma_trend is not None:
        max_possible_score += 0.75
        if last_price > sma_trend:
            score += 0.75
            reasons.append(f"Narx SMA{timeframe.sma_trend} dan yuqorida (+0.75)")
        else:
            score -= 0.75
            reasons.append(f"Narx SMA{timeframe.sma_trend} dan pastda (-0.75)")

    # 3) RSI(14)
    if rsi >= config.RSI_OVERBOUGHT:
        score -= 1.0
        reasons.append(f"RSI {rsi:.1f} — haddan tashqari sotib olingan zona (-1.0)")
    elif rsi >= 55.0:
        score += 1.0
        reasons.append(f"RSI {rsi:.1f} — kuchli xaridorlar hududi (+1.0)")
    elif rsi <= config.RSI_OVERSOLD:
        score += 1.0
        reasons.append(f"RSI {rsi:.1f} — haddan tashqari sotilgan zona, qaytish ehtimoli (+1.0)")
    elif rsi <= 45.0:
        score -= 1.0
        reasons.append(f"RSI {rsi:.1f} — sotuvchilar ustun hududi (-1.0)")
    else:
        reasons.append(f"RSI {rsi:.1f} — neytral zona (0.0)")

    # 4) MACD va Momentum
    if macd_hist > 0 and macd_hist >= prev_macd_hist:
        score += 1.0
        reasons.append("MACD gistogramma musbat va o‘smoqda (+1.0)")
    elif macd_hist > 0:
        score += 0.5
        reasons.append("MACD gistogramma musbat, lekin sekinlashmoqda (+0.5)")
    elif macd_hist < 0 and macd_hist <= prev_macd_hist:
        score -= 1.0
        reasons.append("MACD gistogramma manfiy va kuchaymoqda (-1.0)")
    else:
        score -= 0.5
        reasons.append("MACD gistogramma manfiy, bosim susaymoqda (-0.5)")

    mom_threshold = max(atr_pct * 0.6, 0.25)
    if momentum_pct >= mom_threshold:
        score += 0.5
        reasons.append(f"{timeframe.momentum_bars} shamchali momentum musbat: {momentum_pct:+.2f}% (+0.5)")
    elif momentum_pct <= -mom_threshold:
        score -= 0.5
        reasons.append(f"{timeframe.momentum_bars} shamchali momentum manfiy: {momentum_pct:+.2f}% (-0.5)")

    # 5) Tarixiy o'xshashlik statistikasi
    if similarity.samples >= 5:
        if similarity.bullish_pct >= 58.0:
            score += 0.75
            reasons.append(
                f"Tarixiy o‘xshash holatlar ({similarity.samples} ta) "
                f"{similarity.bullish_pct:.0f}% o‘sish bilan tugagan (+0.75)"
            )
        elif similarity.bearish_pct >= 58.0:
            score -= 0.75
            reasons.append(
                f"Tarixiy o‘xshash holatlar ({similarity.samples} ta) "
                f"{similarity.bearish_pct:.0f}% pasayish bilan tugagan (-0.75)"
            )

    # --- Signal va ehtimollik ---
    trade_flow: TradeFlowStats | None = None
    horizons: list[HorizonForecast] = []
    best_horizon_minutes: int | None = None
    trajectory_summary: str | None = None

    if timeframe.code == "1m":
        stoch_k_s, stoch_d_s = compute_stochastic(high, low, close)
        bb_z_s = compute_bollinger_zscore(close)
        trade_flow = analyze_trade_flow(df)
        horizons = analyze_1m_horizons(
            df=df,
            ema_fast_s=ema_fast_s,
            ema_slow_s=ema_slow_s,
            sma_trend_s=sma_trend_s,
            rsi_s=rsi_s,
            stoch_k_s=stoch_k_s,
            stoch_d_s=stoch_d_s,
            macd_hist_s=macd_hist_s,
            bb_z_s=bb_z_s,
            atr_s=atr_s,
            trade_flow=trade_flow,
        )
        # 1->2->3->4->5 minutlik trayektoriya asosida 5 daqiqalik yakuniy qaror
        h_weights = {1: 0.14, 2: 0.16, 3: 0.20, 4: 0.22, 5: 0.28}
        overall_buy_prob = 0.0
        for item in horizons:
            p_buy = float(item.confidence_pct) if item.direction == "BUY" else (100.0 - float(item.confidence_pct))
            overall_buy_prob += h_weights.get(item.minutes, 0.2) * p_buy

        signal = "BUY" if overall_buy_prob >= 50.0 else "SELL"
        directional_bias = signal
        confidence_pct = int(
            round(max(51.0, min(86.0, max(overall_buy_prob, 100.0 - overall_buy_prob))))
        )

        matching = [item for item in horizons if item.direction == signal]
        best = max(matching, key=lambda item: (item.confidence_pct, item.edge_score))
        best_horizon_minutes = best.minutes

        aligned_count = len(matching)
        if aligned_count == 5:
            move_word = "ko‘tarilish" if signal == "BUY" else "pasayish"
            trajectory_summary = (
                f"5/5 daqiqa yakdil ({signal}): 1→5 min davomida uzluksiz {move_word} kutilmoqda"
            )
        elif (horizons[0].direction != signal or horizons[1].direction != signal) and (
            horizons[3].direction == signal and horizons[4].direction == signal
        ):
            trajectory_summary = (
                f"1–2 min da qisqa teskari tebranish, 3–5 min da esa {signal} yo‘nalishi ustun ({aligned_count}/5)"
            )
        else:
            side_word = "YUQORIGA" if signal == "BUY" else "PASTGA"
            trajectory_summary = (
                f"{aligned_count}/5 daqiqalik muddat {signal} tomonda — 5 min yo‘nalish: {side_word}"
            )

        if signal == "BUY":
            stop_loss = max(last_price - config.ATR_SL_MULTIPLIER * atr, 0.0001)
            take_profit = last_price + config.ATR_TP_MULTIPLIER * atr
        else:
            stop_loss = last_price + config.ATR_SL_MULTIPLIER * atr
            take_profit = max(last_price - config.ATR_TP_MULTIPLIER * atr, 0.0001)

        h5 = horizons[-1]
        reasons.insert(0, trajectory_summary)
        reasons.insert(
            1,
            f"Oxirgi 3 daqiqada xaridorlar bosimi {trade_flow.buy_pressure_3m_pct:.0f}% "
            f"(savdo faolligi: {trade_flow.trades_ratio:.2f}×)",
        )
        reasons.insert(2, f"Oxirgi shamcha: {trade_flow.last_candle_summary}")
        reasons.insert(
            3,
            f"Top-25 o‘xshash 5-shamchali namunalar 5 min keyin: {h5.knn_win_rate_pct:.0f}% {h5.direction}",
        )
    else:
        directional_bias = "BUY" if score >= 0 else "SELL"
        if score >= config.SIGNAL_SCORE_THRESHOLD:
            if rsi >= config.RSI_OVERBOUGHT:
                signal = "KUTISH"
                reasons.append("RSI >= 70 bo‘lgani uchun yuqoridan BUY ochish xavfli -> KUTISH")
            else:
                signal = "BUY"
        elif score <= -config.SIGNAL_SCORE_THRESHOLD:
            if rsi <= config.RSI_OVERSOLD:
                signal = "KUTISH"
                reasons.append("RSI <= 30 bo‘lgani uchun pastdan SELL ochish xavfli -> KUTISH")
            else:
                signal = "SELL"
        else:
            signal = "KUTISH"

        indicator_strength = min(abs(score) / max_possible_score, 1.0)
        if signal == "BUY":
            hist_edge = similarity.bullish_pct if similarity.samples >= 5 else 50.0
            raw_conf = 0.70 * (50.0 + indicator_strength * 38.0) + 0.30 * hist_edge
            confidence_pct = int(round(max(51.0, min(86.0, raw_conf))))
            stop_loss = max(last_price - config.ATR_SL_MULTIPLIER * atr, 0.0001)
            take_profit = last_price + config.ATR_TP_MULTIPLIER * atr
        elif signal == "SELL":
            hist_edge = similarity.bearish_pct if similarity.samples >= 5 else 50.0
            raw_conf = 0.70 * (50.0 + indicator_strength * 38.0) + 0.30 * hist_edge
            confidence_pct = int(round(max(51.0, min(86.0, raw_conf))))
            stop_loss = last_price + config.ATR_SL_MULTIPLIER * atr
            take_profit = max(last_price - config.ATR_TP_MULTIPLIER * atr, 0.0001)
        else:
            confidence_pct = int(round(max(35.0, min(55.0, 50.0 - indicator_strength * 12.0))))
            stop_loss = None
            take_profit = None

    last_ts_raw = df["timestamp"].iloc[-1]
    if hasattr(last_ts_raw, "strftime"):
        last_ts = last_ts_raw.strftime("%Y-%m-%d %H:%M UTC")
    else:
        last_ts = str(last_ts_raw)

    return AnalysisResult(
        asset=asset,
        timeframe=timeframe,
        source=ohlcv.source,
        is_fallback=ohlcv.is_fallback,
        warning=ohlcv.warning,
        last_timestamp=last_ts,
        last_price=last_price,
        prev_close=prev_close,
        change_pct=change_pct,
        ema_fast=ema_fast,
        ema_slow=ema_slow,
        sma_trend=sma_trend,
        rsi=rsi,
        atr=atr,
        atr_pct=atr_pct,
        volatility_label=volatility_label,
        macd_line=macd_line,
        macd_signal=macd_signal,
        macd_hist=macd_hist,
        momentum_pct=momentum_pct,
        support=support,
        resistance=resistance,
        window_low=window_low,
        window_high=window_high,
        similarity=similarity,
        trend_summary=trend_summary,
        signal=signal,
        directional_bias=directional_bias,
        confidence_pct=confidence_pct,
        score=round(score, 2),
        stop_loss=stop_loss,
        take_profit=take_profit,
        reasons=reasons,
        trade_flow=trade_flow,
        horizons=horizons,
        best_horizon_minutes=best_horizon_minutes,
        trajectory_summary=trajectory_summary,
    )


# ---------------------------------------------------------------------------
# 4. Ixtiyoriy lokal LLM (Ollama) izoh qo'shish joyi
# ---------------------------------------------------------------------------


async def generate_ollama_note(result: AnalysisResult) -> str | None:
    """Agar config.OLLAMA_ENABLED=True bo'lsa, lokal Ollama dan qisqa izoh oladi."""
    if not config.OLLAMA_ENABLED:
        return None

    dec = result.asset.decimals
    prompt = (
        "Sen trading bo'yicha yordamchisan. Quyidagi aniq hisoblangan raqamlar asosida "
        "o'zbek tilida maksimal 2 gaplik neytral tahliliy izoh yoz. Raqamlarni o'zgartirma "
        "va signalni o'zgartirma.\n"
        f"Aktiv: {result.asset.short_name}, Muddat: {result.timeframe.label}\n"
        f"Narx: {result.last_price:.{dec}f}, Trend: {result.trend_summary}\n"
        f"Signal: {result.signal} ({result.confidence_pct}%), RSI: {result.rsi:.1f}, "
        f"ATR%: {result.atr_pct:.2f}%, Qo'llab-quvvatlash: {result.support:.{dec}f}, "
        f"Qarshilik: {result.resistance:.{dec}f}."
    )

    try:
        async with httpx.AsyncClient(timeout=config.OLLAMA_TIMEOUT) as client:
            resp = await client.post(
                config.OLLAMA_URL,
                json={
                    "model": config.OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            text = (resp.json().get("response") or "").strip()
            return text[:450] if text else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ollama ulanmadi (ixtiyoriy modul o'tkazib yuborildi): %s", exc)
        return None


# ---------------------------------------------------------------------------
# 5. To'liq tahlil va xabar formatlash
# ---------------------------------------------------------------------------


async def analyze_asset(
    asset_code: str,
    timeframe_code: str,
    data_mode: str | None = None,
    data_dir: Path | None = None,
) -> AnalysisResult:
    """Tanlangan aktiv va muddat uchun to'liq tahlilni bajaradi."""
    if asset_code not in config.ASSETS:
        raise KeyError(f"Noma'lum aktiv kodi: {asset_code}")
    if timeframe_code not in config.TIMEFRAMES:
        raise KeyError(f"Noma'lum muddat kodi: {timeframe_code}")

    asset = config.ASSETS[asset_code]
    timeframe = config.TIMEFRAMES[timeframe_code]

    ohlcv = await get_ohlcv_data(
        asset=asset,
        timeframe=timeframe,
        data_mode=data_mode,
        data_dir=data_dir,
    )
    result = evaluate_indicators(ohlcv, asset, timeframe)
    result.ollama_note = await generate_ollama_note(result)
    return result


def format_analysis_message(result: AnalysisResult) -> str:
    """Tahlil natijasini Telegram HTML formatida chiroyli xabarga aylantiradi."""
    dec = result.asset.decimals
    signal_badge = {
        "BUY": "🟢 <b>BUY (YUQORIGA / Sotib olish)</b>",
        "SELL": "🔴 <b>SELL (PASTGA / Sotish)</b>",
        "KUTISH": "🟡 <b>KUTISH (Aniq ustunlik yo‘q)</b>",
    }[result.signal]

    sma_line = (
        f"• SMA{result.timeframe.sma_trend}: <code>{result.sma_trend:,.{dec}f}</code>\n"
        if result.sma_trend is not None
        else ""
    )

    sim = result.similarity
    if sim.samples >= 5:
        sim_text = (
            f"O‘xshash {sim.samples} ta holatda ({sim.horizon_bars} shamcha keyin): "
            f"o‘sish <b>{sim.bullish_pct:.0f}%</b>, pasayish <b>{sim.bearish_pct:.0f}%</b> "
            f"(o‘rtacha: <code>{sim.avg_return_pct:+.2f}%</code>)"
        )
    else:
        sim_text = "O‘xshash tarixiy holatlar soni statistik xulosa uchun kam."

    levels_extra = ""
    if result.stop_loss is not None and result.take_profit is not None:
        levels_extra = (
            f"\n• Mo‘ljal Stop-Loss ({config.ATR_SL_MULTIPLIER}×ATR): "
            f"<code>{result.stop_loss:,.{dec}f}</code>\n"
            f"• Mo‘ljal Take-Profit ({config.ATR_TP_MULTIPLIER}×ATR): "
            f"<code>{result.take_profit:,.{dec}f}</code>"
        )

    warning_block = ""
    if result.warning:
        warning_block = (
            f"\n⚠️ <i>Eslatma: {html.escape(result.warning)}</i>\n"
        )

    reasons_block = "\n".join(f"  – {html.escape(r)}" for r in result.reasons[:5])

    ollama_block = ""
    if result.ollama_note:
        ollama_block = f"\n🤖 <b>Lokal AI izohi:</b>\n{html.escape(result.ollama_note)}\n"

    if result.horizons and result.trade_flow is not None:
        tf = result.trade_flow
        if result.confidence_pct >= 62:
            strength_label = "Kuchli ustunlik ✅"
        elif result.confidence_pct >= 56:
            strength_label = "O‘rtacha ustunlik ⚡"
        else:
            strength_label = "Zaif ustunlik ⚠️ (ehtiyot bo‘ling)"

        horizon_lines = []
        for h in result.horizons:
            h_icon = "🟢 BUY " if h.direction == "BUY" else "🔴 SELL"
            star = " ⭐️" if h.minutes == result.best_horizon_minutes else ""
            hist_info = (
                f"rejim: {h.hist_win_rate_pct:.0f}%, 5-bar: {h.knn_win_rate_pct:.0f}%"
                if h.hist_samples >= 10
                else f"5-bar: {h.knn_win_rate_pct:.0f}%"
            )
            horizon_lines.append(
                f"• <b>+{h.minutes} min:</b> {h_icon} (<b>{h.confidence_pct}%</b>) → "
                f"<code>{h.projected_price:,.{dec}f}</code> (<code>{h.expected_return_pct:+.3f}%</code> | "
                f"<i>{hist_info}</i>){star}"
            )
        horizons_block = "\n".join(horizon_lines)

        streak_txt = (
            f"{tf.green_streak} ta ketma-ket yashil"
            if tf.green_streak > 0
            else f"{abs(tf.green_streak)} ta ketma-ket qizil"
            if tf.green_streak < 0
            else "aralash"
        )
        flow_source = "Real buy/sell hajm (Order-Flow)" if tf.has_order_flow else "Shamcha bosimi"
        traj_line = (
            f"🧭 <b>1→5 min yo‘nalish xulosasi:</b> {html.escape(result.trajectory_summary)}\n"
            if result.trajectory_summary
            else ""
        )

        recommendation_section = (
            f"🎯 <b>5 MINUTLIK ASOSIY TAVSIYA:</b> {signal_badge}\n"
            f"{traj_line}"
            f"⏱ <b>Eng aniq kirish muddati:</b> <b>{result.best_horizon_minutes} minutlik</b> "
            f"(Umumiy ishonch: <b>{result.confidence_pct}%</b> — {strength_label})\n"
            f"{reasons_block}\n\n"
            f"⏳ <b>Hozirdan +1, +2, +3, +4, +5 minutlik narx va signal yo‘l xaritasi:</b>\n"
            f"{horizons_block}\n\n"
            f"🕯 <b>Avvalgi minutlik shamchalar va savdo (Trade) oqimi:</b>\n"
            f"• Xaridorlar bosimi (3m / 10m): <b>{tf.buy_pressure_3m_pct:.0f}%</b> / "
            f"<b>{tf.buy_pressure_10m_pct:.0f}%</b> (<i>{flow_source}</i>)\n"
            f"• Savdo faolligi / Hajm: <code>{tf.trades_ratio:.2f}×</code> / <code>{tf.volume_ratio:.2f}×</code>\n"
            f"• Ketma-ket shamlar: {streak_txt}\n"
            f"• Oxirgi shamcha: {html.escape(tf.last_candle_summary)}"
        )
    else:
        bias_text = (
            "🟢 <b>BUY tomon (yengil ustunlik)</b>"
            if result.directional_bias == "BUY"
            else "🔴 <b>SELL tomon (yengil ustunlik)</b>"
        )
        bias_line = (
            f"🧭 <b>Asosiy moyillik:</b> {bias_text}\n"
            if result.signal == "KUTISH"
            else ""
        )
        recommendation_section = (
            f"🎯 <b>Tavsiya:</b> {signal_badge}\n"
            f"{bias_line}"
            f"📌 <b>Ishonch / ehtimollik darajasi:</b> <b>{result.confidence_pct}%</b> "
            f"(ball: <code>{result.score:+.2f}</code>)\n"
            f"{reasons_block}"
        )

    return (
        f"📊 <b>{html.escape(result.asset.label)} — {html.escape(result.timeframe.label)} tahlil</b>\n"
        f"<i>{html.escape(result.timeframe.description)}</i>\n"
        f"Manba: <code>{html.escape(result.source)}</code> | Vaqt: <code>{html.escape(result.last_timestamp)}</code>\n"
        f"{warning_block}\n"
        f"💵 <b>Joriy narx:</b> <code>{result.last_price:,.{dec}f}</code> "
        f"(<code>{result.change_pct:+.2f}%</code>)\n\n"
        f"📈 <b>Bozor holati va trend:</b>\n"
        f"{html.escape(result.trend_summary)}\n\n"
        f"{recommendation_section}\n\n"
        f"🧮 <b>Texnik indikatorlar va statistika:</b>\n"
        f"• EMA{result.timeframe.ema_fast} / EMA{result.timeframe.ema_slow}: "
        f"<code>{result.ema_fast:,.{dec}f}</code> / <code>{result.ema_slow:,.{dec}f}</code>\n"
        f"{sma_line}"
        f"• RSI({result.timeframe.rsi_period}): <code>{result.rsi:.1f}</code> | "
        f"MACD gist.: <code>{result.macd_hist:+.{dec}f}</code>\n"
        f"• Momentum ({result.timeframe.momentum_bars} bar): "
        f"<code>{result.momentum_pct:+.2f}%</code>\n"
        f"• Tarixiy statistika: {sim_text}\n\n"
        f"🧱 <b>Muhim darajalar va volatillik:</b>\n"
        f"• Qo‘llab-quvvatlash (Support): <code>{result.support:,.{dec}f}</code>\n"
        f"• Qarshilik (Resistance): <code>{result.resistance:,.{dec}f}</code>\n"
        f"• Oyna diapazoni (Low / High): "
        f"<code>{result.window_low:,.{dec}f}</code> — <code>{result.window_high:,.{dec}f}</code>\n"
        f"• Volatillik (ATR{result.timeframe.atr_period}): "
        f"<code>{result.atr:,.{dec}f}</code> (<code>{result.atr_pct:.2f}%</code> — <b>{result.volatility_label}</b>)"
        f"{levels_extra}\n"
        f"{ollama_block}\n"
        f"⚠️ <b>Risk ogohlantiruvi:</b> Moliyaviy bozorlarda savdo qilish yuqori zarar xavfi bilan bog‘liq. "
        f"Ushbu tahlil moliyaviy maslahat emas; har bir bitimda albatta <b>Stop-Loss</b> qo‘ying va "
        f"bitta savdoda depozitning {config.DEFAULT_RISK_PER_TRADE_PCT:.1f}% idan ko‘p tavakkal qilmang."
    )

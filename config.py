"""Bot va tahlil moduli uchun markaziy konfiguratsiya."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Telegram Bot Token:
# 1) .env faylida BOT_TOKEN=... ko'rinishida saqlash tavsiya etiladi
# 2) Yoki shu yerga to'g'ridan-to'g'ri yozishingiz mumkin (oshkor qilmang!)
BOT_TOKEN: str = os.getenv("BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN_HERE").strip()


@dataclass(frozen=True)
class AssetConfig:
    """Savdo aktivi (juftlik) sozlamalari."""

    code: str
    label: str
    short_name: str
    yahoo_symbols: tuple[str, ...]
    binance_symbol: str | None
    csv_prefix: str
    decimals: int
    base_price: float


@dataclass(frozen=True)
class TimeframeConfig:
    """Tahlil muddati va indikator parametrlari."""

    code: str
    label: str
    description: str
    yahoo_interval: str
    yahoo_range: str
    binance_interval: str
    binance_limit: int
    ema_fast: int
    ema_slow: int
    sma_trend: int
    rsi_period: int
    atr_period: int
    sr_lookback: int
    momentum_bars: int
    sim_horizon: int
    min_bars: int


# Aktivlar ro'yxati.
# Yangi juftlik qo'shish uchun shu lug'atga yangi AssetConfig qo'shish kifoya —
# bot tugmalari va tahlil mantiqi uni avtomatik tarzda taniydi.
ASSETS: dict[str, AssetConfig] = {
    "XAUUSD": AssetConfig(
        code="XAUUSD",
        label="XAU/USD (Gold)",
        short_name="XAU/USD",
        yahoo_symbols=("GC=F", "XAUUSD=X"),
        binance_symbol="PAXGUSDT",
        csv_prefix="xauusd",
        decimals=2,
        base_price=2650.0,
    ),
    "BTCUSD": AssetConfig(
        code="BTCUSD",
        label="BTC/USD (Bitcoin)",
        short_name="BTC/USD",
        yahoo_symbols=("BTC-USD",),
        binance_symbol="BTCUSDT",
        csv_prefix="btcusd",
        decimals=2,
        base_price=95000.0,
    ),
    # Misol: yangi juftlik qo'shish uchun izohdan chiqarib qo'ying:
    # "EURUSD": AssetConfig(
    #     code="EURUSD",
    #     label="EUR/USD (Euro)",
    #     short_name="EUR/USD",
    #     yahoo_symbols=("EURUSD=X",),
    #     binance_symbol=None,
    #     csv_prefix="eurusd",
    #     decimals=4,
    #     base_price=1.0800,
    # ),
}


# Tahlil muddatlari ro'yxati:
# - "1m" (1 minutlik): tezkor 1 daqiqalik shamchalar va 1-5 daqiqalik skalping tahlili
# - "1d" (1 kunlik): qisqa muddatli 1 soatlik shamchalar (oxirgi ~14 kun)
# - "1M" (1 oylik): kattaroq trend uchun 1 kunlik shamchalar (oxirgi ~1 yil)
TIMEFRAMES: dict[str, TimeframeConfig] = {
    "1m": TimeframeConfig(
        code="1m",
        label="1 minutlik (1–5 min)",
        description="Tezkor skalping (1 daqiqalik shamchalar, oxirgi 500 daqiqa va savdo oqimi)",
        yahoo_interval="1m",
        yahoo_range="1d",
        binance_interval="1m",
        binance_limit=500,
        ema_fast=9,
        ema_slow=21,
        sma_trend=50,
        rsi_period=7,
        atr_period=14,
        sr_lookback=60,
        momentum_bars=5,
        sim_horizon=1,
        min_bars=120,
    ),
    "1d": TimeframeConfig(
        code="1d",
        label="1 kunlik",
        description="Qisqa muddatli (1 soatlik shamchalar, 14 kunlik oyna)",
        yahoo_interval="1h",
        yahoo_range="14d",
        binance_interval="1h",
        binance_limit=336,
        ema_fast=20,
        ema_slow=50,
        sma_trend=100,
        rsi_period=14,
        atr_period=14,
        sr_lookback=48,
        momentum_bars=6,
        sim_horizon=6,
        min_bars=60,
    ),
    "1M": TimeframeConfig(
        code="1M",
        label="1 oylik",
        description="O‘rta muddatli (1 kunlik shamchalar, 1 yillik tarixiy oyna)",
        yahoo_interval="1d",
        yahoo_range="1y",
        binance_interval="1d",
        binance_limit=365,
        ema_fast=20,
        ema_slow=50,
        sma_trend=200,
        rsi_period=14,
        atr_period=14,
        sr_lookback=30,
        momentum_bars=10,
        sim_horizon=10,
        min_bars=70,
    ),
}


# Ma'lumot olish rejimi:
# - "auto": Lokal CSV (agar bo'lsa) -> Jonli API (Binance / Yahoo) -> Zaxira/Test rejimi
# - "live": Faqat internet API -> xatolikda Zaxira/Test rejimi
# - "csv": Faqat data/ papkasidagi CSV fayllardan o'qish
# - "demo": Internetga chiqmasdan zaxira/test ma'lumotlari bilan ishlash
DATA_MODE: str = os.getenv("DATA_MODE", "auto").strip().lower()
HTTP_TIMEOUT: float = float(os.getenv("HTTP_TIMEOUT", "6.0"))
# 1m va tezkor tahlilda savdo hajmi/order-flow (taker buy) ma'lumoti uchun Binance birinchi olinadi
PREFER_BINANCE_FIRST: bool = os.getenv("PREFER_BINANCE_FIRST", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


# Texnik signal va risk boshqaruvi chegaralari
RSI_OVERBOUGHT: float = 70.0
RSI_OVERSOLD: float = 30.0
SIGNAL_SCORE_THRESHOLD: float = 2.0
ATR_SL_MULTIPLIER: float = 1.5
ATR_TP_MULTIPLIER: float = 2.5
DEFAULT_RISK_PER_TRADE_PCT: float = 1.0


# Render.com / bulutli Web Service sozlamalari (lokal ishga tushirishda o'zgartirish shart emas)
PORT: int | None = int(os.getenv("PORT")) if os.getenv("PORT") else None
USE_WEBHOOK: bool = os.getenv("USE_WEBHOOK", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
WEBHOOK_BASE_URL: str = (
    os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or ""
).strip().rstrip("/")
WEBHOOK_PATH: str = os.getenv("WEBHOOK_PATH", "/webhook").strip() or "/webhook"
WEBHOOK_SECRET: str = os.getenv("WEBHOOK_SECRET", "trade-bot-webhook-secret").strip()


# Ixtiyoriy lokal LLM (Ollama) integratsiyasi:
# Yoqish uchun .env da OLLAMA_ENABLED=true qiling va Ollama lokal ishlayotganiga ishonch hosil qiling.
# Eslatma: Ollama faqat Python hisoblab bergan raqamlarga qisqa izoh qo'shadi,
# signallar va raqamlar har doim Python kodida hisoblanadi.
OLLAMA_ENABLED: bool = os.getenv("OLLAMA_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
OLLAMA_URL: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate").strip()
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.1").strip()
OLLAMA_TIMEOUT: float = float(os.getenv("OLLAMA_TIMEOUT", "12.0"))

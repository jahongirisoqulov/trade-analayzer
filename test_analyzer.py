"""analyzer.py va bot.py tugmalari uchun birlik testlari."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import analyzer
import bot
import config


def _make_ohlcv(closes: list[float], spread: float = 0.004) -> pd.DataFrame:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c
        h = max(o, c) * (1.0 + spread)
        l = min(o, c) * (1.0 - spread)
        rows.append(
            {
                "timestamp": start + timedelta(hours=i),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 1000.0 + i,
            }
        )
    return pd.DataFrame(rows)


class AnalyzerTests(unittest.TestCase):
    def test_demo_mode_all_assets_and_timeframes(self) -> None:
        for asset_code in config.ASSETS:
            for tf_code in config.TIMEFRAMES:
                res = asyncio.run(
                    analyzer.analyze_asset(asset_code, tf_code, data_mode="demo")
                )
                self.assertIn(res.signal, ("BUY", "SELL", "KUTISH"))
                self.assertTrue(res.is_fallback)
                self.assertIsNotNone(res.warning)
                self.assertGreater(res.atr, 0.0)
                self.assertGreaterEqual(res.rsi, 0.0)
                self.assertLessEqual(res.rsi, 100.0)
                msg = analyzer.format_analysis_message(res)
                self.assertIn(res.asset.label, msg)
                self.assertIn(res.timeframe.label, msg)
                self.assertIn("Stop-Loss", msg)

    def test_bullish_trend_produces_buy(self) -> None:
        # 3 shamcha o'sish, 2 shamcha kichik korreksiya — sog'lom ko'tariluvchi trend
        closes = [100.0]
        for i in range(1, 180):
            step = -0.003 if (i % 5 in (3, 4)) else 0.0045
            closes.append(closes[-1] * (1.0 + step))
        df = _make_ohlcv(closes)
        ohlcv = analyzer.OHLCVResult(df=df, source="Test Bull")
        res = analyzer.evaluate_indicators(
            ohlcv, config.ASSETS["XAUUSD"], config.TIMEFRAMES["1d"]
        )
        self.assertEqual(res.signal, "BUY")
        self.assertGreaterEqual(res.confidence_pct, 51)
        self.assertLessEqual(res.confidence_pct, 86)
        self.assertIsNotNone(res.stop_loss)
        self.assertIsNotNone(res.take_profit)
        self.assertLess(res.stop_loss, res.last_price)
        self.assertGreater(res.take_profit, res.last_price)

    def test_bearish_trend_produces_sell(self) -> None:
        # 3 shamcha pasayish, 2 shamcha kichik tiklanish — sog'lom pasayuvchi trend
        closes = [200.0]
        for i in range(1, 180):
            step = 0.003 if (i % 5 in (3, 4)) else -0.0045
            closes.append(closes[-1] * (1.0 + step))
        df = _make_ohlcv(closes)
        ohlcv = analyzer.OHLCVResult(df=df, source="Test Bear")
        res = analyzer.evaluate_indicators(
            ohlcv, config.ASSETS["BTCUSD"], config.TIMEFRAMES["1d"]
        )
        self.assertEqual(res.signal, "SELL")
        self.assertGreaterEqual(res.confidence_pct, 51)
        self.assertLessEqual(res.confidence_pct, 86)
        self.assertIsNotNone(res.stop_loss)
        self.assertIsNotNone(res.take_profit)
        self.assertGreater(res.stop_loss, res.last_price)
        self.assertLess(res.take_profit, res.last_price)

    def test_sideways_produces_kutish(self) -> None:
        closes = [100.0 + 1.5 * np.sin(i / 2.5) for i in range(180)]
        df = _make_ohlcv(closes, spread=0.008)
        ohlcv = analyzer.OHLCVResult(df=df, source="Test Flat")
        res = analyzer.evaluate_indicators(
            ohlcv, config.ASSETS["XAUUSD"], config.TIMEFRAMES["1d"]
        )
        self.assertEqual(res.signal, "KUTISH")
        self.assertIsNone(res.stop_loss)
        self.assertIsNone(res.take_profit)

    def test_csv_provider_and_missing_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            closes = [2500.0 + i * 0.5 for i in range(120)]
            df = _make_ohlcv(closes)
            csv_path = tmp_dir / "xauusd_1d.csv"
            df.to_csv(csv_path, index=False)

            res = asyncio.run(
                analyzer.analyze_asset(
                    "XAUUSD", "1d", data_mode="csv", data_dir=tmp_dir
                )
            )
            self.assertFalse(res.is_fallback)
            self.assertIn("xauusd_1d.csv", res.source)

            missing_res = asyncio.run(
                analyzer.analyze_asset(
                    "BTCUSD", "1d", data_mode="csv", data_dir=tmp_dir
                )
            )
            self.assertTrue(missing_res.is_fallback)
            self.assertIn("topilmadi", missing_res.warning or "")

    def test_bot_keyboards_match_config(self) -> None:
        asset_kb = bot.build_assets_keyboard()
        asset_labels = [btn.text for row in asset_kb.inline_keyboard for btn in row]
        self.assertEqual(asset_labels, [a.label for a in config.ASSETS.values()])

        tf_kb = bot.build_timeframes_keyboard("XAUUSD")
        tf_labels = [
            btn.text
            for row in tf_kb.inline_keyboard[:-1]
            for btn in row
        ]
        self.assertEqual(tf_labels, [t.label for t in config.TIMEFRAMES.values()])

    def test_1m_horizons_and_trade_flow(self) -> None:
        res = asyncio.run(analyzer.analyze_asset("XAUUSD", "1m", data_mode="demo"))
        self.assertIn(res.signal, ("BUY", "SELL"))
        self.assertIsNotNone(res.trade_flow)
        self.assertIsNotNone(res.trajectory_summary)
        self.assertEqual([h.minutes for h in res.horizons], [1, 2, 3, 4, 5])
        self.assertIn(res.best_horizon_minutes, (1, 2, 3, 4, 5))
        for h in res.horizons:
            self.assertGreater(h.projected_price, 0.0)
            self.assertGreaterEqual(h.knn_win_rate_pct, 0.0)
            self.assertLessEqual(h.knn_win_rate_pct, 100.0)
        msg = analyzer.format_analysis_message(res)
        self.assertIn("5 MINUTLIK ASOSIY TAVSIYA", msg)
        self.assertIn("+1, +2, +3, +4, +5 minutlik", msg)
        self.assertIn("savdo (Trade) oqimi", msg)

    def test_render_health_web_app(self) -> None:
        from aiohttp.test_utils import TestClient, TestServer

        async def _check() -> None:
            app = bot.create_web_app(use_webhook=False)
            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/health")
                self.assertEqual(resp.status, 200)
                self.assertEqual(await resp.text(), "OK")

        asyncio.run(_check())


if __name__ == "__main__":
    unittest.main()

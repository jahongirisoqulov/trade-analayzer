"""Shaxsiy Telegram trading tahlil boti (aiogram v3)."""

from __future__ import annotations

import asyncio
import html
import logging
import sys

from aiohttp import web
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application

import config
from analyzer import analyze_asset, format_analysis_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

router = Router()


def build_assets_keyboard() -> InlineKeyboardMarkup:
    """config.ASSETS asosida aktiv tanlash inline tugmalarini yasaydi."""
    rows = [
        [InlineKeyboardButton(text=asset.label, callback_data=f"asset:{asset.code}")]
        for asset in config.ASSETS.values()
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_timeframes_keyboard(asset_code: str) -> InlineKeyboardMarkup:
    """Tanlangan aktiv uchun tahlil muddati inline tugmalarini yasaydi."""
    rows: list[list[InlineKeyboardButton]] = []
    other_tfs: list[InlineKeyboardButton] = []
    for tf in config.TIMEFRAMES.values():
        btn = InlineKeyboardButton(
            text=tf.label,
            callback_data=f"tf:{asset_code}:{tf.code}",
        )
        if tf.code == "1m":
            rows.append([btn])
        else:
            other_tfs.append(btn)

    if other_tfs:
        rows.append(other_tfs)
    rows.append([InlineKeyboardButton(text="⬅️ Ortga (aktivlar)", callback_data="new_analysis")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_result_keyboard(asset_code: str, tf_code: str) -> InlineKeyboardMarkup:
    """Tahlil natijasi ostidagi boshqaruv tugmalarini yasaydi."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🔄 Qayta tahlil",
                    callback_data=f"tf:{asset_code}:{tf_code}",
                ),
                InlineKeyboardButton(
                    text="⏱ Boshqa muddat",
                    callback_data=f"asset:{asset_code}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📊 Yangi tahlil",
                    callback_data="new_analysis",
                )
            ],
        ]
    )


def _start_prompt_text() -> str:
    return (
        "👋 <b>Shaxsiy Trading Tahlil Botiga xush kelibsiz!</b>\n\n"
        "Tahlil qilish uchun quyidagi aktivlardan birini tanlang:"
    )


async def _safe_edit_text(
    message: Message,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Xabarni tahrirlaydi; matn o'zgarmagan bo'lsa xatolik chiqarmaydi."""
    try:
        await message.edit_text(text=text, reply_markup=reply_markup)
    except TelegramBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return
        raise


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """/start buyrug'iga javoban aktiv tanlash menyusini chiqaradi."""
    await message.answer(
        text=_start_prompt_text(),
        reply_markup=build_assets_keyboard(),
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    """/help buyrug'i uchun qisqa yo'riqnoma."""
    help_text = (
        "ℹ️ <b>Botdan foydalanish tartibi:</b>\n"
        "1. Aktivni tanlang (masalan, XAU/USD yoki BTC/USD).\n"
        "2. Tahlil muddatini tanlang: <b>1 minutlik (1–5 min)</b>, <b>1 kunlik</b> yoki <b>1 oylik</b>.\n"
        "3. <b>1 minutlik</b> rejimda bot avvalgi 500 ta 1-daqiqalik shamcha va real savdo hajmi "
        "(order-flow) ni tahlil qilib, <b>1, 2, 3, 4, 5 minut</b> uchun alohida <b>BUY / SELL</b> "
        "ehtimolligi va eng kuchli muddatni chiqarib beradi.\n\n"
        "Boshlash uchun /start yuboring yoki quyidagi tugmani bosing."
    )
    keyboard = InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="📊 Yangi tahlil", callback_data="new_analysis")]
        ]
    )
    await message.answer(text=help_text, reply_markup=keyboard)


@router.callback_query(F.data == "new_analysis")
async def cb_new_analysis(callback: CallbackQuery) -> None:
    """'Yangi tahlil' yoki 'Ortga' tugmasi bosilganda aktivlar ro'yxatini ko'rsatadi."""
    await callback.answer()
    if callback.message:
        await _safe_edit_text(
            callback.message,
            text=_start_prompt_text(),
            reply_markup=build_assets_keyboard(),
        )


@router.callback_query(F.data.startswith("asset:"))
async def cb_select_asset(callback: CallbackQuery) -> None:
    """Aktiv tanlanganda muddat tanlash tugmalarini chiqaradi."""
    asset_code = callback.data.split(":", 1)[1]
    asset = config.ASSETS.get(asset_code)
    if asset is None:
        await callback.answer("Noma'lum aktiv tanlandi.", show_alert=True)
        return

    await callback.answer()
    text = (
        f"📌 Tanlangan aktiv: <b>{asset.label}</b>\n\n"
        "Endi tahlil muddatini tanlang:"
    )
    if callback.message:
        await _safe_edit_text(
            callback.message,
            text=text,
            reply_markup=build_timeframes_keyboard(asset_code),
        )


@router.callback_query(F.data.startswith("tf:"))
async def cb_run_analysis(callback: CallbackQuery) -> None:
    """Tanlangan aktiv va muddat bo'yicha texnik tahlilni bajaradi."""
    parts = callback.data.split(":")
    if len(parts) != 3:
        await callback.answer("Noto'g'ri so'rov formati.", show_alert=True)
        return

    _, asset_code, tf_code = parts
    asset = config.ASSETS.get(asset_code)
    tf = config.TIMEFRAMES.get(tf_code)
    if asset is None or tf is None:
        await callback.answer("Aktiv yoki muddat topilmadi.", show_alert=True)
        return

    await callback.answer("Tahlil boshlandi...")

    if callback.message:
        await _safe_edit_text(
            callback.message,
            text=f"⏳ <b>{asset.label}</b> ({tf.label}) uchun bozor ma’lumotlari olinmoqda va tahlil qilinmoqda...",
        )

    try:
        result = await analyze_asset(asset_code, tf_code)
        report = format_analysis_message(result)
        markup = build_result_keyboard(asset_code, tf_code)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Tahlil jarayonida kutilmagan xatolik:")
        report = (
            "❌ <b>Tahlil vaqtida xatolik yuz berdi.</b>\n"
            f"Tafsilot: <code>{html.escape(str(exc))}</code>\n\n"
            "Iltimos, birozdan so‘ng qayta urinib ko‘ring."
        )
        markup = build_timeframes_keyboard(asset_code)

    if callback.message:
        await _safe_edit_text(
            callback.message,
            text=report,
            reply_markup=markup,
        )


async def _health_handler(_request: web.Request) -> web.Response:
    """Render.com Web Service uchun health-check javobi."""
    return web.Response(text="OK", status=200)


def create_web_app(
    bot: Bot | None = None,
    dp: Dispatcher | None = None,
    use_webhook: bool = False,
) -> web.Application:
    """Render.com uchun HTTP health-check (va ixtiyoriy webhook) ilovasini yaratadi."""
    app = web.Application()
    app.router.add_get("/", _health_handler)
    app.router.add_get("/health", _health_handler)

    if use_webhook and bot is not None and dp is not None:
        handler = SimpleRequestHandler(
            dispatcher=dp,
            bot=bot,
            secret_token=config.WEBHOOK_SECRET,
        )
        handler.register(app, path=config.WEBHOOK_PATH)
        setup_application(app, dp, bot=bot)

    return app


async def main() -> None:
    """Botni lokal polling yoki Render Web Service rejimida ishga tushiradi."""
    if not config.BOT_TOKEN or config.BOT_TOKEN == "YOUR_TELEGRAM_BOT_TOKEN_HERE":
        logger.error(
            "BOT_TOKEN topilmadi! .env fayliga yoki config.py ichiga @BotFather tokenini kiriting."
        )
        sys.exit(1)

    bot = Bot(
        token=config.BOT_TOKEN,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(router)

    use_webhook = bool(config.PORT and config.USE_WEBHOOK and config.WEBHOOK_BASE_URL)
    runner: web.AppRunner | None = None

    try:
        if config.PORT is not None:
            app = create_web_app(bot=bot, dp=dp, use_webhook=use_webhook)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, host="0.0.0.0", port=config.PORT)
            await site.start()
            logger.info("HTTP server 0.0.0.0:%d portida ishga tushdi.", config.PORT)

        if use_webhook:
            webhook_url = f"{config.WEBHOOK_BASE_URL}{config.WEBHOOK_PATH}"
            await bot.set_webhook(
                url=webhook_url,
                secret_token=config.WEBHOOK_SECRET,
                drop_pending_updates=True,
            )
            logger.info("Bot Render Webhook rejimida ishga tushdi: %s", webhook_url)
            await asyncio.Event().wait()
        else:
            logger.info("Bot polling rejimida ishga tushmoqda...")
            await bot.delete_webhook(drop_pending_updates=True)
            await dp.start_polling(bot)
    finally:
        if runner is not None:
            await runner.cleanup()
        await bot.session.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot foydalanuvchi tomonidan to'xtatildi.")

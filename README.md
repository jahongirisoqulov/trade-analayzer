# Shaxsiy Telegram Trading Tahlil Boti

Ushbu bot **Python** (`aiogram` v3) asosida yozilgan bo‘lib, hech qanday pullik bulutli server talab qilmasdan to‘g‘ridan-to‘g‘ri sizning kompyuteringizda lokal ishlaydi.

Bot **XAU/USD (Gold)** va **BTC/USD (Bitcoin)** (hamda keyinchalik qo‘shiladigan boshqa juftliklar) uchun **1 kunlik** va **1 oylik** tahlillarni bajaradi. Barcha indikatorlar, tarixiy o‘xshashlik statistikasi va **BUY / SELL / KUTISH** signallari to‘liq Python kodi ichida matematik va statistik qoidalar asosida hisoblanadi.

---

## Loyiha tuzilmasi

- `bot.py` — Telegram buyruqlari (`/start`, `/help`) va inline tugmalar oqimi
- `analyzer.py` — modulli OHLCV ma’lumot yuklovchi (CSV / Yahoo Finance / Binance / Demo fallback), texnik indikatorlar (EMA, SMA, RSI, ATR, MACD, S/R, momentum), tarixiy statistika va signal mantiqi
- `config.py` — bot tokeni, aktivlar ro‘yxati, tahlil muddatlari, risk va ixtiyoriy Ollama sozlamalari
- `requirements.txt` — zarur Python kutubxonalari
- `.env.example` — muhit o‘zgaruvchilari namunasi
- `README.md` — o‘rnatish va ishga tushirish qo‘llanmasi

---

## 1. Kutubxonalarni o‘rnatish

Kompyuteringizda **Python 3.10+** o‘rnatilgan bo‘lishi kerak. Loyiha papkasida terminalni ochib, virtual muhit yarating va kutubxonalarni o‘rnating:

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 2. `@BotFather` dan token olish va sozlash

1. Telegramda [@BotFather](https://t.me/BotFather) botini oching.
2. `/newbot` buyrug‘ini yuboring.
3. Bot uchun nom (masalan, `Mening Trading Tahlil Botim`) va username (oxiri `bot` bilan tugashi shart, masalan, `my_trading_tahlil_bot`) kiriting.
4. `@BotFather` sizga bergan HTTP API tokenni nusxalang (ko‘rinishi: `1234567890:AAH...`).
5. Loyiha papkasida `.env.example` faylidan nusxa olib `.env` fayl yarating:

**macOS / Linux:**
```bash
cp .env.example .env
```

**Windows:**
```powershell
copy .env.example .env
```

6. `.env` faylini ochib, `BOT_TOKEN=` qatoriga tokeningizni qo‘ying:
```env
BOT_TOKEN=1234567890:AAH_sizning_haqiqiy_tokeningiz
DATA_MODE=auto
OLLAMA_ENABLED=false
```
*(Xohlasangiz tokenni to‘g‘ridan-to‘g‘ri `config.py` dagi `BOT_TOKEN` o‘zgaruvchisiga ham yozishingiz mumkin, lekin `.env` xavfsizroq.)*

---

## 3. Botni kompyuterda ishga tushirish

Terminalda (virtual muhit faollashtirilgan holda) quyidagi buyruqni bering:

```bash
python3 bot.py
```

Agar hammasi to‘g‘ri bo‘lsa, terminalda `Bot lokal rejimda ishga tushmoqda...` yozuvi chiqadi. Endi Telegramda o‘z botingizni ochib `/start` bosing!

Botni to‘xtatish uchun terminalda `Ctrl + C` bosing.

---

## 4. Ma’lumot manbalari va zaxira (CSV / Test) rejimi

`analyzer.py` modulli tuzilgan bo‘lib, `DATA_MODE=auto` holatida ma’lumotlarni quyidagi tartibda oladi:

1. **Lokal CSV (ixtiyoriy):** Agar `data/` papkasida `xauusd_1d.csv`, `xauusd_1M.csv`, `btcusd_1d.csv` yoki `btcusd.csv` kabi fayllar bo‘lsa (`timestamp,open,high,low,close,volume` ustunlari bilan), avval shundan o‘qiydi.
2. **Yahoo Finance (bepul, API kalitsiz):** Asosiy jonli ma’lumot manbai (`GC=F` / `XAUUSD=X`, `BTC-USD`).
3. **Binance Public API (bepul, API kalitsiz):** Yahoo vaqtincha javob bermasa zaxira jonli manba (`PAXGUSDT`, `BTCUSDT`).
4. **Zaxira / Test rejimi:** Internet uzilganda yoki API vaqtincha ishlamaganda bot to‘xtab qolmaydi — deterministik demo OHLCV ma’lumotlari bilan tahlil chiqaradi va xabarning boshida bu haqda aniq ogohlantirish ko‘rsatadi.

Internetga chiqmasdan tekshirish uchun `.env` faylida `DATA_MODE=demo` qilib qo‘yishingiz mumkin.

---

## 5. Yangi aktiv (juftlik) qo‘shish

`config.py` ichidagi `ASSETS` lug‘atiga yangi `AssetConfig` qo‘shish kifoya (masalan, `EURUSD`, `ETHUSD`). `bot.py` dagi tugmalar va `analyzer.py` dagi tahlil avtomatik tarzda yangi aktivni qo‘llab-quvvatlaydi.

---

## 6. Ixtiyoriy lokal LLM (Ollama) ulash

Agar kompyuteringizda [Ollama](https://ollama.com/) o‘rnatilgan bo‘lsa, botga hisoblangan indikatorlar bo‘yicha qisqa 2 gaplik matnli izoh qo‘shish mumkin:

1. Ollama ni ishga tushiring va model yuklang (masalan: `ollama run llama3.1`).
2. `.env` faylida:
   ```env
   OLLAMA_ENABLED=true
   OLLAMA_MODEL=llama3.1
   ```
   qilib qo‘ying. Ollama o‘chirilgan bo‘lsa ham bot asosiy Python tahlilini muammosiz chiqaraveradi.

---

## 7. Render.com tekin Web Service ga joylash

Kod Render.com ning tekin **Web Service** (512 MB RAM) tarifi uchun ham tayyorlangan:
- [render.yaml](render.yaml) fayli bilan birga keladi (`PYTHON_VERSION=3.12.8`, `healthCheckPath=/health`).
- `PORT` muhit o‘zgaruvchisi berilganda [bot.py](bot.py) avtomatik ravishda `/` va `/health` HTTP endpointini ochadi.
- `USE_WEBHOOK=true` bo‘lsa, Render avtomatik beradigan `RENDER_EXTERNAL_URL` orqali Telegram Webhook rejimida ishlaydi.

**Qisqa tartib:**
1. Loyihani GitHub repository ga yuklang (`.env` fayli `.gitignore` da bo‘lgani uchun GitHub ga chiqmaydi).
2. Render.com da **New + → Web Service** (yoki **Blueprint**) ni tanlab GitHub repongizni ulang:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python -u bot.py`
   - **Instance Type:** `Free`
3. **Environment Variables** bo‘limiga qo‘shing:
   - `PYTHON_VERSION` = `3.12.8`
   - `BOT_TOKEN` = `@BotFather` tokeningiz
   - `DATA_MODE` = `auto`
   - `USE_WEBHOOK` = `true`
   - `WEBHOOK_SECRET` = ixtiyoriy maxfiy matn (masalan, uzun tasodifiy so‘z)
4. **Muhim:** Render da ishga tushirishdan oldin kompyuteringizdagi lokal `bot.py` ni to‘xtating (bitta token bir vaqtda faqat bitta joyda ishlashi kerak).
5. *Eslatma:* Render tekin Web Service 15 daqiqa trafik bo‘lmasa uxlab qoladi. `USE_WEBHOOK=true` da foydalanuvchi xabar yuborganda Render uyg‘onadi (birinchi javob 15–40 soniya olishi mumkin); umuman uxlamasligi uchun bepul UptimeRobot orqali `https://<sizning-app>.onrender.com/health` manziliga har 5–10 daqiqada ping qo‘yishingiz mumkin.

---

## Risk ogohlantiruvi

Ushbu bot faqat texnik tahlil va o‘quv/shaxsiy yordamchi vosita sifatida yaratilgan. Savdoda har doim zarar xavfi mavjud — har bir bitimda Stop-Loss ishlating va kapital boshqaruviga rioya qiling.

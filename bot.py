#!/usr/bin/env python3
"""
Bitcoin price alert bot -> Email, WhatsApp (CallMeBot) and/or Telegram, with statistical analysis
and an optional AI write-up (Claude API).

Modes:
  python bot.py --mode check    # normal run: check price, alert if a target was crossed
  python bot.py --mode test     # send a test message now (current price + full analysis)
  python bot.py --mode check --dry-run   # print instead of sending, don't save state

Secrets (environment variables) - set the channels you want, at least one:
  EMAIL_USER          your Gmail address (sender)
  EMAIL_PASSWORD      Gmail App Password (16 characters)
  EMAIL_TO            optional - recipient (default: EMAIL_USER)
  EMAIL_SMTP_HOST / EMAIL_SMTP_PORT  optional - default smtp.gmail.com / 465
  CALLMEBOT_PHONE     e.g. +972501234567
  CALLMEBOT_APIKEY    the key CallMeBot sent you on WhatsApp
  TELEGRAM_BOT_TOKEN  from @BotFather (alternative or addition to WhatsApp)
  TELEGRAM_CHAT_ID    your chat id with the bot
  ANTHROPIC_API_KEY   optional - enables the AI analysis
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
STATE_PATH = ROOT / "state.json"
TZ = ZoneInfo("Asia/Jerusalem")
HTTP_TIMEOUT = 20
UA = {"User-Agent": "btc-alert-bot/1.0"}


# ----------------------------------------------------------------------------
# Data sources
# ----------------------------------------------------------------------------

def fetch_price():
    """Current BTC/USD price. Tries Kraken, then Coinbase, then CoinGecko."""
    errors = []
    try:
        r = requests.get("https://api.kraken.com/0/public/Ticker",
                         params={"pair": "XBTUSD"}, headers=UA, timeout=HTTP_TIMEOUT)
        j = r.json()
        if j.get("error"):
            raise RuntimeError(j["error"])
        pair = next(iter(j["result"].values()))
        return float(pair["c"][0]), "Kraken"
    except Exception as e:  # noqa: BLE001
        errors.append(f"Kraken: {e}")
    try:
        r = requests.get("https://api.coinbase.com/v2/prices/BTC-USD/spot",
                         headers=UA, timeout=HTTP_TIMEOUT)
        return float(r.json()["data"]["amount"]), "Coinbase"
    except Exception as e:  # noqa: BLE001
        errors.append(f"Coinbase: {e}")
    try:
        r = requests.get("https://api.coingecko.com/api/v3/simple/price",
                         params={"ids": "bitcoin", "vs_currencies": "usd"},
                         headers=UA, timeout=HTTP_TIMEOUT)
        return float(r.json()["bitcoin"]["usd"]), "CoinGecko"
    except Exception as e:  # noqa: BLE001
        errors.append(f"CoinGecko: {e}")
    raise RuntimeError("Could not fetch price: " + " | ".join(errors))


def fetch_daily_history():
    """
    ~2 years of daily candles (completed days only).
    Returns dict with lists: closes, highs, lows (oldest -> newest).
    """
    try:
        r = requests.get("https://api.kraken.com/0/public/OHLC",
                         params={"pair": "XBTUSD", "interval": 1440},
                         headers=UA, timeout=HTTP_TIMEOUT)
        j = r.json()
        if j.get("error"):
            raise RuntimeError(j["error"])
        key = next(k for k in j["result"] if k != "last")
        candles = j["result"][key][:-1]  # last candle = today, not yet closed
        return {
            "closes": [float(c[4]) for c in candles],
            "highs": [float(c[2]) for c in candles],
            "lows": [float(c[3]) for c in candles],
            "source": "Kraken",
        }
    except Exception as e:  # noqa: BLE001
        print(f"[warn] Kraken history failed: {e}; trying CoinGecko", file=sys.stderr)
    r = requests.get("https://api.coingecko.com/api/v3/coins/bitcoin/market_chart",
                     params={"vs_currency": "usd", "days": 365, "interval": "daily"},
                     headers=UA, timeout=HTTP_TIMEOUT)
    prices = [float(p[1]) for p in r.json()["prices"]][:-1]
    return {"closes": prices, "highs": prices, "lows": prices, "source": "CoinGecko"}


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------

def sma_series(values, n):
    out = [None] * len(values)
    s = 0.0
    for i, v in enumerate(values):
        s += v
        if i >= n:
            s -= values[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


def ema_series(values, n):
    k = 2 / (n + 1)
    out = []
    prev = None
    for v in values:
        prev = v if prev is None else v * k + prev * (1 - k)
        out.append(prev)
    return out


def rsi_series(closes, n=14):
    """Wilder's RSI for every day (None until enough data)."""
    out = [None] * len(closes)
    if len(closes) <= n:
        return out
    gains, losses = [], []
    for i in range(1, n + 1):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    avg_g, avg_l = sum(gains) / n, sum(losses) / n

    def rsi(g, l):
        if l == 0:
            return 100.0
        return 100 - 100 / (1 + g / l)

    out[n] = rsi(avg_g, avg_l)
    for i in range(n + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        avg_g = (avg_g * (n - 1) + max(d, 0)) / n
        avg_l = (avg_l * (n - 1) + max(-d, 0)) / n
        out[i] = rsi(avg_g, avg_l)
    return out


def percentile(sorted_vals, p):
    """Linear-interpolated percentile, p in [0, 100]."""
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def pct(a, b):
    """% change from b to a."""
    return (a / b - 1) * 100


def rsi_bucket(v):
    if v < 30:
        return "<30"
    if v < 50:
        return "30-50"
    if v < 70:
        return "50-70"
    return ">=70"


def compute_stats(hist, price):
    closes = hist["closes"]
    highs, lows = hist["highs"], hist["lows"]
    # Treat the live price as "today" for indicator purposes
    series = closes + [price]
    n = len(series)

    def ret(days):
        return round(pct(price, series[-1 - days]), 2) if n > days else None

    sma20 = sma_series(series, 20)
    sma50 = sma_series(series, 50)
    sma200 = sma_series(series, 200)
    rsi = rsi_series(series, 14)

    ema12, ema26 = ema_series(series, 12), ema_series(series, 26)
    macd_line = [a - b for a, b in zip(ema12, ema26)]
    signal = ema_series(macd_line, 9)
    macd_hist = macd_line[-1] - signal[-1]

    last20 = series[-20:]
    bb_mid = statistics.fmean(last20)
    bb_sd = statistics.pstdev(last20)
    bb_up, bb_lo = bb_mid + 2 * bb_sd, bb_mid - 2 * bb_sd
    pct_b = (price - bb_lo) / (bb_up - bb_lo) if bb_up != bb_lo else 0.5

    log_rets = [math.log(series[i] / series[i - 1]) for i in range(1, n)]
    vol30 = statistics.pstdev(log_rets[-30:]) * math.sqrt(365)
    vol90 = statistics.pstdev(log_rets[-90:]) * math.sqrt(365)

    # ATR(14) as % of price
    trs = []
    for i in range(1, len(closes)):
        trs.append(max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1])))
    atr14 = statistics.fmean(trs[-14:]) if trs else None

    window_high = max(highs + [price])
    window_low = min(lows + [price])
    high_30 = max(highs[-30:] + [price])
    low_30 = min(lows[-30:] + [price])

    # --- Historical forward-return distributions (all overlapping windows) ---
    def forward_dist(h):
        rets = [series[i + h] / series[i] - 1 for i in range(0, n - h)]
        rets.sort()
        if not rets:
            return None
        return {
            "samples": len(rets),
            "pct_up": round(100 * sum(r > 0 for r in rets) / len(rets), 1),
            "p10": round(100 * percentile(rets, 10), 2),
            "p25": round(100 * percentile(rets, 25), 2),
            "p50": round(100 * percentile(rets, 50), 2),
            "p75": round(100 * percentile(rets, 75), 2),
            "p90": round(100 * percentile(rets, 90), 2),
            "price_p10": round(price * (1 + percentile(rets, 10))),
            "price_p25": round(price * (1 + percentile(rets, 25))),
            "price_p50": round(price * (1 + percentile(rets, 50))),
            "price_p75": round(price * (1 + percentile(rets, 75))),
            "price_p90": round(price * (1 + percentile(rets, 90))),
        }

    # --- Conditional: past days in a similar state (trend regime + RSI bucket) ---
    regime_now = "above_sma200" if sma200[-1] and price > sma200[-1] else "below_sma200"
    bucket_now = rsi_bucket(rsi[-1]) if rsi[-1] is not None else None

    def similar_dist(h):
        matched_full, matched_regime = [], []
        for i in range(0, n - h):
            if sma200[i] is None or rsi[i] is None:
                continue
            reg = "above_sma200" if series[i] > sma200[i] else "below_sma200"
            if reg != regime_now:
                continue
            r = series[i + h] / series[i] - 1
            matched_regime.append(r)
            if rsi_bucket(rsi[i]) == bucket_now:
                matched_full.append(r)
        use, basis = (matched_full, "same trend regime + same RSI range") \
            if len(matched_full) >= 20 else (matched_regime, "same trend regime only (too few RSI matches)")
        if len(use) < 10:
            return None
        use.sort()
        return {
            "basis": basis,
            "samples": len(use),
            "pct_up": round(100 * sum(r > 0 for r in use) / len(use), 1),
            "p10": round(100 * percentile(use, 10), 2),
            "p50": round(100 * percentile(use, 50), 2),
            "p90": round(100 * percentile(use, 90), 2),
        }

    def vol_band(days):
        s = vol30 * math.sqrt(days / 365)
        return {"low_1sd": round(price * math.exp(-s)), "high_1sd": round(price * math.exp(s)),
                "low_2sd": round(price * math.exp(-2 * s)), "high_2sd": round(price * math.exp(2 * s))}

    return {
        "price_usd": round(price, 2),
        "history_days": len(closes),
        "history_source": hist["source"],
        "returns_pct": {"1d": ret(1), "7d": ret(7), "30d": ret(30), "90d": ret(90), "365d": ret(365)},
        "moving_averages": {
            "sma20": round(sma20[-1]) if sma20[-1] else None,
            "sma50": round(sma50[-1]) if sma50[-1] else None,
            "sma200": round(sma200[-1]) if sma200[-1] else None,
            "dist_from_sma50_pct": round(pct(price, sma50[-1]), 2) if sma50[-1] else None,
            "dist_from_sma200_pct": round(pct(price, sma200[-1]), 2) if sma200[-1] else None,
            "sma50_above_sma200": (sma50[-1] > sma200[-1]) if sma50[-1] and sma200[-1] else None,
        },
        "rsi14": round(rsi[-1], 1) if rsi[-1] is not None else None,
        "macd": {"macd": round(macd_line[-1]), "signal": round(signal[-1]), "histogram": round(macd_hist)},
        "bollinger20": {"upper": round(bb_up), "lower": round(bb_lo), "percent_b": round(pct_b, 2)},
        "volatility_annualized_pct": {"30d": round(vol30 * 100, 1), "90d": round(vol90 * 100, 1)},
        "atr14_pct_of_price": round(100 * atr14 / price, 2) if atr14 else None,
        "range": {
            "high_in_history": round(window_high), "low_in_history": round(window_low),
            "dist_from_high_pct": round(pct(price, window_high), 2),
            "high_30d": round(high_30), "low_30d": round(low_30),
        },
        "forward_returns_all_history": {"7d": forward_dist(7), "30d": forward_dist(30)},
        "current_state": {"trend_regime": regime_now, "rsi_range": bucket_now},
        "forward_returns_similar_state": {"7d": similar_dist(7), "30d": similar_dist(30)},
        "volatility_bands": {"7d": vol_band(7), "30d": vol_band(30)},
    }


# ----------------------------------------------------------------------------
# Message building
# ----------------------------------------------------------------------------

def usd(x):
    return f"${x:,.0f}"


def signed(x):
    return "—" if x is None else f"{x:+.1f}%"


def header_text(price, alert, stats):
    now = datetime.now(TZ).strftime("%d/%m/%Y %H:%M")
    if alert is None:
        title = "🧪 *הודעת בדיקה – בוט הביטקוין פועל*"
        line = ""
    else:
        word = "עלה מעל" if alert["direction"] == "above" else "ירד מתחת"
        emoji = "🚀" if alert["direction"] == "above" else "🔻"
        title = f"{emoji} *התראת ביטקוין*"
        line = f"המחיר {word} היעד שלך: *{usd(alert['price'])}*\n"
    return (f"{title}\n{line}"
            f"מחיר נוכחי: *{usd(price)}* (24ש׳: {signed(stats['returns_pct']['1d'])})\n"
            f"🕒 {now} שעון ישראל")


def stats_text(s):
    """Plain statistical summary in Hebrew (used when AI is off or fails)."""
    ma, r = s["moving_averages"], s["returns_pct"]
    lines = ["", "📊 *נתונים*",
             f"• שינוי: 7 ימים {signed(r['7d'])} | 30 יום {signed(r['30d'])} | 90 יום {signed(r['90d'])}"]
    if ma["sma200"]:
        lines.append(f"• ממוצע 50 יום {usd(ma['sma50'])} ({signed(ma['dist_from_sma50_pct'])}), "
                     f"ממוצע 200 יום {usd(ma['sma200'])} ({signed(ma['dist_from_sma200_pct'])})")
    if s["rsi14"] is not None:
        tag = " – קנוי-יתר" if s["rsi14"] >= 70 else (" – מכור-יתר" if s["rsi14"] < 30 else "")
        lines.append(f"• RSI(14): {s['rsi14']}{tag}")
    lines.append(f"• תנודתיות שנתית (30 יום): {s['volatility_annualized_pct']['30d']}%")
    lines.append(f"• מרחק מהשיא של {s['history_days']} הימים האחרונים: {signed(s['range']['dist_from_high_pct'])}")

    lines += ["", "📈📉 *טווחים לפי ההיסטוריה*"]
    for h, name in (("7d", "שבוע"), ("30d", "חודש")):
        d = s["forward_returns_all_history"][h]
        if d:
            lines.append(f"• {name}: ב-80% מהמקרים – בין {usd(d['price_p10'])} ל-{usd(d['price_p90'])} "
                         f"(חציון {usd(d['price_p50'])}; עלייה ב-{d['pct_up']}% מהמקרים)")
    sim = s["forward_returns_similar_state"]["30d"]
    if sim:
        lines.append(f"• במצבים דומים בעבר (n={sim['samples']}): אחרי 30 יום המחיר היה גבוה יותר "
                     f"ב-{sim['pct_up']}% מהמקרים, חציון {signed(sim['p50'])}")
    return "\n".join(lines)


DISCLAIMER = "⚠️ ניתוח סטטיסטי של נתוני עבר בלבד – לא תחזית ולא ייעוץ השקעות."

AI_SYSTEM_PROMPT = """אתה אנליסט כמותי. תקבל JSON עם נתונים סטטיסטיים על ביטקוין שחושבו בקוד מנתוני מחיר אמיתיים.
כתוב ניתוח קצר בעברית להודעת וואטסאפ, שמתבסס אך ורק על המספרים שקיבלת.

כללים:
- אל תמציא נתונים, חדשות, אירועים או מספרים שאינם ב-JSON. אין לך גישה לחדשות.
- אל תיתן המלצת קנייה/מכירה. תאר מה הנתונים מראים, לא מה כדאי לעשות.
- כשאתה מדבר על "כמה עוד יכול לעלות/לרדת", השתמש בטווחים מההתפלגות ההיסטורית (אחוזונים) ומרצועות התנודתיות, ונסח אותם כ"בעבר, במצבים כאלה..." ולא כוודאות.
- ציין במפורש אם הנתונים מעורבים או סותרים.
- פורמט וואטסאפ: *הדגשה* בכוכבית אחת, שורות קצרות, אימוג'י מעטים. בלי כותרות #, בלי טבלאות.
- אורך: עד 900 תווים.

מבנה:
1. *תמונת מצב* – 2-3 משפטים: מגמה (ממוצעים נעים), מומנטום (RSI, MACD), תנודתיות.
2. *פוטנציאל עלייה* – טווח לשבוע ולחודש לפי אחוזונים 75/90 ורצועות התנודתיות, במחירים בדולרים.
3. *סיכון ירידה* – טווח לשבוע ולחודש לפי אחוזונים 25/10, במחירים בדולרים.
4. *מה הנתונים מטים* – משפט אחד שמסכם לאיזה צד הסטטיסטיקה נוטה ובאיזו עוצמה (כולל אחוז המקרים במצבים דומים), או שאין נטייה ברורה.
אל תוסיף הסתייגות משפטית – היא תתווסף אוטומטית."""


def ai_analysis(stats, alert, model):
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        return None
    import anthropic  # imported lazily so the bot works without it
    client = anthropic.Anthropic(api_key=key)
    context = {"alert": alert, "stats": stats}
    msg = client.messages.create(
        model=model,
        max_tokens=1200,
        system=AI_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
    )
    text = "".join(getattr(b, "text", "") for b in msg.content).strip()
    return text or None


def build_message(price, alert, stats, cfg):
    parts = [header_text(price, alert, stats)]
    analysis = None
    ai_cfg = cfg.get("ai", {})
    if ai_cfg.get("enabled", True):
        try:
            analysis = ai_analysis(stats, alert, ai_cfg.get("model", "claude-sonnet-5-5"))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] AI analysis failed, using stats only: {e}", file=sys.stderr)
    if analysis:
        parts.append("\n🤖 *ניתוח*\n" + analysis)
    else:
        parts.append(stats_text(stats))
    parts.append("\n" + DISCLAIMER)
    return "\n".join(parts)


# ----------------------------------------------------------------------------
# WhatsApp (CallMeBot)
# ----------------------------------------------------------------------------

def split_message(text, limit=700):
    """Split on line boundaries so each WhatsApp message stays short."""
    chunks, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:  # very long single line
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:limit])
            line = line[limit:]
        candidate = f"{cur}\n{line}" if cur else line
        if len(candidate) > limit:
            chunks.append(cur)
            cur = line
        else:
            cur = candidate
    if cur.strip():
        chunks.append(cur)
    return chunks


def send_whatsapp(text, dry_run=False):
    chunks = split_message(text)
    if len(chunks) > 1:
        chunks = [f"{c}\n({i}/{len(chunks)})" for i, c in enumerate(chunks, 1)]
    if dry_run:
        print("----- WhatsApp message (dry run) -----")
        print("\n=====\n".join(chunks))
        return True
    phone = os.environ.get("CALLMEBOT_PHONE", "").strip()
    apikey = os.environ.get("CALLMEBOT_APIKEY", "").strip()
    ok = True
    for i, chunk in enumerate(chunks):
        if i:
            time.sleep(4)  # CallMeBot is a shared free service - don't flood it
        url = ("https://api.callmebot.com/whatsapp.php?phone=" + quote(phone)
               + "&text=" + quote(chunk) + "&apikey=" + quote(apikey))
        r = requests.get(url, headers=UA, timeout=HTTP_TIMEOUT)
        body = r.text[:300].replace("\n", " ")
        print(f"[callmebot] part {i + 1}/{len(chunks)} -> HTTP {r.status_code}: {body}")
        low = r.text.lower()
        if r.status_code != 200 or ("queued" not in low and ("error" in low or "invalid" in low)):
            ok = False
    return ok


# ----------------------------------------------------------------------------
# Telegram (official Bot API)
# ----------------------------------------------------------------------------

def send_telegram(text, dry_run=False):
    if dry_run:
        print("----- Telegram message (dry run) -----")
        print(text)
        return True
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    ok = True
    for chunk in split_message(text, limit=3500):
        # *bold* works in Telegram's Markdown mode; if the text has a character
        # Markdown can't parse, resend the same text as plain text.
        r = requests.post(url, data={"chat_id": chat_id, "text": chunk, "parse_mode": "Markdown"},
                          timeout=HTTP_TIMEOUT)
        if r.status_code == 400:
            r = requests.post(url, data={"chat_id": chat_id, "text": chunk}, timeout=HTTP_TIMEOUT)
        print(f"[telegram] HTTP {r.status_code}: {r.text[:200]}")
        if r.status_code != 200:
            ok = False
    return ok


# ----------------------------------------------------------------------------
# Email (SMTP - e.g. Gmail with an App Password)
# ----------------------------------------------------------------------------

def _email_subject(text):
    lines = [l.replace("*", "").strip() for l in text.split("\n") if l.strip()]
    return " – ".join(lines[:2])[:150]


def _email_html(text):
    import html
    import re
    body = html.escape(text)
    body = re.sub(r"\*([^*\n]+)\*", r"<b>\1</b>", body)
    body = body.replace("\n", "<br>\n")
    return ('<div dir="rtl" style="font-family:Arial,sans-serif;font-size:15px;'
            f'line-height:1.6;text-align:right">{body}</div>')


def send_email(text, dry_run=False):
    import smtplib
    import ssl
    from email.message import EmailMessage

    def clean(s):
        # Drop spaces and invisible characters (e.g. RTL marks that can sneak in
        # when copying from a Hebrew interface). Addresses/app passwords are ASCII.
        return "".join(ch for ch in s if ch.isascii() and not ch.isspace())

    user = clean(os.environ.get("EMAIL_USER", ""))
    password = clean(os.environ.get("EMAIL_PASSWORD", ""))
    to = clean(os.environ.get("EMAIL_TO", "")) or user

    msg = EmailMessage()
    msg["Subject"] = _email_subject(text)
    msg["From"] = user
    msg["To"] = to
    msg.set_content(text)
    msg.add_alternative(_email_html(text), subtype="html")
    if dry_run:
        print("----- Email (dry run) -----")
        print("Subject:", msg["Subject"])
        print(text)
        return True

    # Safe diagnostics (never prints the password itself)
    domain = user.split("@")[-1] if "@" in user else "(missing @)"
    print(f"[email] user domain: {domain} | password length: {len(password)} (Gmail app password = 16)")

    host = os.environ.get("EMAIL_SMTP_HOST", "").strip() or "smtp.gmail.com"
    port_env = os.environ.get("EMAIL_SMTP_PORT", "").strip()
    ports = [int(port_env)] if port_env else [465, 587]
    ctx = ssl.create_default_context()
    errors = []
    for port in ports:
        stage = "connect"
        try:
            if port == 465:
                s = smtplib.SMTP_SSL(host, port, context=ctx, timeout=HTTP_TIMEOUT)
            else:
                s = smtplib.SMTP(host, port, timeout=HTTP_TIMEOUT)
                s.ehlo()
                stage = "starttls"
                s.starttls(context=ctx)
                s.ehlo()
            with s:
                stage = "login"
                s.login(user, password)
                stage = "send"
                s.send_message(msg)
            print(f"[email] sent to {to} via {host}:{port}")
            return True
        except Exception as e:  # noqa: BLE001
            err = f"{host}:{port} failed at '{stage}': {type(e).__name__}: {e}"
            print(f"[email] {err}", file=sys.stderr)
            errors.append(err)
    raise RuntimeError(" | ".join(errors))


def send_message(text, dry_run=False):
    """Send to every channel that has its secrets set. True if at least one worked."""
    channels = []
    if os.environ.get("EMAIL_USER", "").strip() and os.environ.get("EMAIL_PASSWORD", "").strip():
        channels.append(("Email", send_email))
    if os.environ.get("CALLMEBOT_PHONE", "").strip() and os.environ.get("CALLMEBOT_APIKEY", "").strip():
        channels.append(("WhatsApp", send_whatsapp))
    if os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip():
        channels.append(("Telegram", send_telegram))
    if not channels:
        if dry_run:
            return send_whatsapp(text, dry_run=True)
        print("[error] no channel configured: set EMAIL_USER+EMAIL_PASSWORD, "
              "CALLMEBOT_PHONE+CALLMEBOT_APIKEY and/or TELEGRAM_BOT_TOKEN+TELEGRAM_CHAT_ID", file=sys.stderr)
        return False
    results = []
    for name, fn in channels:
        try:
            results.append(fn(text, dry_run=dry_run))
        except Exception as e:  # noqa: BLE001
            print(f"[error] {name} failed: {e}", file=sys.stderr)
            results.append(False)
    return any(results)


# ----------------------------------------------------------------------------
# Alerts + state
# ----------------------------------------------------------------------------

def load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def alert_key(a):
    return f"{a['direction']}_{a['price']}"


def is_triggered(a, price):
    return price >= a["price"] if a["direction"] == "above" else price <= a["price"]


def should_rearm(a, price, rearm_pct):
    if a["direction"] == "above":
        return price < a["price"] * (1 - rearm_pct / 100)
    return price > a["price"] * (1 + rearm_pct / 100)


def validate_config(cfg):
    for a in cfg.get("alerts", []):
        if a.get("direction") not in ("above", "below"):
            raise ValueError(f"direction must be 'above' or 'below' (got {a.get('direction')!r})")
        if not isinstance(a.get("price"), (int, float)) or a["price"] <= 0:
            raise ValueError(f"price must be a positive number (got {a.get('price')!r})")


def run_check(cfg, dry_run):
    state = load_json(STATE_PATH, {"alerts": {}})
    state.setdefault("alerts", {})
    price, src = fetch_price()
    print(f"[info] BTC/USD = {price:,.2f} ({src})")

    repeat = bool(cfg.get("repeat", False))
    rearm_pct = float(cfg.get("rearm_percent", 2.0))
    active_keys = set()
    to_fire = []

    for a in cfg.get("alerts", []):
        k = alert_key(a)
        active_keys.add(k)
        st = state["alerts"].setdefault(k, {"fired": False})
        if st["fired"]:
            if repeat and should_rearm(a, price, rearm_pct):
                st["fired"] = False
                print(f"[info] re-armed {k}")
            continue
        if is_triggered(a, price):
            to_fire.append(a)

    # forget alerts that were removed from config
    for k in list(state["alerts"]):
        if k not in active_keys:
            del state["alerts"][k]

    if to_fire:
        hist = fetch_daily_history()
        stats = compute_stats(hist, price)
        for a in to_fire:
            text = build_message(price, a, stats, cfg)
            if send_message(text, dry_run=dry_run):
                st = state["alerts"][alert_key(a)]
                st["fired"] = True
                st["last_fired"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                st["price_at_fire"] = round(price, 2)
            else:
                print(f"[error] sending failed for {alert_key(a)}; will retry next run", file=sys.stderr)
    else:
        print("[info] no alert triggered")

    # Monthly heartbeat: a small commit once a month keeps GitHub from
    # disabling the schedule in a quiet public repo (60-day inactivity rule).
    month = datetime.now(TZ).strftime("%Y-%m")
    if state.get("heartbeat_month") != month:
        state["heartbeat_month"] = month

    if not dry_run:
        STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_test(cfg, dry_run):
    price, src = fetch_price()
    print(f"[info] BTC/USD = {price:,.2f} ({src})")
    hist = fetch_daily_history()
    stats = compute_stats(hist, price)
    text = build_message(price, None, stats, cfg)
    ok = send_message(text, dry_run=dry_run)
    if not ok:
        sys.exit("Sending the test message failed - check the Email / WhatsApp / Telegram secrets")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "test"], default="check")
    ap.add_argument("--dry-run", action="store_true", help="print the message instead of sending it")
    args = ap.parse_args()
    cfg = load_json(CONFIG_PATH, {})
    validate_config(cfg)
    if args.mode == "test":
        run_test(cfg, args.dry_run)
    else:
        run_check(cfg, args.dry_run)


if __name__ == "__main__":
    main()

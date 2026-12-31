#!/usr/bin/env python3
"""
Tomorrow's Movers scanner (NSE end-of-day data). For learning only.
Finds liquid stocks likely to move a lot next day (direction is NOT predicted) and builds a
password-protected dashboard (results/dashboard.html). Needs dashboard_template.html in this folder.

Usage:
  python scanner.py                 # nightly run: update data, rank movers, save results, build dashboard
  python scanner.py --check SONACOMS  # raw NSE numbers for one stock (compare with your chart)
  python scanner.py --backfill 60   # save movers lists for the last 60 past days (fills the History tab)
  python scanner.py --evaluate 60   # scorecard: how the nightly lists really did on the next day
  python scanner.py --backtest 40   # test the rules on the last 40 trading days
  python scanner.py --study         # research: which features predict next-day moves (uses all cached data)
  python scanner.py --history 750   # download about 3 years of NSE data (slow once), for longer backtests
  python scanner.py --offline       # skip downloading, use cached files only
  python scanner.py --source yahoo  # force Yahoo Finance instead of NSE files

Data: tries NSE Bhavcopy first; if NSE downloads fail it switches to Yahoo Finance automatically.
Needs: pip install pandas numpy requests yfinance cryptography
First run downloads ~260 days of NSE bhavcopy files (takes a few minutes); later runs add one day.
"""
import argparse, base64, hashlib, io, json, os, sys, time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ---- Rules (starting values from the BRD; tune after backtest) ----
CFG = dict(
    min_turnover_cr=10,    # 20-day average turnover, in crore rupees
    min_price=50,
    range_days=6,          # coiled range window (5-7 days)
    max_range_pct=6.0,     # max high-to-low range as % of price
    min_close_pos=0.70,    # close must sit in top 30% of the range
    top_n=15,
    min_score=40,          # hide weak picks
    min_avg_range_pct=1.0, # 20-day average daily range; removes liquid funds / debt ETFs
    exclude_words=("ETF", "BEES", "LIQUID"),  # funds are not stocks
    history_days=260,
    # Tomorrow's Movers universe: liquid, broadly traded stocks only
    min_median_turnover_cr=100, # median daily traded value over 60 days, in crore rupees (Rs 40 crore gave the same lift but more thin stocks)
    median_days=60,
    min_trades=10000,           # average number of trades per day (many different buyers and sellers)
    use_nifty500=True,          # keep only Nifty 500 members when the list can be fetched
    variant="volatility+surge", # which score ranks the movers (see VARIANTS); chosen from the scorecard
    sector_cap=3,               # at most this many picks from one sector in the top list (0 = no limit)
    sector_min_median_turnover_cr=50,  # sector picks: genuinely traded stocks of ALL NSE (not only Nifty 500)
    sector_cap_new=4,                  # at most this many broad picks from one sector
    screen_min_median_turnover_cr=15,  # NR7 / 52-week high / pullback screens: lower floor, to reach more NSE stocks
    screen_min_trades=7500,            # ... but still genuinely traded (many different buyers and sellers)
    eval_history=600,           # trading days of NSE data kept, so the scorecard can look back about 18 months
)

# NSE equity trading holidays (market closed). Any data for these dates is ignored.
HOLIDAYS = {"2026-01-15", "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02", "2026-10-20",
            "2026-11-10", "2026-11-24", "2026-12-25"}
CLOSE_FIELD = "last"  # "last" = last traded price (like most charts), "official" = NSE closing price
BASE = Path(__file__).parent
CACHE = BASE / "data" / "bhav"
OUT = BASE / "results"
URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv"


# ---------------- Data download ----------------
def now_ist():
    t = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    return t.strftime("%d %b %Y, %I:%M %p IST")


def update_cache(days):
    CACHE.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "*/*"})
    try:
        s.get("https://www.nseindia.com", timeout=15)
    except Exception:
        pass
    today, d = date.today(), date.today()
    have = len(list(CACHE.glob("*.csv")))
    limit = today - timedelta(days=int(days * 1.6))
    while d >= limit:
        # Always look at the last 14 days (that is where new files appear).
        # Older days are only fetched until we have enough history.
        if (today - d).days > 14 and have >= days:
            break
        if d.weekday() < 5:
            f, none = CACHE / f"{d}.csv", CACHE / f"{d}.none"
            retry = (today - d).days <= 3  # a recent "missing" note may only mean "not published yet"
            if not f.exists() and (retry or not none.exists()):
                try:
                    r = s.get(URL.format(d=d.strftime("%d%m%Y")), timeout=30)
                    if r.status_code == 200 and len(r.content) > 1000:
                        f.write_bytes(r.content)
                        have += 1
                        print("downloaded", d)
                    elif d < today and r.status_code == 404:
                        none.write_text("holiday or missing")  # do not retry old holidays
                except Exception as e:
                    print("download failed", d, e)
                time.sleep(0.3)
            elif f.exists():
                pass
        d -= timedelta(days=1)


def load_all():
    frames = []
    for f in sorted(CACHE.glob("*.csv")):
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        df.columns = [c.strip() for c in df.columns]
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"].copy()
        df["date"] = pd.Timestamp(f.stem)
        frames.append(df)
    if not frames:
        sys.exit("No data found. Run without --offline so files can download.")
    d = pd.concat(frames, ignore_index=True)
    d = d.rename(columns={"SYMBOL": "symbol", "OPEN_PRICE": "o", "HIGH_PRICE": "h", "LOW_PRICE": "l",
                          "CLOSE_PRICE": "c_off", "LAST_PRICE": "c_last", "TTL_TRD_QNTY": "v",
                          "TURNOVER_LACS": "tv", "DELIV_PER": "dl", "NO_OF_TRADES": "nt"})
    if "nt" not in d.columns:
        d["nt"] = np.nan
    for col in ["o", "h", "l", "c_off", "c_last", "v", "tv", "dl", "PREV_CLOSE", "nt"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["symbol"] = d["symbol"].astype(str).str.strip()
    d["tv"] = d["tv"] / 100.0  # lakh -> crore
    # c_last = last traded price (what most charts show); c_off = NSE official close (VWAP of last 30 min)
    d["c"] = (d["c_last"] if CLOSE_FIELD == "last" else d["c_off"]).fillna(d["c_off"])
    d = d.dropna(subset=["o", "h", "l", "c", "v"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    # Splits/bonuses: NSE's PREV_CLOSE is adjusted on the ex-date. If it differs from yesterday's close by
    # more than 8%, scale all earlier prices (and volumes) so the history is continuous.
    f = d["PREV_CLOSE"] / d.groupby("symbol")["c_off"].shift(1)
    # Only count it as a split/bonus when the stock also traded on the previous market day.
    # (A stock that was missing for a few days, e.g. moved to another series, can return at a very
    # different price without any corporate action.)
    days = pd.Series(sorted(d["date"].unique()))
    prev_market_day = pd.Series(days.shift(1).values, index=days.values)
    consecutive = d.groupby("symbol")["date"].shift(1) == d["date"].map(prev_market_day)
    mismatch = consecutive & np.isfinite(f) & (f > 0) & (np.abs(f - 1) > 0.08)
    # Splits and bonuses lower the price (ratio 0.92 or less). A consolidation raises it by a lot (1.9x or more).
    # Smaller upward mismatches do not look like corporate actions, so they are ignored.
    looks_real = (f <= 0.92) | (f >= 1.9)
    ev = np.where(mismatch & looks_real, f, 1.0)
    d["lf"] = np.log(ev)
    after = d.groupby("symbol")["lf"].transform(lambda x: x[::-1].cumsum()[::-1]) - d["lf"]
    m = np.exp(after)
    for col in ["o", "h", "l", "c", "c_off", "c_last", "PREV_CLOSE"]:
        d[col] = d[col] * m
    d["pc"] = d["PREV_CLOSE"]  # NSE's official previous close (already includes special sessions like Muhurat)
    d["v"] = d["v"] / m
    n_ev = int((ev != 1).sum())
    common = pd.Series(np.round(ev[ev != 1], 2)).value_counts().head(6)
    print(f"Adjusted older prices for {n_ev} split/bonus events ({int((ev < 1).sum())} price drops, "
          f"{int((ev > 1).sum())} rises). Ignored {int((mismatch & ~looks_real).sum())} other mismatches.")
    if n_ev:
        print("Most common ratios:", ", ".join(f"{k}x ({v})" for k, v in common.items()))
    return d.drop(columns=["lf"])


def load_yahoo():
    """Fallback: Nifty 500 list + Yahoo Finance daily prices. No delivery % (accumulation score is lower)."""
    import io
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Yahoo needs a package. Run: pip install yfinance")
    syms = []
    try:
        r = requests.get("https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        syms = pd.read_csv(io.StringIO(r.text))["Symbol"].astype(str).str.strip().tolist()
    except Exception as e:
        print("Could not fetch the Nifty 500 list:", e)
    extra = BASE / "symbols.txt"  # optional: add more NSE symbols, one per line
    if extra.exists():
        syms += [x.strip().upper() for x in extra.read_text().split() if x.strip()]
    syms = sorted(set(syms))
    if not syms:
        sys.exit("No symbol list. Create symbols.txt next to scanner.py with one NSE symbol per line.")
    print(f"Yahoo: downloading {len(syms)} stocks (takes a few minutes)...")
    frames = []
    for i in range(0, len(syms), 100):
        batch = [x + ".NS" for x in syms[i:i + 100]]
        try:
            raw = yf.download(batch, period="15mo", interval="1d", group_by="ticker",
                              auto_adjust=False, threads=True, progress=False)
        except Exception as e:
            print("batch failed", i, e); continue
        for t in batch:
            try:
                d = raw[t].dropna(subset=["Close"])
            except KeyError:
                continue
            d = d[d["Volume"] > 0]
            if d.empty:
                continue
            frames.append(pd.DataFrame({
                "symbol": t[:-3], "date": pd.to_datetime(d.index).tz_localize(None).normalize(),
                "o": d["Open"].values, "h": d["High"].values, "l": d["Low"].values,
                "c": d["Close"].values, "v": d["Volume"].values,
                "tv": d["Close"].values * d["Volume"].values / 1e7, "dl": np.nan}))
        time.sleep(1)
    if not frames:
        sys.exit("Yahoo returned no data. Check your internet connection and try again.")
    out = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    out["c_off"] = out["c"]
    out["nt"] = np.nan
    out["pc"] = out.groupby("symbol")["c"].shift(1)
    print(f"Yahoo: got data for {out['symbol'].nunique()} stocks")
    return out


def drop_non_trading_days(d):
    """Remove holidays and days where almost every price is unchanged from the day before (stale data)."""
    g = d.sort_values(["symbol", "date"])
    prev = g.groupby("symbol")["c"].shift(1)
    same = (g["c"] == prev).astype(float).where(prev.notna())
    share = same.groupby(g["date"]).mean()
    bad = set(share[share > 0.6].index) | {pd.Timestamp(x) for x in HOLIDAYS}
    gone = sorted(str(x.date()) for x in bad if (d["date"] == x).any())
    if gone:
        print("Ignoring days when the market was closed or data was stale:", ", ".join(gone))
    return d[~d["date"].isin(bad)]


def prep(df):
    out = {}
    for sym, g in df.sort_values("date").groupby("symbol"):
        out[sym] = {
            "date": g["date"].values.astype("datetime64[D]"),
            "o": g["o"].values, "h": g["h"].values, "l": g["l"].values, "c": g["c"].values,
            "v": g["v"].values, "tv": g["tv"].values, "dl": g["dl"].values,
            "pc": g["pc"].values, "c_off": g["c_off"].values, "nt": g["nt"].values,
        }
    return out


# ---------------- Strategy ----------------
def evaluate(sym, s, cfg):
    o, h, l, c, v, tv, dl = (s[k] for k in ["o", "h", "l", "c", "v", "tv", "dl"])
    if c[-1] < cfg["min_price"] or np.nanmean(tv[-20:]) < cfg["min_turnover_cr"]:
        return None
    if any(w in sym for w in cfg["exclude_words"]):
        return None
    if np.mean((h[-20:] - l[-20:]) / c[-20:]) * 100 < cfg["min_avg_range_pct"]:
        return None
    if not (c[-1] > c[-50:].mean() > c[-200:].mean()):  # trend context
        return None
    k = cfg["range_days"]
    hi, lo = h[-k:].max(), l[-k:].min()
    if hi <= lo:
        return None
    rng_pct = (hi - lo) / c[-1] * 100
    pos = (c[-1] - lo) / (hi - lo)
    if rng_pct > cfg["max_range_pct"] or pos < cfg["min_close_pos"]:
        return None

    why = []
    # Tightness (25)
    ranges = h - l
    nr7 = ranges[-1] <= ranges[-7:].min()
    inside = h[-1] <= h[-2] and l[-1] >= l[-2]
    shrink = ranges[-5:].mean() < ranges[-20:].mean()
    tight = 12 * nr7 + 6 * inside + 7 * shrink
    if nr7: why.append("NR7")
    if inside: why.append("inside bar")
    if shrink: why.append("ranges shrinking")

    # Hidden accumulation (25)
    chg = np.diff(c[-k - 1:])
    vol = v[-k:]
    up_v, dn_v = vol[chg > 0].sum(), vol[chg <= 0].sum()
    acc = 0.0
    if up_v > dn_v:
        acc += 10; why.append("up-day volume > down-day volume")
    dl_avg = np.nanmean(dl[-20:]) if np.isfinite(dl[-20:]).any() else np.nan
    if np.isfinite(dl[-1]) and np.isfinite(dl_avg) and dl[-1] > dl_avg:
        acc += 8; why.append(f"delivery {dl[-1]:.0f}% above average")
    vratio = v[-1] / max(v[-21:-1].mean(), 1)
    if vratio >= 1.5:
        acc += 7; why.append(f"volume {vratio:.1f}x average with strong close")

    # Nearness to breakout level (20)
    dist = (hi - c[-1]) / c[-1] * 100
    near = 10 if dist <= 1 else 5 if dist <= 2 else 0
    h52 = h[-250:].max()
    d52 = (h52 - c[-1]) / h52 * 100
    near += 10 if d52 <= 3 else 5 if d52 <= 6 else 0
    if d52 <= 6: why.append(f"{d52:.1f}% below 52-week high")

    parts = {"tightness": float(tight), "accumulation": float(acc), "nearness": float(near),
             "relative_strength": 0.0, "catalyst": 0.0}
    return {
        "symbol": sym, "close": round(float(c[-1]), 2), "trigger": round(float(hi), 2),
        "stop_ref": round(float(lo), 2), "gap_limit": round(float(hi * 1.015), 2),
        "range_pct": round(float(rng_pct), 2), "close_pos": round(float(pos), 2),
        "turnover_cr": round(float(np.nanmean(tv[-20:])), 1),
        "score_parts": parts, "why": why,
    }


def scan(P, asof, cfg=CFG):
    asof = np.datetime64(asof)
    picks, rets, above, adv = [], [], [], []
    for sym, a in P.items():
        i = np.searchsorted(a["date"], asof, side="right")
        if i < 200 or a["date"][i - 1] != asof:
            continue
        s = {k: v[:i] for k, v in a.items()}
        c = s["c"]
        ret20 = (c[-1] / c[-21] - 1) * 100
        rets.append(ret20); above.append(c[-1] > c[-50:].mean()); adv.append(c[-1] > c[-2])
        r = evaluate(sym, s, cfg)
        if r:
            r["ret20"] = round(float(ret20), 2)
            picks.append(r)
    med = float(np.median(rets)) if rets else 0.0
    for p in picks:
        rs = p["ret20"] - med
        p["rs_vs_market"] = round(rs, 2)
        p["score_parts"]["relative_strength"] = round(float(np.clip(rs * 2.5, 0, 20)), 1)
        p["score"] = round(sum(p["score_parts"].values()), 1)
        if rs >= 3: p["why"].append(f"beating market by {rs:.0f}% (20d)")
    picks = [p for p in picks if p["score"] >= cfg["min_score"]]
    picks.sort(key=lambda x: -x["score"])
    pa, ad = (100 * np.mean(above), 100 * np.mean(adv)) if rets else (0, 0)
    mood = "Bullish" if pa >= 55 and ad >= 55 else "Weak" if pa < 40 or ad < 40 else "Neutral"
    market = {"stocks_scanned": len(rets), "pct_above_50dma": round(float(pa), 1),
              "pct_advancing": round(float(ad), 1), "mood": mood}
    return picks[: cfg["top_n"]], market, len(picks)


def outcomes(P, picks, asof, next_date):
    nd = np.datetime64(next_date)
    res = []
    for p in picks:
        a = P.get(p["symbol"])
        if a is None:
            continue
        i = np.searchsorted(a["date"], nd)
        if i >= len(a["date"]) or a["date"][i] != nd:
            continue
        o, h, l, c = a["o"][i], a["h"][i], a["l"][i], a["c"][i]
        hit = bool(h >= p["trigger"])
        res.append({
            "symbol": p["symbol"], "gap_pct": round(float((o / p["close"] - 1) * 100), 2),
            "trigger_hit": hit,
            "high_vs_trigger_pct": round(float((h / p["trigger"] - 1) * 100), 2),
            "close_vs_prev_close_pct": round(float((c / p["close"] - 1) * 100), 2),
            "stop_ref_hit": bool(l <= p["stop_ref"]),
        })
    return res


# ---------------- Runs ----------------
DEFAULT_STATS = {  # from the first 3-year study; `--study` replaces these with fresh numbers
    "list_rates": {"cc>=2": 53.14, "cc>=4": 25.79, "cc>=6": 12.4, "cc>=8": 6.73, "cc>=10": 3.64, "cc>=15": 1.25,
                   "range>=5": 58.53, "range>=8": 23.77, "range>=12": 7.73},
    "list_rates_10": {"cc>=2": 57.49, "cc>=4": 29.79, "cc>=6": 15.36, "cc>=8": 8.63, "cc>=10": 4.81, "cc>=15": 1.56,
                      "range>=5": 67.3, "range>=8": 30.63, "range>=12": 11.26},
    "universe_rates": {"cc>=2": 31.61, "cc>=4": 9.94, "cc>=6": 3.34, "cc>=8": 1.42, "cc>=10": 0.66, "cc>=15": 0.17,
                       "range>=5": 19.37, "range>=8": 4.56, "range>=12": 1.05},
    "gap_table": [
        {"lo": -99, "hi": -3, "n": 8292, "avg_oc": 2.39, "pos_pct": 71},
        {"lo": -3, "hi": -1, "n": 34832, "avg_oc": 0.58, "pos_pct": 62},
        {"lo": -1, "hi": 1, "n": 463348, "avg_oc": -0.19, "pos_pct": None},
        {"lo": 1, "hi": 3, "n": 62996, "avg_oc": -0.44, "pos_pct": 37},
        {"lo": 3, "hi": 99, "n": 10695, "avg_oc": -1.21, "pos_pct": 35}],
    "movers_gap_table": [],
}


SECTORS = {}
SECTORS_ALL = {}  # Nifty 500 + Microcap 250 with industry (labels for the sector picks)
VARIANTS = ("current", "volatility", "volatility+surge", "activity")


def load_sectors(fetch=True):
    """Nifty 500 members with their industry. Saved in results/sectors.csv, used as a quality filter and for sector tags."""
    global SECTORS, SECTORS_ALL
    f = OUT / "sectors.csv"
    if fetch:
        try:
            r = requests.get("https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            df = pd.read_csv(io.StringIO(r.text))
            if len(df) > 300 and {"Symbol", "Industry"} <= set(df.columns):
                OUT.mkdir(exist_ok=True)
                df[["Symbol", "Industry"]].to_csv(f, index=False)
        except Exception as e:
            print("Could not fetch the Nifty 500 list:", str(e)[:80])
    if f.exists():
        d = pd.read_csv(f)
        SECTORS = dict(zip(d["Symbol"].astype(str).str.strip(), d["Industry"].astype(str)))
    print(f"Nifty 500 list: {len(SECTORS)} stocks." if SECTORS else "Nifty 500 list not available: using the liquidity filters only.")
    fa = OUT / "sectors_all.csv"
    if fetch:
        hdr = {"User-Agent": "Mozilla/5.0"}
        base = "https://www.niftyindices.com/IndexConstituent/"
        try:
            r = requests.get(base + "ind_niftytotalmarket_list.csv", headers=hdr, timeout=20)
            df = pd.read_csv(io.StringIO(r.text))
            if len(df) > 500 and {"Symbol", "Industry"} <= set(df.columns):
                df[["Symbol", "Industry"]].to_csv(fa, index=False)
        except Exception as e:
            print("Could not fetch the Nifty Total Market list:", str(e)[:80])
        if not fa.exists() and f.exists():
            try:
                r = requests.get(base + "ind_niftymicrocap250_list.csv", headers=hdr, timeout=20)
                df = pd.read_csv(io.StringIO(r.text))
                if len(df) > 100 and {"Symbol", "Industry"} <= set(df.columns):
                    pd.concat([pd.read_csv(f), df[["Symbol", "Industry"]]]).drop_duplicates("Symbol").to_csv(fa, index=False)
            except Exception as e:
                print("Could not fetch the Nifty Microcap 250 list:", str(e)[:80])
    if fa.exists():
        d = pd.read_csv(fa)
        SECTORS_ALL = dict(zip(d["Symbol"].astype(str).str.strip(), d["Industry"].astype(str)))
    else:
        SECTORS_ALL = dict(SECTORS)
    print(f"Sector labels for {len(SECTORS_ALL)} stocks.")


def at_price_limit(c, h, l, ret):
    """True when the stock closed at the top or bottom of a 5%, 10% or 20% price band (often cannot be bought or sold)."""
    if abs(ret) < 4.7:
        return False
    at_extreme = (ret > 0 and c >= h * 0.9995) or (ret < 0 and c <= l * 1.0005)
    return bool(at_extreme and any(abs(abs(ret) - b) <= 0.35 for b in (5, 10, 20)))


def movers_features(P, asof, cfg=CFG, min_cr=None):
    """Features of all liquid stocks on one day (before ranking)."""
    min_cr = cfg["min_median_turnover_cr"] if min_cr is None else min_cr
    asof = np.datetime64(asof)
    use_list = cfg.get("use_nifty500", True) and len(SECTORS) >= 300
    rows = []
    for sym, a in P.items():
        if any(w in sym for w in cfg["exclude_words"]) or (use_list and sym not in SECTORS):
            continue
        i = np.searchsorted(a["date"], asof, side="right")
        if i < cfg["median_days"] or a["date"][i - 1] != asof:
            continue
        h, l, c, v, tv, dl, nt = (a[k][:i] for k in ("h", "l", "c", "v", "tv", "dl", "nt"))
        rng = h - l
        avg = rng[-20:].mean()
        med_tv = np.nanmedian(tv[-cfg["median_days"]:])
        trades = np.nanmean(nt[-20:]) if np.isfinite(nt[-20:]).any() else np.nan
        ref = a["pc"][i - 1]
        ref = float(ref) if np.isfinite(ref) and ref > 0 else float(c[-2])
        if c[-1] < cfg["min_price"] or not med_tv >= min_cr or avg <= 0 \
                or avg / c[-1] * 100 < cfg["min_avg_range_pct"]:
            continue
        if np.isfinite(trades) and trades < cfg["min_trades"]:
            continue
        ret = (c[-1] / ref - 1) * 100
        if at_price_limit(c[-1], h[-1], l[-1], ret):
            continue
        prev_dl = dl[-21:-1]
        dlavg = np.nanmean(prev_dl) if np.isfinite(prev_dl).any() else np.nan
        rows.append({"symbol": sym, "close": float(c[-1]), "open": float(a["o"][i - 1]), "high": float(h[-1]),
                     "low": float(l[-1]), "prev_close": float(ref), "official_close": float(a["c_off"][i - 1]),
                     "volume": float(v[-1]), "today_ret": ret, "vol_ratio": v[-1] / max(v[-21:-1].mean(), 1),
                     "range_ratio": rng[-1] / avg, "range_today_pct": rng[-1] / c[-1] * 100,
                     "avg_range_pct": avg / c[-1] * 100, "tight6": (h[-6:].max() - l[-6:].min()) / c[-1] * 100,
                     "median_turnover_cr": med_tv, "trades": trades, "sector": SECTORS.get(sym),
                     "delivery_ratio": dl[-1] / dlavg if np.isfinite(dl[-1]) and np.isfinite(dlavg) and dlavg > 0 else np.nan})
    return pd.DataFrame(rows)


def rank_scores(df, cfg=CFG):
    """Add the score variants (ranks are taken inside this group of stocks)."""
    df = df.copy()
    r = lambda col: df[col].rank(pct=True)
    r_vol, r_rng, r_ret, r_t6, r_atr = r("vol_ratio"), r("range_ratio"), df.today_ret.abs().rank(pct=True), r("tight6"), r("avg_range_pct")
    df["score_current"] = (r_vol + r_rng + r_ret + r_t6) / 4 * 100
    df["score_volatility"] = r_atr * 100
    df["score_volatility+surge"] = (2 * r_atr + r_vol + r_rng) / 4 * 100
    df["score_activity"] = (r_vol + r_rng + r_ret) / 3 * 100
    df["score"] = df["score_" + cfg["variant"]]
    return df


def movers_table(P, asof, cfg=CFG):
    df = movers_features(P, asof, cfg)
    return df if df.empty else rank_scores(df, cfg)


def pick_top(df, col, n, cap=0):
    """Best n rows by score; with cap, at most `cap` from the same sector."""
    d = df.sort_values(col, ascending=False, kind="mergesort")
    if not cap:
        return d.head(n)
    keep, cnt = [], {}
    for idx, r in d.iterrows():
        sec = r["sector"] if isinstance(r["sector"], str) else None
        if sec is not None and cnt.get(sec, 0) >= cap:
            continue
        keep.append(idx)
        cnt[sec] = cnt.get(sec, 0) + 1
        if len(keep) >= n:
            break
    return d.loc[keep]


def movers_scan(P, asof, cfg=CFG, top=20):
    """Liquid stocks most likely to move a lot tomorrow (direction NOT predicted)."""
    df = movers_table(P, asof, cfg)
    if df.empty:
        return [], 0
    out = []
    for r in pick_top(df, "score", top, cfg.get("sector_cap", 0)).to_dict("records"):
        out.append({k: (None if v is None or (isinstance(v, float) and not np.isfinite(v)) else
                        (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v))
                    for k, v in r.items() if k not in ("range_ratio",) and not k.startswith("score_")})
    return out, len(df)


def mover_outcomes(P, movers, next_date):
    nd = np.datetime64(next_date)
    res = {}
    for m in movers:
        a = P.get(m["symbol"])
        if a is None:
            continue
        i = np.searchsorted(a["date"], nd)
        if i >= len(a["date"]) or a["date"][i] != nd:
            continue
        pcn = a["pc"][i]
        pc = float(pcn) if np.isfinite(pcn) and pcn > 0 else (float(a["c"][i - 1]) if i > 0 else m["close"])
        o, h, l, c = (float(a[k][i]) for k in ("o", "h", "l", "c"))
        res[m["symbol"]] = {"gap": round((o / pc - 1) * 100, 2), "oc": round((c / o - 1) * 100, 2),
                            "cc": round((c / pc - 1) * 100, 2), "range_pct": round((h - l) / o * 100, 2),
                            "up": round((h / pc - 1) * 100, 2), "down": round((l / pc - 1) * 100, 2)}
    return res


def prune_history(dates):
    """Delete saved lists for dates that are not real trading days, and redo results that point to a wrong next day."""
    ds = [str(d) for d in dates]
    for pf in sorted((OUT / "history").glob("*.json")):
        old = json.loads(pf.read_text())
        if old.get("asof") not in ds:
            pf.unlink(); print("Removed list for non-trading day", old.get("asof")); continue
        k = ds.index(old["asof"])
        oc = old.get("outcomes") or {}
        nd = oc.get("next_date")
        # redo results that point to a wrong next day, or were measured the old way (not from NSE's previous close)
        if oc and (k + 1 >= len(ds) or nd != ds[k + 1] or oc.get("ref") != "pc"):
            old["outcomes"] = None
            pf.write_text(json.dumps(old, indent=1))


def fill_outcomes(P, dates):
    """Fill next-day results into every saved scan that does not have them yet."""
    ds = [str(d) for d in dates]
    for pf in sorted((OUT / "history").glob("*.json")):
        old = json.loads(pf.read_text())
        if "movers" not in old or old.get("outcomes") or old["asof"] not in ds:
            continue
        k = ds.index(old["asof"])
        if k + 1 >= len(ds):
            continue
        old["outcomes"] = {"next_date": ds[k + 1], "ref": "pc", "rows": mover_outcomes(P, old["movers"], ds[k + 1])}
        pf.write_text(json.dumps(old, indent=1))


def save_scan(P, asof, B):
    _, market, _ = scan(P, asof)
    market.update(breadth_info(B, asof))
    movers, n_liquid = movers_scan(P, asof)
    market["liquid_stocks"] = n_liquid
    payload = {"asof": asof, "generated_at": now_ist(),
               "market": market, "movers": movers, "outcomes": None}
    (OUT / "history" / f"{asof}.json").write_text(json.dumps(payload, indent=1))
    return payload


def build_dashboard(latest, B):
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    except ImportError:
        print("Dashboard skipped. Run: pip install cryptography   then run the scanner again."); return
    pwf = BASE / "dashboard_password.txt"
    pw = os.environ.get("DASH_PASSWORD") or (pwf.read_text().strip() if pwf.exists() else "")
    if not pw:
        try:
            pw = input("Choose a dashboard password: ").strip()
        except EOFError:
            pw = ""
        if not pw:
            print("Dashboard skipped (no password set)."); return
        pwf.write_text(pw)
    stats = json.loads((OUT / "stats.json").read_text()) if (OUT / "stats.json").exists() else DEFAULT_STATS
    for k, v in DEFAULT_STATS.items():
        stats.setdefault(k, v)
    hist = []
    for f in sorted((OUT / "history").glob("*.json"), reverse=True)[:60]:
        d = json.loads(f.read_text())
        if "movers" not in d:
            continue
        res = (d.get("outcomes") or {}).get("rows", {})
        rows = [{"symbol": m["symbol"], "score": m["score"], **res.get(m["symbol"], {})} for m in d["movers"]]
        wr = (d.get("outcomes") or {}).get("wide_rows", {})
        wide = [{"symbol": m["symbol"], "sector": m.get("sector"), **wr.get(m["symbol"], {})} for m in d.get("wide", [])]
        hist.append({"date": d["asof"], "mood": d["market"].get("mood", "-"), "rows": rows, "wide": wide,
                     "checked": (d.get("outcomes") or {}).get("next_date")})
    data = {"asof": latest["asof"], "market": latest["market"], "view": latest.get("view") or build_view(latest), "stats": stats,
            "history": hist, "breadth": [{"date": str(ix.date()), "above": int(r.above), "below": int(r.below),
                                          "pct": round(float(r.pct), 1)} for ix, r in B.tail(150).iterrows()]}
    K = os.urandom(32)  # a fresh data key every build; the password and each approved device get their own sealed copy of it
    iv, salt, wiv = os.urandom(12), os.urandom(16), os.urandom(12)
    ct = AESGCM(K).encrypt(iv, json.dumps(data).encode(), None)
    pk = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=200000).derive(pw.encode())
    wk = AESGCM(pk).encrypt(wiv, K, None)
    blob = {k: base64.b64encode(v).decode() for k, v in (("s", salt), ("wi", wiv), ("wk", wk), ("i", iv), ("c", ct))}
    blob["v"] = 2
    blob["grants"] = _access_grants(K)
    print(f"Friend devices with access: {len(blob['grants'])}.")
    try:
        write_phone_app_files()
    except Exception as e:
        print("Phone app files skipped:", str(e)[:100])
    blob["g"] = latest["generated_at"]  # not secret: shows how fresh the data is
    (OUT / "data.json").write_text(json.dumps(blob))  # the dashboard fetches this file on open when hosted online
    tpl = BASE / "dashboard_template.html"
    if not tpl.exists():
        print("dashboard_template.html must be in the same folder as scanner.py"); return
    (OUT / "dashboard.html").write_text(tpl.read_text(encoding="utf-8").replace("__DATA__", json.dumps(blob)),
                                        encoding="utf-8")
    print(f"Dashboard saved: {OUT / 'dashboard.html'}  (open it in a browser, password from dashboard_password.txt)")


def build_view(latest):
    """What the dashboard shows: the scan list, the manual-selection universe, the 52-week-high list, the swing tracker, indices, scans and push settings."""
    def lite(m, i):
        return {"rank": i, "symbol": m["symbol"], "sector": m.get("sector") or SECTORS_ALL.get(m["symbol"]), "close": m.get("close"), "today_ret": m.get("today_ret"),
                "usual_move": m.get("avg_range_pct"), "volume_x": m.get("vol_ratio"), "why": _why(m.get("avg_range_pct"), m.get("vol_ratio"))}
    easy = [lite(m, i) for i, m in enumerate(latest.get("movers", [])[:10], 1)]
    wide = (latest.get("sector_picks") or [])[:10]
    tier = CFG["sector_min_median_turnover_cr"]
    idx = latest.get("indices") or {}
    st = {}
    f = OUT / "scan_tests.json"
    if f.exists():
        try:
            st = json.loads(f.read_text())
        except Exception:
            st = {}
    items = []
    for sc in SCANS:
        t = (st.get("scans") or {}).get(sc["id"], {})
        today = (latest.get("scans_today") or {}).get(sc["id"], [])
        if sc["id"] == "B" and (st.get("today") or {}).get("B") is not None:
            today = st["today"]["B"]
        items.append({"id": sc["id"], "name": sc["name"], "kind": sc["kind"], "plain": sc["plain"], "today": today, "test": t.get("test"), "verdict": t.get("verdict"), "note": t.get("note")})
    view = {"lists": {"wide": {"title": "More movement", "sub": "", "note": f"Traded Rs {tier:g} crore or more a day", "picks": wide or easy}},
            "universe": latest.get("universe") or {"sectors": [], "rows": []}, "moves": latest.get("moves") or {},
            "high52_note": f"Rs {CFG['screen_min_median_turnover_cr']:g} crore or more a day",
            "high52": [{"rank": i, "symbol": x["symbol"], "sector": x.get("sector"), "close": x.get("close"), "today_ret": x.get("today_ret"),
                        "usual_move": x.get("avg_range_pct"), "volume_x": x.get("vol_ratio"), "why": " · ".join(x.get("tags") or [])}
                       for i, x in enumerate((latest.get("screens") or {}).get("high52", [])[:10], 1)],
            "swing": latest.get("swing") or {"summary": {}, "lists": []},
            "indices": {"asof": latest.get("asof"), "main": idx.get("main", []), "sectors": idx.get("sectors", []), "baskets": latest.get("baskets", [])},
            "scans": {"items": items, "meta": st.get("meta")}}
    if os.environ.get("ONESIGNAL_APP_ID", "").strip():
        view["push"] = {"appId": os.environ["ONESIGNAL_APP_ID"].strip()}
    return view


def _access_grants(K):
    """One small sealed copy of the data key for each friend device listed in access.txt (names are only for your own notes)."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives import serialization
    f = BASE / "access.txt"
    out = []
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        code = line.split("|")[-1].strip()
        if not code.startswith("MV1-"):
            continue
        try:
            raw = base64.urlsafe_b64decode(code[4:] + "=" * (-len(code[4:]) % 4))
            if len(raw) != 65 or raw[0] != 4:
                raise ValueError("bad length")
            pub = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw)
            eph = ec.generate_private_key(ec.SECP256R1())
            kek = hashlib.sha256(b"mv-access-v1" + eph.exchange(ec.ECDH(), pub)).digest()
            iv = os.urandom(12)
            epk = eph.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
            _id = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()[:6]).decode().rstrip("=")
            print(f"  friend device {line.split('|')[0].strip() if '|' in line else '(no name)'}: id {_id}")
            out.append({"id": _id,
                        "e": base64.b64encode(epk).decode(), "i": base64.b64encode(iv).decode(), "c": base64.b64encode(AESGCM(kek).encrypt(iv, K, None)).decode()})
        except Exception as e:
            print("Skipped an access code that could not be read:", code[:14] + "...", str(e)[:60])
    return out


def _rates(rows):
    x = pd.DataFrame(rows)
    r = {f"cc>={t}": round(float((x.cc.abs() >= t).mean() * 100), 2) for t in (2, 4, 6, 8, 10, 15)}
    r.update({f"range>={t}": round(float((x.range_pct >= t).mean() * 100), 2) for t in (5, 8, 12)})
    return r


def _metrics(rows):
    x = pd.DataFrame(rows)
    big = x[x.cc.abs() >= 4]
    return pd.Series({
        "stock-days": len(x),
        "closed 2%+ away from prev close (%)": (x.cc.abs() >= 2).mean() * 100,
        "closed 4%+ away (%)": (x.cc.abs() >= 4).mean() * 100,
        "closed 6%+ away (%)": (x.cc.abs() >= 6).mean() * 100,
        "day range 3%+ (%)": (x.range_pct >= 3).mean() * 100,
        "day range 5%+ (%)": (x.range_pct >= 5).mean() * 100,
        "average day range (%)": x.range_pct.mean(),
        "of the 4%+ movers, went UP (%)": (big.cc > 0).mean() * 100 if len(big) else np.nan,
        "average gap at the open (%)": x.gap.mean(),
        "average open-to-close (%)": x.oc.mean(),
        "average close vs prev close (%)": x.cc.mean()}).round(2)


def _daily_exit_table(gd, cost=0.1):
    """Stops and targets measured from the official open, using each day's high, low and close (idealised: assumes you buy at the open).
    If both the stop and the target were reached on the same day, the stop is assumed to come first (cautious)."""
    hi_o = ((1 + gd.up / 100) / (1 + gd.gap / 100) - 1) * 100
    lo_o = ((1 + gd.down / 100) / (1 + gd.gap / 100) - 1) * 100
    oc = gd.oc
    rows = [{"stop %": "none", "target %": "none (sell at close)", "avg % net": oc.mean() - cost, "win %": ((oc - cost) > 0).mean() * 100,
             "hit target %": np.nan, "stopped %": np.nan}]
    for s_ in (1, 1.5, 2, 3):
        for t_ in (1, 2, 3, 4, 6):
            stop_hit, tgt_hit = lo_o <= -s_, hi_o >= t_
            r = np.where(stop_hit, -s_, np.where(tgt_hit, t_, oc)) - cost
            rows.append({"stop %": s_, "target %": t_, "avg % net": r.mean(), "win %": (r > 0).mean() * 100,
                         "hit target %": ((~stop_hit) & tgt_hit).mean() * 100, "stopped %": stop_hit.mean() * 100})
    head = (f"average best point after the open +{hi_o.mean():.2f}%, average worst point {lo_o.mean():.2f}%, "
            f"reached +1%: {(hi_o >= 1).mean() * 100:.0f}%, +2%: {(hi_o >= 2).mean() * 100:.0f}%, +3%: {(hi_o >= 3).mean() * 100:.0f}%; "
            f"fell 1%: {(lo_o <= -1).mean() * 100:.0f}%, 2%: {(lo_o <= -2).mean() * 100:.0f}%")
    return head, pd.DataFrame(rows)


def _nifty_gap_by_day():
    """Nifty 50 opening gap (%) for each trading day, from Yahoo daily data (None if unavailable)."""
    try:
        import yfinance as yf
        nd = yf.download("^NSEI", period="4y", interval="1d", auto_adjust=False, progress=False)
        if isinstance(nd.columns, pd.MultiIndex):
            nd.columns = nd.columns.get_level_values(0)
        nd = nd.dropna(subset=["Open", "Close"])
        ng = (nd.Open / nd.Close.shift(1) - 1) * 100
        ng.index = [str(x.date()) for x in nd.index]
        return ng.dropna()
    except Exception as e:
        print("Nifty gap data not available:", str(e)[:80])
        return None


def _nifty_rule_table(bd, ng, cost=0.1):
    """Stocks that gapped down 2%+: results by how far the NIFTY opened below its previous close (visible at 9:15)."""
    x = bd[bd.gap <= -2].copy()
    x["ngap"] = x.outday.map(ng)
    x = x.dropna(subset=["ngap"])
    rows = []
    for lab, m in (("Nifty opened 1.5%+ down", x.ngap <= -1.5), ("Nifty opened 1%+ down", x.ngap <= -1.0),
                   ("Nifty opened 0.75%+ down", x.ngap <= -0.75), ("Nifty opened 0.5%+ down", x.ngap <= -0.5),
                   ("Nifty opened 0.25%+ down", x.ngap <= -0.25), ("Nifty opened between -0.25% and +0.25%", x.ngap.abs() < 0.25),
                   ("Nifty opened 0.25%+ up", x.ngap >= 0.25)):
        y = x[m]
        if len(y):
            rows.append({"rule (known at 9:15)": lab, "stock-days": len(y), "different days": y.outday.nunique(),
                         "avg open-to-close (%)": y.oc.mean(), "went up (%)": (y.oc > 0).mean() * 100,
                         "net of cost (%)": y.oc.mean() - cost})
    return pd.DataFrame(rows).round(2)


def _nifty_up_table(bd, ng, cost=0.1):
    """Mirror image: stocks that gapped UP 2%+, by how far the Nifty opened ABOVE its previous close. Short = sell at the open, buy back at the close."""
    x = bd[bd.gap >= 2].copy()
    x["ngap"] = x.outday.map(ng)
    x = x.dropna(subset=["ngap"])
    rows = []
    for lab, m in (("Nifty opened 1%+ up", x.ngap >= 1.0), ("Nifty opened 0.75%+ up", x.ngap >= 0.75), ("Nifty opened 0.5%+ up", x.ngap >= 0.5),
                   ("Nifty opened 0.25%+ up", x.ngap >= 0.25), ("Nifty opened between -0.25% and +0.25%", x.ngap.abs() < 0.25),
                   ("Nifty opened 0.25%+ down", x.ngap <= -0.25)):
        y = x[m]
        if len(y):
            rows.append({"rule (known at 9:15)": lab, "stock-days": len(y), "different days": y.outday.nunique(),
                         "avg open-to-close (%)": y.oc.mean(), "went DOWN (%)": (y.oc < 0).mean() * 100, "short, net of cost (%)": -y.oc.mean() - cost})
    return pd.DataFrame(rows).round(2)


def _nifty_rule_by_quarter(bd, ng, thr=-0.5, cost=0.1):
    x = bd[bd.gap <= -2].copy()
    x["ngap"] = x.outday.map(ng)
    x = x[x.ngap <= thr]
    if len(x) < 30:
        return None
    q = pd.PeriodIndex(pd.to_datetime(x.outday), freq="Q").astype(str)
    return x.groupby(q).apply(lambda y: pd.Series({"stock-days": len(y), "different days": y.outday.nunique(),
                                                    "avg open-to-close (%)": y.oc.mean(), "went up (%)": (y.oc > 0).mean() * 100,
                                                    "net of cost (%)": y.oc.mean() - cost})).round(2)


def _bounce_card_stats(bd, ng, exit_tb=None, cost=0.1):
    """Numbers behind the dashboard's 9:15 card: stocks that gapped down 2%+, by how far the Nifty opened below its previous close."""
    x = bd[bd.gap <= -2].copy()
    x["ngap"] = x.outday.map(ng)
    x = x.dropna(subset=["ngap"])
    if len(x) < 100:
        return None

    def block(y):
        if not len(y):
            return None
        dm = y.groupby("outday").oc.mean()
        top3 = dm.sort_values(ascending=False).index[:3]
        rest = y[~y.outday.isin(top3)]
        return {"n": int(len(y)), "days": int(y.outday.nunique()), "avg": round(float(y.oc.mean()), 2),
                "up": round(float((y.oc > 0).mean() * 100), 1), "net": round(float(y.oc.mean() - cost), 2),
                "day_avg": round(float(dm.mean()), 2), "days_pos": round(float((dm > 0).mean() * 100), 0),
                "net_ex3": round(float(rest.oc.mean() - cost), 2) if len(rest) else None}
    rows = []
    for thr in (-0.25, -0.5, -0.75, -1.0, -1.5):
        b = block(x[x.ngap <= thr])
        if b:
            rows.append(dict(b, thr=thr))
    out = {"rows": rows, "flat": block(x[x.ngap.abs() < 0.25]), "up": block(x[x.ngap >= 0.25]),
           "mild": block(x[(x.ngap > -0.25) & (x.ngap < 0.25)])}
    xs = x[x.ngap <= -0.5]
    gb = []
    for lab, lo, hi in (("2% to 3%", -3, -2), ("3% to 5%", -5, -3), ("5% or more", -99, -5)):
        b = block(xs[(xs.gap > lo) & (xs.gap <= hi)]) if lo > -99 else block(xs[xs.gap <= hi])
        if b:
            gb.append(dict(b, lab=lab, lo=lo, hi=hi))
    out["by_gap"] = gb
    q = []
    if len(xs):
        qs = pd.PeriodIndex(pd.to_datetime(xs.outday), freq="Q").astype(str)
        for k, y in xs.groupby(qs):
            b = block(y)
            q.append(dict(b, q=k))
    out["quarters"] = q
    alld = sorted(set(bd.outday))
    if len(alld) > 40:
        nd = pd.Series({d: ng.get(d) for d in alld}).dropna()
        months = max(len(nd) / 21.0, 1)
        out["days_per_month"] = round(float((nd <= -0.5).sum() / months), 1)
        out["days_per_month_025"] = round(float((nd <= -0.25).sum() / months), 1)
        out["period"] = f"{alld[0]} to {alld[-1]}"
    if exit_tb is not None and len(exit_tb):
        ex = []
        for _, r in exit_tb.iterrows():
            if str(r["stop %"]) == "none":
                ex.append({"stop": "No stop, sell at the close", "avg": round(float(r["avg % net"]), 2), "win": round(float(r["win %"]), 0), "stopped": None})
            elif r["target %"] == 6:
                ex.append({"stop": f"Stop {r['stop %']}% below the open, then sell at the close", "avg": round(float(r["avg % net"]), 2),
                           "win": round(float(r["win %"]), 0), "stopped": round(float(r["stopped %"]), 0)})
        out["exits"] = ex
    return out


def _gap_stats(rows):
    """Open-to-close results by size of the opening gap (feeds the dashboard's Gap lookup)."""
    x = pd.DataFrame(rows)
    edges = [-99, -5, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 5, 99]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        y = x[(x.gap >= lo) & (x.gap < hi)]
        if len(y) >= 30:
            out.append({"lo": lo, "hi": hi, "n": int(len(y)), "avg_oc": round(float(y.oc.mean()), 2),
                        "pos_pct": round(float((y.oc > 0).mean() * 100), 1)})
    return out


def scorecard(P, dates, n=60, quiet=False):
    """How did the nightly lists really do on the NEXT day, compared with all liquid stocks?"""
    ds = [str(d) for d in dates]
    n = max(min(n, len(ds) - 3), 1)
    keys = list(VARIANTS) + ["selected"]
    per = {k: [] for k in keys}
    base, sizes, picks_info, last_days = [], [], [], {}
    tier_list = (40, 100, 300)
    tiers, tier_base = {t: [] for t in tier_list}, {t: [] for t in tier_list}
    widest = min(min(tier_list), CFG["min_median_turnover_cr"])
    for k in range(len(ds) - n - 1, len(ds) - 1):
        d, nd = ds[k], ds[k + 1]
        wide = movers_features(P, d, CFG, min_cr=widest)
        if wide.empty:
            continue
        df = wide[wide.median_turnover_cr >= CFG["min_median_turnover_cr"]]
        if df.empty:
            continue
        df = rank_scores(df)
        res = mover_outcomes(P, wide[["symbol", "close"]].to_dict("records"), nd)
        df = df[df.symbol.isin(res)]
        if len(df) < 10:
            continue
        sizes.append(len(df))
        info = df.set_index("symbol")[["today_ret", "sector"]]
        mg = float(np.median([res[x]["gap"] for x in df.symbol]))
        base += [dict(res[x], day=d, outday=nd, today_ret=float(info.loc[x, "today_ret"]), mgap=mg) for x in df.symbol]
        adv = float((df.today_ret > 0).mean() * 100)
        for key in keys:
            col = "score_" + (CFG["variant"] if key == "selected" else key)
            top = pick_top(df, col, 20, CFG["sector_cap"] if key == "selected" else 0)
            for rank, sym in enumerate(top.symbol, 1):
                per[key].append(dict(res[sym], rank=rank, today_ret=float(info.loc[sym, "today_ret"]),
                                     sector=info.loc[sym, "sector"], adv=adv, day=d))
        for thr in tier_list:
            dft = wide[(wide.median_turnover_cr >= thr) & wide.symbol.isin(res)]
            if len(dft) >= 15:
                dft = rank_scores(dft)
                tp = pick_top(dft, "score_" + CFG["variant"], 10, CFG["sector_cap"])
                tiers[thr] += [dict(res[x], rank=r) for r, x in enumerate(tp.symbol, 1)]
                tier_base[thr] += [res[x] for x in dft.symbol]
        top10 = pick_top(df, "score_" + CFG["variant"], 10, CFG["sector_cap"])
        picks_info += list(zip(top10.median_turnover_cr, top10.sector.fillna("(no sector)")))
        last_days[d] = [(r.symbol, r.today_ret, res[r.symbol]) for r in top10.itertuples()]
    if not sizes:
        return "Scorecard: not enough data yet."
    sel_name = f"selected: {CFG['variant']}" + (f", max {CFG['sector_cap']} per sector" if CFG["sector_cap"] else "")
    L = []
    w = L.append
    w(f"SCORECARD of Tomorrow's Movers: {len(sizes)} past days ({ds[-n - 1]} to {ds[-2]}), about {int(np.mean(sizes))} liquid stocks ranked each day.")
    w("Universe: " + (f"Nifty 500 members ({len(SECTORS)} in the list) " if len(SECTORS) >= 300 else "all stocks ") +
      f"with median daily traded value of at least Rs {CFG['min_median_turnover_cr']} crore, at least {CFG['min_trades']:,} trades a day, "
      "not closed at a price limit, funds and ETFs removed.")
    w("Each list is made after the close and checked on the next trading day. 'Away' = closing price vs the previous close, up or down.")
    top10s = {k: [r for r in per[k] if r["rank"] <= 10] for k in keys}
    tab = {f"top 10, {v}": _metrics(top10s[v]) for v in VARIANTS}
    tab[sel_name] = _metrics(top10s["selected"])
    tab["all liquid stocks"] = _metrics(base)
    w("\n1) Top 10 of each score variant vs all liquid stocks")
    w(pd.DataFrame(tab).to_string())
    b4 = tab["all liquid stocks"]["closed 4%+ away (%)"]
    if b4 > 0:
        w("   Lift in 'closed 4%+ away': " + ", ".join(f"{c.replace('top 10, ', '')} {tab[c]['closed 4%+ away (%)'] / b4:.1f}x"
                                                      for c in tab if c != "all liquid stocks"))
    w("\n2) Does the rank matter? (selected list)")
    cols3 = ["closed 4%+ away (%)", "day range 5%+ (%)", "average day range (%)"]
    rk = pd.DataFrame({nm: _metrics([r for r in per["selected"] if lo <= r["rank"] <= hi])[cols3]
                       for nm, lo, hi in (("ranks 1-3", 1, 3), ("ranks 4-10", 4, 10), ("ranks 11-20", 11, 20))})
    rk["all liquid"] = tab["all liquid stocks"][cols3]
    w(rk.to_string())
    w("\n3) Liquidity and sectors of the top 10 picks")
    tv = np.array([x[0] for x in picks_info])
    w(f"   Median daily traded value of the picks: Rs {np.median(tv):.0f} crore (10th percentile Rs {np.percentile(tv, 10):.0f} crore)")
    sec = pd.Series([x[1] for x in picks_info]).value_counts().head(6)
    w("   Most common sectors: " + ", ".join(f"{k} ({100 * v / len(picks_info):.0f}%)" for k, v in sec.items()))
    w("\n4) The three most recent lists and what happened next (today's move -> next day: gap / close / day range)")
    for d in sorted(last_days)[-3:]:
        w(f"  List of {d}:")
        for sym, tr, o in last_days[d]:
            w(f"    {sym:<12} {tr:+5.1f}% -> gap {o['gap']:+5.1f}% | close {o['cc']:+5.1f}% | range {o['range_pct']:4.1f}%")
    sel = pd.DataFrame(top10s["selected"])
    sel["sector"] = sel.sector.fillna("(no sector)")

    def dstats(x):
        return pd.Series({"stock-days": len(x), "closed UP (%)": (x.cc > 0).mean() * 100, "avg gap (%)": x.gap.mean(),
                          "avg open-to-close (%)": x.oc.mean(), "avg close vs prev (%)": x.cc.mean(),
                          "avg day range (%)": x.range_pct.mean(), "closed 4%+ away (%)": (x.cc.abs() >= 4).mean() * 100}).round(2)
    w("\n5) DIRECTION CHECK, top 10 picks: next day, by how the stock moved on the list day")
    w(sel.groupby(pd.cut(sel.today_ret, [-100, -4, 0, 4, 100], labels=["fell 4%+", "fell 0-4%", "rose 0-4%", "rose 4%+"]),
                  observed=True).apply(dstats).to_string())
    w("\n6) ... by how the whole market did on the list day (share of liquid stocks that rose)")
    w(sel.groupby(pd.cut(sel.adv, [-1, 35, 65, 101], labels=["weak day (under 35% rose)", "mixed day", "strong day (over 65% rose)"]),
                  observed=True).apply(dstats).to_string())
    cnt = sel.sector.value_counts()
    big_sec = sel[sel.sector.isin(cnt[cnt >= 25].index)]
    if len(big_sec):
        w("\n7) ... by sector (sectors with 25 or more picks)")
        w(big_sec.groupby("sector").apply(dstats).to_string())
    w("\n8) Is it consistent over time? By quarter: top 10 picks vs all liquid stocks")
    bdf = pd.DataFrame(base)
    qf = lambda x: pd.PeriodIndex(pd.to_datetime(x.day), freq="Q").astype(str)
    qs = lambda x: pd.Series({"picks": len(x), "closed 4%+ away (%)": (x.cc.abs() >= 4).mean() * 100,
                              "day range 5%+ (%)": (x.range_pct >= 5).mean() * 100, "avg close vs prev (%)": x.cc.mean(),
                              "avg open-to-close (%)": x.oc.mean()}).round(2)
    qt = sel.groupby(qf(sel)).apply(qs).join(bdf.groupby(qf(bdf)).apply(qs), rsuffix=" | all")
    qt["lift 4%+"] = (qt["closed 4%+ away (%)"] / qt["closed 4%+ away (%) | all"].replace(0, np.nan)).round(1)
    w(qt[["picks", "closed 4%+ away (%)", "closed 4%+ away (%) | all", "lift 4%+", "day range 5%+ (%)", "day range 5%+ (%) | all",
          "avg close vs prev (%)", "avg close vs prev (%) | all", "avg open-to-close (%)", "avg open-to-close (%) | all"]].to_string())
    w("   Look for big, repeated differences across quarters, not small ones. The Nifty 500 list is today's, so older periods use today's members.")
    w(f"\n9) Liquidity tiers: top 10 picks among stocks that trade at least Rs 40 / 100 / 300 crore a day (median). The list uses Rs {CFG['min_median_turnover_cr']}+. More liquid = easier to trade, but moves less")
    c4 = ["closed 4%+ away (%)", "day range 5%+ (%)", "average day range (%)", "average close vs prev close (%)"]
    rows = {}
    for thr in tier_list:
        pk = [r for r in tiers[thr] if r["rank"] <= 10]
        if pk:
            rows[f"Rs {thr}+ cr: picks"] = _metrics(pk)[c4]
            rows[f"Rs {thr}+ cr: all"] = _metrics(tier_base[thr])[c4]
    w(pd.DataFrame(rows).to_string())

    def gap_tab(rws):
        x = pd.DataFrame(rws)
        b = pd.cut(x.gap, [-100, -2, -0.5, 0.5, 2, 100], labels=["gap down 2%+", "gap down 0.5-2%", "flat", "gap up 0.5-2%", "gap up 2%+"])
        return x.groupby(b, observed=True).apply(lambda y: pd.Series({
            "stock-days": len(y), "avg open-to-close (%)": y.oc.mean(), "went up (%)": (y.oc > 0).mean() * 100,
            "long, net of 0.1% cost (%)": y.oc.mean() - 0.1, "short, net of 0.1% cost (%)": -y.oc.mean() - 0.1,
            "avg day range (%)": y.range_pct.mean()})).round(2)
    w("\n10) GAP CHECK: what happened from the open to the close, by the size of the opening gap (you see the gap at 9:15)")
    w("Top 10 picks:")
    w(gap_tab(top10s["selected"]).to_string())
    w("All liquid stocks:")
    w(gap_tab(base).to_string())
    w("   Uses the official opening price. Real fills at the open are usually worse, so treat small edges with care.")
    gd = pd.DataFrame(base)
    gd = gd[gd.gap <= -2]

    def ostats(y):
        return pd.Series({"stock-days": len(y), "different days": y.day.nunique(), "avg open-to-close (%)": y.oc.mean(),
                          "went up (%)": (y.oc > 0).mean() * 100, "long, net of 0.1% cost (%)": y.oc.mean() - 0.1,
                          "avg day range (%)": y.range_pct.mean()}).round(2)
    if len(gd) >= 30:
        w("\n10b) Gap-downs of 2%+ among ALL liquid stocks, in more detail (official open to close)")
        w(gd.groupby(pd.cut(gd.gap, [-100, -5, -3, -2], labels=["gap down 5%+", "gap down 3-5%", "gap down 2-3%"]),
                     observed=True).apply(ostats).to_string())
        w("... by how the whole market opened that day (median gap of liquid stocks)")
        w(gd.groupby(pd.cut(gd.mgap, [-100, -0.5, 0.5, 100], labels=["market opened down", "normal", "market opened up"]),
                     observed=True).apply(ostats).to_string())
        w("... by how the stock moved the day before")
        w(gd.groupby(pd.cut(gd.today_ret, [-100, -4, 0, 100], labels=["fell 4%+ the day before", "fell 0-4%", "rose"]),
                     observed=True).apply(ostats).to_string())
    bd = pd.DataFrame(base)
    for title, sub in (("the whole market opened DOWN (median gap under -0.5%)", bd[bd.mgap < -0.5]),
                       ("a NORMAL market open (median gap between -0.5% and +0.5%)", bd[(bd.mgap >= -0.5) & (bd.mgap <= 0.5)])):
        if len(sub) >= 100:
            w(f"\n10c) Days when {title}: do stocks that gapped down 2%+ bounce more than the rest? (official open to close)")
            grp = {"all liquid stocks": sub, "stocks that gapped down 2%+": sub[sub.gap <= -2], "all other stocks": sub[sub.gap > -2]}
            w(pd.DataFrame({k: pd.Series({"stock-days": len(v), "different days": v.day.nunique(), "avg open-to-close (%)": v.oc.mean(),
                                          "went up (%)": (v.oc > 0).mean() * 100}).round(2) for k, v in grp.items() if len(v)}).to_string())
    gdm = bd[(bd.mgap < -0.5) & (bd.gap <= -2)]
    if len(gdm) >= 100:
        head, tb = _daily_exit_table(gdm)
        w(f"\n10d) Where could you exit? Stocks that gapped down 2%+ on days the whole market opened down ({len(gdm)} stock-days on "
          f"{gdm.day.nunique()} days), bought at the official open (idealised), using each day's high, low and close")
        w("   " + head)
        w(tb.round(2).to_string(index=False))
    ng = _nifty_gap_by_day()
    bounce_stats = None
    if ng is not None and len(gdm) >= 100:
        try:
            bounce_stats = _bounce_card_stats(bd, ng, _daily_exit_table(gdm)[1])
        except Exception as e:
            print("Bounce card numbers skipped:", str(e)[:100])
    if ng is not None and len(gdm) >= 100:
        tb = _nifty_rule_table(bd, ng)
        if len(tb):
            w("\n10e) A rule you can see at 9:15: stocks that gapped down 2%+, by how far the NIFTY itself opened below its previous close (official open to close)")
            w(tb.to_string(index=False))
            w("   Compare with the rule used above (the median stock gap), which you cannot see as easily.")
            up = _nifty_up_table(bd, ng)
            if len(up):
                w("\n10g) The mirror image: stocks that gapped UP 2%+, by how far the Nifty opened ABOVE its previous close. Does a euphoric open fade? (official open to close)")
                w(up.to_string(index=False))
            qt = _nifty_rule_by_quarter(bd, ng)
            if qt is not None:
                w("\n10f) Is the 9:15 rule steady? Nifty opened 0.5%+ down, stock gapped down 2%+, by quarter (official open to close)")
                w(qt.to_string())
    txt = "\n".join(L)
    OUT.mkdir(exist_ok=True)
    (OUT / "scorecard.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    if len(sizes) >= 15:  # dashboard tiles: numbers from the real lists of this universe
        f = OUT / "stats.json"
        st = json.loads(f.read_text()) if f.exists() else {}
        st.update({"gap_table": _gap_stats(base), "movers_gap_table": _gap_stats(top10s["selected"]),
                   "list_rates_10": _rates(top10s["selected"]), "list_rates": _rates(per["selected"]),
                   "universe_rates": _rates(base), "asof": ds[-1], "sc_version": SCORECARD_VERSION,
                   "source": f"scorecard of {len(sizes)} past lists, liquid universe"})
        if bounce_stats:
            st["bounce"] = bounce_stats
        f.write_text(json.dumps(st, indent=1))
    t10 = tab[sel_name]["closed 4%+ away (%)"]
    print(txt if not quiet else txt.split("\n")[0] + f" Top 10 closed 4%+ away: {t10:.1f}% vs {b4:.1f}% for all.")
    return txt


FADE_ENTRIES = ("09:15", "09:20", "09:30", "09:45", "10:15")
FADE_STOPS = (1.0, 1.5, 2.0)


def write_evaluation():
    """evaluation.txt = scorecard + fade test (this is what the run page shows)."""
    parts = [(OUT / n).read_text(encoding="utf-8") for n in ("scorecard.txt", "fade_report.txt", "bounce_report.txt", "orb_report.txt", "vwap_report.txt", "bigmoves_report.txt", "sector_report.txt", "screen_report.txt", "index_gap_report.txt") if (OUT / n).exists()]
    (OUT / "evaluation.txt").write_text("\n\n".join(parts), encoding="utf-8")


def fetch_1m(symbols, day):
    import yfinance as yf
    tick = [x + ".NS" for x in symbols]
    raw = yf.download(tick, start=day.isoformat(), end=(day + timedelta(days=1)).isoformat(), interval="1m",
                      group_by="ticker", auto_adjust=False, progress=False, threads=True)
    res = {}
    for sym, t in zip(symbols, tick):
        try:
            d = raw[t].dropna(subset=["Close"])
        except Exception:
            continue
        if len(d):
            res[sym] = d
    return res


def _mins(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


MANAGE_RULES = [("t1", "t", 1), ("t2", "t", 2), ("t3", "t", 3), ("t4", "t", 4), ("bk", "bk", 1),
                ("tr1", "tr", 1.0), ("tr05", "tr", 0.5), ("hold", "t", 99)]


def _manage(side, entry, stop, H, L, exit_p, kind, p1):
    """Gross % result of one trade on 1-minute candles. Inside one candle the stop is assumed to be hit before the target (cautious).
    t = fixed target of p1 x R, bk = move the stop to break-even after +1R (target 3R), tr = stop follows p1 x R behind the best price."""
    R = abs(entry - stop)
    if R <= 0:
        return np.nan
    cur, best, active = stop, entry, False
    for h, l in zip(H, L):
        if (side == 1 and l <= cur) or (side == -1 and h >= cur):
            return side * (cur - entry) / entry * 100
        if kind == "t":
            tgt = entry + side * p1 * R
            if (side == 1 and h >= tgt) or (side == -1 and l <= tgt):
                return side * (tgt - entry) / entry * 100
        elif kind == "bk":
            tgt = entry + side * 3 * R
            if (side == 1 and h >= tgt) or (side == -1 and l <= tgt):
                return side * (tgt - entry) / entry * 100
            if not active and ((side == 1 and h >= entry + R) or (side == -1 and l <= entry - R)):
                cur, active = entry, True
        elif kind == "tr":
            if side == 1:
                best = max(best, h)
                cur = max(cur, best - p1 * R)
            else:
                best = min(best, l)
                cur = min(cur, best + p1 * R)
    return side * (exit_p - entry) / entry * 100


def fade_row(sym, d1, day, official_close, rank, list_date, side=0):
    d = d1.copy()
    d.index = pd.to_datetime(d.index)
    if d.index.tz is not None:
        d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)
    d = d[np.array([x == day for x in d.index.date])]
    mm = np.asarray(d.index.hour * 60 + d.index.minute)
    keep = (mm >= 555) & (mm <= 930)
    d, mm = d[keep], mm[keep]
    if len(d) < 200:
        return None
    op, hi, lo, cl = d.Open.values, d.High.values, d.Low.values, d.Close.values
    exit_i = np.where(mm <= _mins("15:15"))[0][-1]
    exit_p = cl[exit_i]
    row = dict(list_date=list_date, day=str(day), symbol=sym, rank=rank, open=round(float(op[0]), 2),
               gap=round(float((op[0] / official_close - 1) * 100), 2) if official_close else np.nan)
    for e in FADE_ENTRIES:
        idx = np.where(mm >= _mins(e))[0]
        if not len(idx) or idx[0] >= exit_i:
            continue
        i = idx[0]
        entry = op[i]
        raw = (exit_p / entry - 1) * 100
        row[f"r{e}"] = round(float(raw), 3)
        if e in ("09:20", "09:30"):
            Hh, Ll = hi[i:exit_i + 1].max(), lo[i:exit_i + 1].min()
            for k in FADE_STOPS:  # gross results (costs are taken off in the report); a stop counts as hit if price reaches it
                row[f"s{e}_S{k}"] = -k if Hh >= entry * (1 + k / 100) else round(float(-raw), 3)
                row[f"l{e}_S{k}"] = -k if Ll <= entry * (1 - k / 100) else round(float(raw), 3)
    if side:  # trade management on the real path: stops, targets, break-even, trailing, earlier exits
        for e in ("09:20", "09:30"):
            idx = np.where(mm >= _mins(e))[0]
            if not len(idx) or idx[0] < 1 or idx[0] >= exit_i - 5:
                continue
            i = idx[0]
            entry = op[i]
            H, L = hi[i:exit_i + 1], lo[i:exit_i + 1]
            if side == 1:
                st_struct = max(min(lo[:i].min() * 0.999, entry * 0.997), entry * 0.97)   # below the morning low, 0.3% to 3% away
                row[f"mfe{e}"] = round(float((H.max() / entry - 1) * 100), 3)
                row[f"mae{e}"] = round(float((L.min() / entry - 1) * 100), 3)
                row[f"tmax{e}"] = int(mm[i + int(np.argmax(H))] - 555)
            else:
                st_struct = min(max(hi[:i].max() * 1.001, entry * 1.003), entry * 1.03)
                row[f"mfe{e}"] = round(float((1 - L.min() / entry) * 100), 3)
                row[f"mae{e}"] = round(float((1 - H.max() / entry) * 100), 3)
                row[f"tmax{e}"] = int(mm[i + int(np.argmin(L))] - 555)
            stops = {"S": st_struct, "F1": entry * (1 - side * 0.01), "F15": entry * (1 - side * 0.015)}
            for sk, st in stops.items():
                row[f"risk{e}_{sk}"] = round(abs(entry - st) / entry * 100, 3)
                for rk, kind, p1 in MANAGE_RULES:
                    row[f"m{e}_{sk}_{rk}"] = round(float(_manage(side, entry, st, H, L, exit_p, kind, p1)), 3)
            for hhmm in ("11:00", "12:00", "13:00", "14:00"):
                j = np.where(mm <= _mins(hhmm))[0][-1]
                row[f"x{e}_{hhmm}"] = round(float(side * (cl[j] / entry - 1) * 100), 3)
    return row


def fade_report(ev):
    cost = CFG.get("fade_cost", 0.1)
    if ev is None or ev.empty:
        return "FADE TEST (real intraday prices): no data yet."
    L = []
    w = L.append
    w(f"FADE TEST with real 1-minute prices: top 10 picks of each list, {ev.day.nunique()} trading days, {len(ev)} stock-days. "
      f"Costs {cost}% per round trip. Everything is closed at 15:15.")
    w("Short = sell at the entry time and buy back at 15:15. Long = buy and sell at 15:15. Yahoo keeps only about 4 weeks of 1-minute data, so this grows week by week.")
    rows = []
    for e in FADE_ENTRIES:
        c = f"r{e}"
        if c in ev:
            x = ev[c].dropna()
            rows.append({"entry time": e + (" (official open)" if e == "09:15" else ""), "trades": len(x),
                         "long avg % (net)": x.mean() - cost, "short avg % (net)": -x.mean() - cost,
                         "short win %": ((-x - cost) > 0).mean() * 100})
    w("\n11) Does the fade survive a realistic entry time? (all picks)")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    rows = []
    for side, pre in (("short", "s"), ("long", "l")):
        for e in ("09:20", "09:30"):
            for k in FADE_STOPS:
                c = f"{pre}{e}_S{k}"
                if c in ev:
                    g = ev[c].dropna()
                    rows.append({"side": side, "entry": e, "stop %": k, "trades": len(g), "avg % (net)": (g - cost).mean(),
                                 "win %": ((g - cost) > 0).mean() * 100, "stopped out %": (g == -k).mean() * 100})
    w("\n12) With a stop-loss (the stop counts as hit if price reaches it at any time)")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    if "r09:20" in ev and ev.gap.notna().any():
        x = ev.dropna(subset=["r09:20", "gap"])
        b = pd.cut(x.gap, [-100, -2, -0.5, 0.5, 2, 100], labels=["gap down 2%+", "gap down 0.5-2%", "flat", "gap up 0.5-2%", "gap up 2%+"])
        t = x.groupby(b, observed=True)["r09:20"].agg(trades="count", short_net=lambda v: (-v - cost).mean(),
                                                     short_win=lambda v: ((-v - cost) > 0).mean() * 100)
        w("\n13) Short at 09:20 by opening gap")
        w(t.round(2).to_string())
    days = sorted(ev.day.unique())
    if len(days) >= 6 and "r09:20" in ev:
        h = len(days) // 2
        a_, b_ = ev[ev.day.isin(days[:h])]["r09:20"].dropna(), ev[ev.day.isin(days[h:])]["r09:20"].dropna()
        w(f"\nStability, short at 09:20 (net): first half of the days {(-a_ - cost).mean():+.2f}% ({len(a_)} trades), "
          f"second half {(-b_ - cost).mean():+.2f}% ({len(b_)} trades)")
    w("   A few weeks of data is a small sample. Stock-days on the same day move together, so treat this as a hint, not proof.")
    return "\n".join(L)


def fade_update(top=10):
    """Test the open-to-close fade with real intraday prices; remembers earlier days (Yahoo only keeps about 30 days)."""
    hist = [json.loads(f.read_text()) for f in sorted((OUT / "history").glob("*.json"))]
    hist = [h for h in hist if "movers" in h]
    f = OUT / "fade_events.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    done = set(old.day.astype(str)) if len(old) else set()
    rows = []
    for a, b in zip(hist[:-1], hist[1:]):
        day = date.fromisoformat(b["asof"])
        if str(day) in done or (date.today() - day).days > 28:
            continue
        picks = a["movers"][:top]
        data = fetch_1m([m["symbol"] for m in picks], day)
        for rank, m in enumerate(picks, 1):
            if m["symbol"] in data:
                r = fade_row(m["symbol"], data[m["symbol"]], day, m.get("official_close") or m.get("close"), rank, a["asof"])
                if r:
                    rows.append(r)
    ev = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if rows:
        ev.to_csv(f, index=False)
    txt = fade_report(ev)
    (OUT / "fade_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0])
    return txt


def bounce_update(P, dates, thr=-2.0):
    """Gap-down bounce with real 1-minute prices: liquid stocks that opened `thr`% or lower vs the previous close."""
    f = OUT / "bounce_events.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    have = "m09:30_S_t2" in old.columns if len(old) else False
    done = set(old[old["m09:30_S_t2"].notna()].day.astype(str)) if have else set()
    ds = [str(d) for d in dates]
    rows = []
    redo = set()
    for k in range(1, len(ds)):
        day = date.fromisoformat(ds[k])
        if str(day) in done or (date.today() - day).days > 28:
            continue
        redo.add(str(day))
        feats = movers_features(P, ds[k - 1])  # the liquid universe as of the previous close
        if feats.empty:
            continue
        res = mover_outcomes(P, feats[["symbol", "close"]].to_dict("records"), ds[k])
        if len(res) < 30:
            continue
        gaps = pd.Series({s: r["gap"] for s, r in res.items()})
        mgap = float(gaps.median())
        pick = feats[feats.symbol.map(gaps) <= thr]
        if pick.empty:
            continue
        data = fetch_1m(list(pick.symbol), day)
        for r in pick.itertuples():
            if r.symbol in data:
                row = fade_row(r.symbol, data[r.symbol], day, r.official_close, 0, ds[k - 1], side=1)
                if row:
                    row.update(prev_ret=round(float(r.today_ret), 2), mgap=round(mgap, 2), sector=r.sector)
                    rows.append(row)
    if rows and len(old):
        old = old[~old.day.astype(str).isin({r["day"] for r in rows})]
    ev = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if rows:
        ev.to_csv(f, index=False)
    txt = bounce_report(ev, thr)
    (OUT / "bounce_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0])
    return txt


def bounce_report(ev, thr=-2.0):
    cost = CFG.get("fade_cost", 0.1)
    if ev is None or ev.empty:
        return "BOUNCE TEST (real intraday prices): no gap-down cases yet."
    L = []
    w = L.append
    w(f"BOUNCE TEST with real 1-minute prices: liquid Nifty 500 stocks (median Rs {CFG['min_median_turnover_cr']}+ crore a day) that opened {abs(thr):g}% or more "
      f"BELOW the previous close. {len(ev)} stock-days on {ev.day.nunique()} trading days. Costs {cost}% per round trip.")
    w("Long = buy at the entry time and sell at 15:15. This is for learning; the sample grows week by week (Yahoo keeps about 4 weeks of 1-minute data).")
    rows = []
    for e in FADE_ENTRIES:
        c = f"r{e}"
        if c in ev:
            x = ev[c].dropna()
            rows.append({"entry time": e + (" (official open)" if e == "09:15" else ""), "trades": len(x),
                         "avg % (net)": x.mean() - cost, "median % (net)": x.median() - cost, "win %": ((x - cost) > 0).mean() * 100})
    w("\n14) Does the bounce survive a realistic entry time?")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    rows = []
    for e in ("09:20", "09:30"):
        for k in FADE_STOPS:
            c = f"l{e}_S{k}"
            if c in ev:
                g = ev[c].dropna()
                rows.append({"entry": e, "stop %": k, "trades": len(g), "avg % (net)": (g - cost).mean(),
                             "win %": ((g - cost) > 0).mean() * 100, "stopped out %": (g == -k).mean() * 100})
    w("\n15) With a stop-loss below the entry")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    if "r09:20" in ev:
        x = ev.dropna(subset=["r09:20"]).copy()

        def st(y):
            return pd.Series({"trades": len(y), "avg % (net)": (y["r09:20"] - cost).mean(),
                              "win %": ((y["r09:20"] - cost) > 0).mean() * 100})
        w("\n16) Long at 09:20, by how the whole market opened (median gap of liquid stocks that day)")
        w(x.groupby(pd.cut(x.mgap, [-100, -0.5, 0.5, 100], labels=["market opened down", "normal", "market opened up"]),
                    observed=True).apply(st).round(2).to_string())
        w("\n17) Long at 09:20, by how the stock moved the day before")
        w(x.groupby(pd.cut(x.prev_ret, [-100, -4, 0, 100], labels=["fell 4%+ the day before", "fell 0-4%", "rose"]),
                    observed=True).apply(st).round(2).to_string())
        days = sorted(x.day.unique())
        if len(days) >= 6:
            h = len(days) // 2
            a_, b_ = x[x.day.isin(days[:h])]["r09:20"], x[x.day.isin(days[h:])]["r09:20"]
            w(f"\nStability, long at 09:20 (net): first half of the days {(a_ - cost).mean():+.2f}% ({len(a_)} trades), "
              f"second half {(b_ - cost).mean():+.2f}% ({len(b_)} trades)")
    if "m09:30_S_t2" in ev:
        md = ev[ev.mgap < -0.5]
        for e in ("09:30", "09:20"):
            if f"mfe{e}" not in ev:
                continue
            rows = {}
            for lab, x in (("all gap-down cases", ev), ("market opened down", md)):
                x = x.dropna(subset=[f"mfe{e}"])
                if not len(x):
                    continue
                r_ = {"cases": len(x), "best point reached (avg %)": x[f"mfe{e}"].mean(), "worst point reached (avg %)": x[f"mae{e}"].mean()}
                for hhmm in ("11:00", "12:00", "13:00", "14:00"):
                    r_[f"result if sold at {hhmm} (avg % net)"] = x[f"x{e}_{hhmm}"].mean() - cost
                r_["result if sold at 15:15 (avg % net)"] = x[f"r{e}"].mean() - cost
                r_["day's high came before 11:00 (%)"] = (x[f"tmax{e}"] <= 105).mean() * 100
                r_["median minutes after the open when the high came"] = x[f"tmax{e}"].median()
                rows[lab] = pd.Series(r_)
            w(f"\n18) How much of the bounce do you keep? Long entered at {e}, sold at different times")
            w(pd.DataFrame(rows).round(2).to_string())
        for e in ("09:30", "09:20"):
            if f"m{e}_S_t2" not in ev:
                continue
            rows = []
            for stop_lab, sk in (("below the morning low", "S"), ("fixed 1%", "F1"), ("fixed 1.5%", "F15")):
                for rule_lab, rk in (("target 1R", "t1"), ("target 2R", "t2"), ("target 3R", "t3"), ("target 4R", "t4"),
                                     ("stop to break-even after +1R, target 3R", "bk"), ("trail 1R behind the high", "tr1"),
                                     ("trail 0.5R behind the high", "tr05"), ("no target, sell at 15:15", "hold")):
                    c = f"m{e}_{sk}_{rk}"
                    g = ev[c].dropna() - cost
                    gd = ev.loc[ev.mgap < -0.5, c].dropna() - cost
                    rows.append({"stop": stop_lab, "rule": rule_lab, "cases": len(g), "avg % net": g.mean(), "win %": (g > 0).mean() * 100,
                                 "market-down cases": len(gd), "avg % net (mkt down)": gd.mean() if len(gd) else np.nan,
                                 "win % (mkt down)": (gd > 0).mean() * 100 if len(gd) else np.nan})
            risk = ev[f"risk{e}_S"].median()
            w(f"\n19) Stops, targets and trailing, long entered at {e}. R = distance from entry to the stop. "
              f"Typical R for 'below the morning low' is {risk:.2f}% of the price (fixed stops: 1% and 1.5%).")
            w(pd.DataFrame(rows).round(2).to_string(index=False))
    w("   Stocks that gap down on the same day often fall together, so the real number of independent cases is smaller than it looks.")
    return "\n".join(L)


def index_gap_test():
    """Many years of daily index data: after a gap-down open, what happens from the open to the close?"""
    import yfinance as yf
    L = []
    w = L.append
    w("INDEX GAP TEST with many years of daily data (Yahoo): index opens below the previous close, then what happens from the open to the close?")
    w("An index is the most liquid thing you can trade (futures / index ETFs), so a pattern here would be far easier to use than one in single stocks.")
    for name, tkr in (("Nifty 50", "^NSEI"), ("Nifty Bank", "^NSEBANK")):
        try:
            d = yf.download(tkr, period="max", interval="1d", auto_adjust=False, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d.dropna(subset=["Open", "High", "Low", "Close"])
            d = d[(d.Open > 0) & (d.High > d.Low) & (d.index >= "2012-01-01")]
        except Exception as e:
            w(f"\n{name}: data not available ({str(e)[:60]})")
            continue
        if len(d) < 500:
            w(f"\n{name}: not enough data")
            continue
        prev = d.Close.shift(1)
        x = pd.DataFrame({"gap": (d.Open / prev - 1) * 100, "oc": (d.Close / d.Open - 1) * 100,
                          "rng": (d.High - d.Low) / d.Open * 100}).dropna()
        x["year"] = x.index.year
        b = pd.cut(x.gap, [-100, -1.5, -1, -0.5, 0.5, 1, 100],
                   labels=["gap down 1.5%+", "gap down 1-1.5%", "gap down 0.5-1%", "flat", "gap up 0.5-1%", "gap up 1%+"])
        t = x.groupby(b, observed=True).apply(lambda y: pd.Series({
            "days": len(y), "avg open-to-close (%)": y.oc.mean(), "went up (%)": (y.oc > 0).mean() * 100,
            "avg day range (%)": y.rng.mean()})).round(2)
        w(f"\n{name}: {len(x)} trading days from {x.index[0].date()} to {x.index[-1].date()}")
        w(t.to_string())
        g = x[x.gap <= -0.5]
        if len(g) >= 20:
            ty = g.groupby("year").apply(lambda y: pd.Series({"gap-down days": len(y), "avg open-to-close (%)": y.oc.mean(),
                                                              "went up (%)": (y.oc > 0).mean() * 100})).round(2)
            w(f"{name}: gap-downs of 0.5%+ year by year (is it steady?)")
            w(ty.to_string())
    w("   Uses the official index opening value. Index futures trade with small costs, but fills at 9:15 can differ from the index open.")
    return "\n".join(L)


def index_update():
    txt = index_gap_test()
    (OUT / "index_gap_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0][:100])
    return txt


ORB_LENS = (15, 30)


def _minute_arrays(d1, day):
    d = d1.copy()
    d.index = pd.to_datetime(d.index)
    if d.index.tz is not None:
        d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)
    d = d[np.array([x == day for x in d.index.date])]
    mm = np.asarray(d.index.hour * 60 + d.index.minute)
    keep = (mm >= 555) & (mm <= 930)
    d, mm = d[keep], mm[keep]
    if len(d) < 200:
        return None
    return d.Open.values, d.High.values, d.Low.values, d.Close.values, mm, d.Volume.values


def orb_row(sym, d1, day, prev_close, rank, list_date):
    """Opening range breakout on real 1-minute prices: after the first 15 / 30 minutes, go with the first 1-minute close beyond the range."""
    arr = _minute_arrays(d1, day)
    if arr is None:
        return None
    op, hi, lo, cl, mm, _vol = arr
    exit_i = np.where(mm <= _mins("15:15"))[0][-1]
    row = dict(list_date=list_date, day=str(day), symbol=sym, rank=rank, open=round(float(op[0]), 2),
               gap=round(float((op[0] / prev_close - 1) * 100), 2) if prev_close else np.nan)
    for n in ORB_LENS:
        or_end = 555 + n
        m_or = mm < or_end
        if m_or.sum() < n - 3:
            continue
        orh, orl = hi[m_or].max(), lo[m_or].min()
        row[f"orpct{n}"] = round(float((orh / orl - 1) * 100), 3)
        if row[f"orpct{n}"] < 0.3:
            continue
        side, j0 = 0, None
        for j in np.where((mm >= or_end) & (mm <= _mins("14:30")))[0]:
            if cl[j] > orh:
                side, j0 = 1, j
                break
            if cl[j] < orl:
                side, j0 = -1, j
                break
        if side == 0 or j0 + 1 >= exit_i - 3:
            continue
        i = j0 + 1
        entry = op[i]
        H, L = hi[i:exit_i + 1], lo[i:exit_i + 1]
        row.update({f"side{n}": side, f"entry{n}": round(float(entry), 2), f"tb{n}": int(mm[i] - 555)})
        for sk, st in (("opp", orl if side == 1 else orh), ("mid", (orh + orl) / 2)):
            if (side == 1 and st >= entry) or (side == -1 and st <= entry):
                continue
            row[f"risk{n}_{sk}"] = round(float(abs(entry - st) / entry * 100), 3)
            for rk, kind, p1 in MANAGE_RULES:
                row[f"o{n}_{sk}_{rk}"] = round(float(_manage(side, entry, st, H, L, cl[exit_i], kind, p1)), 3)
    return row


def orb_report(ev):
    cost = CFG.get("fade_cost", 0.1)
    if ev is None or ev.empty:
        return "OPENING RANGE BREAKOUT TEST (real intraday prices): no data yet."
    L = []
    w = L.append
    w(f"OPENING RANGE BREAKOUT TEST with real 1-minute prices: top 20 picks of each list, {ev.day.nunique()} trading days, {len(ev)} stock-days.")
    w("Rule: wait for the first 15 (or 30) minutes. Then go WITH the first 1-minute close beyond the range high (buy) or range low (sell short), "
      f"entering at the next minute's open. Stop at the other side of the range (or its middle). R = entry-to-stop distance. Costs {cost}% per trade.")
    for n in ORB_LENS:
        c = f"side{n}"
        if c not in ev:
            continue
        x = ev[ev[c].notna()]
        if len(x) < 10:
            continue
        w(f"\n20) Opening range of {n} minutes: {len(x)} breakouts in {len(ev)} stock-days ({100 * len(x) / len(ev):.0f}%); "
          f"buy breakouts {int((x[c] == 1).sum())}, sell breakouts {int((x[c] == -1).sum())}; typical range {x[f'orpct{n}'].median():.1f}% of price")
        rows = []
        for sk, sl in (("opp", "other side of the range"), ("mid", "middle of the range")):
            for rk, rl in (("t1", "target 1R"), ("t2", "target 2R"), ("t3", "target 3R"), ("t4", "target 4R"),
                           ("bk", "break-even after +1R, target 3R"), ("tr1", "trail 1R behind the high"),
                           ("tr05", "trail 0.5R behind the high"), ("hold", "no target, sell at 15:15")):
                col = f"o{n}_{sk}_{rk}"
                if col not in x:
                    continue
                g = x[col].dropna() - cost
                rows.append({"stop at": sl, "rule": rl, "trades": len(g), "avg % net": g.mean(), "win %": (g > 0).mean() * 100,
                             "buy trades avg %": (x.loc[x[c] == 1, col].dropna() - cost).mean(),
                             "sell trades avg %": (x.loc[x[c] == -1, col].dropna() - cost).mean()})
        w(pd.DataFrame(rows).round(2).to_string(index=False))
        w(f"   Typical R with the stop at the other side of the range: {x[f'risk{n}_opp'].median():.2f}% of the price")
    n = 15
    col = f"o{n}_opp_t2"
    if f"side{n}" in ev and col in ev:
        x = ev[ev[f"side{n}"].notna()].copy()
        x["aligned"] = x[f"side{n}"] * x.gap
        w("\n21) 15-minute breakouts (stop at the other side, target 2R): does the opening gap help?")
        t = x.groupby(pd.cut(x.aligned, [-100, -0.5, 0.5, 100], labels=["breakout AGAINST the gap", "no real gap", "breakout WITH the gap"]),
                      observed=True)[col].agg(trades="count", avg=lambda v: (v - cost).mean(), win=lambda v: ((v - cost) > 0).mean() * 100)
        w(t.round(2).to_string())
        w("   ... by time of the breakout")
        t = x.groupby(pd.cut(x[f"tb{n}"], [0, 75, 150, 400], labels=["before 10:30", "10:30 to 11:45", "after 11:45"]),
                      observed=True)[col].agg(trades="count", avg=lambda v: (v - cost).mean(), win=lambda v: ((v - cost) > 0).mean() * 100)
        w(t.round(2).to_string())
        days = sorted(x.day.unique())
        if len(days) >= 6:
            h = len(days) // 2
            a_, b_ = x[x.day.isin(days[:h])][col].dropna() - cost, x[x.day.isin(days[h:])][col].dropna() - cost
            w(f"\nStability (15-minute range, target 2R): first half of the days {a_.mean():+.2f}% ({len(a_)} trades), "
              f"second half {b_.mean():+.2f}% ({len(b_)} trades)")
    w("   A few weeks of data is a small sample; stocks on the same day move together. Treat this as a first look.")
    return "\n".join(L)


def orb_update(top=20):
    """Opening range breakout test; remembers earlier days (Yahoo only keeps about 30 days of 1-minute data)."""
    hist = [json.loads(f.read_text()) for f in sorted((OUT / "history").glob("*.json"))]
    hist = [h for h in hist if "movers" in h]
    f = OUT / "orb_events.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    done = set(old.day.astype(str)) if len(old) else set()
    rows = []
    for a, b in zip(hist[:-1], hist[1:]):
        day = date.fromisoformat(b["asof"])
        if str(day) in done or (date.today() - day).days > 28:
            continue
        picks = a["movers"][:top]
        data = fetch_1m([m["symbol"] for m in picks], day)
        for rank, m in enumerate(picks, 1):
            if m["symbol"] in data:
                r = orb_row(m["symbol"], data[m["symbol"]], day, m.get("official_close") or m.get("close"), rank, a["asof"])
                if r:
                    rows.append(r)
    ev = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if rows:
        ev.to_csv(f, index=False)
    txt = orb_report(ev)
    (OUT / "orb_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0][:110])
    return txt


VWAP_DEVS = (1.0, 1.5, 2.0)


def vwap_row(sym, d1, day, prev_close, rank, list_date):
    """VWAP stretch: price moves 1% / 1.5% / 2% away from the day's VWAP after 09:45. Trade back towards VWAP."""
    arr = _minute_arrays(d1, day)
    if arr is None:
        return None
    op, hi, lo, cl, mm, vol = arr
    exit_i = np.where(mm <= _mins("15:15"))[0][-1]
    tp = (hi + lo + cl) / 3
    cv = np.cumsum(vol)
    vw = np.cumsum(tp * vol) / np.where(cv > 0, cv, np.nan)
    row = dict(list_date=list_date, day=str(day), symbol=sym, rank=rank,
               gap=round(float((op[0] / prev_close - 1) * 100), 2) if prev_close else np.nan)
    for k in VWAP_DEVS:
        side, j0 = 0, None
        for j in np.where((mm >= _mins("09:45")) & (mm <= _mins("14:00")))[0]:
            if not np.isfinite(vw[j]):
                continue
            dev = (cl[j] / vw[j] - 1) * 100
            if abs(dev) >= k:
                side, j0 = (-1 if dev > 0 else 1), j
                break
        if side == 0 or j0 + 1 >= exit_i - 3:
            continue
        i = j0 + 1
        entry = op[i]
        dist = abs(entry - vw[j0])
        if dist / entry * 100 < 0.5 * k:  # price already snapped back at the next open
            continue
        H, L = hi[i:exit_i + 1], lo[i:exit_i + 1]
        row.update({f"side{k}": side, f"tb{k}": int(mm[i] - 555), f"dev{k}": round(float(dist / entry * 100), 3)})
        for sm in (1.0, 1.5):
            stop = entry - side * sm * dist
            for tf in (0.5, 1.0):
                row[f"v{k}_s{sm}_t{tf}"] = round(float(_manage(side, entry, stop, H, L, cl[exit_i], "t", tf / sm)), 3)
            row[f"v{k}_s{sm}_hold"] = round(float(_manage(side, entry, stop, H, L, cl[exit_i], "t", 99)), 3)
    return row


def vwap_report(ev):
    cost = CFG.get("fade_cost", 0.1)
    if ev is None or ev.empty:
        return "VWAP STRETCH TEST (real intraday prices): no data yet."
    L = []
    w = L.append
    w(f"VWAP STRETCH TEST with real 1-minute prices: top 20 picks of each list, {ev.day.nunique()} trading days, {len(ev)} stock-days.")
    w("Rule: after 09:45, when price is 1% / 1.5% / 2% above (below) the day's VWAP, SELL (BUY) at the next minute's open, aiming back towards VWAP. "
      f"The stop is 1x or 1.5x the stretch beyond the entry. Target = half of the way back or all the way back to VWAP. Costs {cost}% per trade.")
    for k in VWAP_DEVS:
        c = f"side{k}"
        if c not in ev:
            continue
        x = ev[ev[c].notna()]
        if len(x) < 10:
            continue
        w(f"\n22) Stretch of {k}% from VWAP: {len(x)} trades in {len(ev)} stock-days; sells (price above VWAP) {int((x[c] == -1).sum())}, "
          f"buys (price below VWAP) {int((x[c] == 1).sum())}; the distance back to VWAP is typically {x[f'dev{k}'].median():.2f}% of the price")
        rows = []
        for sm in (1.0, 1.5):
            for tf, tl in ((0.5, "target halfway back"), (1.0, "target VWAP"), (None, "no target, sell at 15:15")):
                col = f"v{k}_s{sm}_t{tf}" if tf else f"v{k}_s{sm}_hold"
                if col not in x:
                    continue
                g = x[col].dropna() - cost
                rows.append({"stop": f"{sm}x the stretch", "rule": tl, "trades": len(g), "avg % net": g.mean(), "win %": (g > 0).mean() * 100,
                             "buy trades avg %": (x.loc[x[c] == 1, col].dropna() - cost).mean(),
                             "sell trades avg %": (x.loc[x[c] == -1, col].dropna() - cost).mean()})
        w(pd.DataFrame(rows).round(2).to_string(index=False))
    k = 1.5
    col = f"v{k}_s1.5_t1.0"
    if f"side{k}" in ev and col in ev:
        x = ev[ev[f"side{k}"].notna()]
        days = sorted(x.day.unique())
        if len(days) >= 6:
            h = len(days) // 2
            a_, b_ = x[x.day.isin(days[:h])][col].dropna() - cost, x[x.day.isin(days[h:])][col].dropna() - cost
            w(f"\nStability (1.5% stretch, stop 1.5x, target VWAP): first half of the days {a_.mean():+.2f}% ({len(a_)} trades), "
              f"second half {b_.mean():+.2f}% ({len(b_)} trades)")
    w("   A few weeks of data is a small sample; stocks on the same day move together. Treat this as a first look.")
    return "\n".join(L)


def vwap_update(top=20):
    hist = [json.loads(f.read_text()) for f in sorted((OUT / "history").glob("*.json"))]
    hist = [h for h in hist if "movers" in h]
    f = OUT / "vwap_events.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    done = set(old.day.astype(str)) if len(old) else set()
    rows = []
    for a, b in zip(hist[:-1], hist[1:]):
        day = date.fromisoformat(b["asof"])
        if str(day) in done or (date.today() - day).days > 28:
            continue
        picks = a["movers"][:top]
        data = fetch_1m([m["symbol"] for m in picks], day)
        for rank, m in enumerate(picks, 1):
            if m["symbol"] in data:
                r = vwap_row(m["symbol"], data[m["symbol"]], day, m.get("official_close") or m.get("close"), rank, a["asof"])
                if r:
                    rows.append(r)
    ev = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    if rows:
        ev.to_csv(f, index=False)
    txt = vwap_report(ev)
    (OUT / "vwap_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0][:110])
    return txt


SCORECARD_VERSION = "13"  # change this when the scorecard gets new sections, so it is recalculated once
RULES = "movers-v5: Nifty 500, median traded value Rs 100 crore, score volatility+surge, max 3 per sector"


def _bm_panel(P):
    """One table with every Nifty 500 stock-day: today's move, features known at the close, and the next day's result."""
    frames = []
    use_list = len(SECTORS) >= 300
    for sym, a in P.items():
        if len(a["c"]) < 150 or any(w in sym for w in CFG["exclude_words"]) or (use_list and sym not in SECTORS):
            continue
        d = pd.DataFrame({k: a[k] for k in ("o", "h", "l", "c", "v", "tv", "pc", "nt")})
        pc = d.pc.where(d.pc > 0, d.c.shift(1))
        ret = ((d.c / pc - 1) * 100).where(lambda x: x.abs() <= 45)
        rng = d.h - d.l
        avg_rng = rng.rolling(20).mean()
        f = pd.DataFrame({"symbol": sym, "date": pd.to_datetime(a["date"])})
        f["ret"] = ret
        f["gap"] = (d.o / pc - 1) * 100
        f["oc"] = (d.c / d.o - 1) * 100
        f["oh"] = (d.h / d.o - 1) * 100
        f["ol"] = (d.l / d.o - 1) * 100
        f["closepos"] = np.where(rng > 0, (d.c - d.l) / rng.where(rng > 0), np.nan)
        f["med_tv"] = d.tv.rolling(CFG["median_days"], min_periods=40).median()
        f["trades"] = d.nt.rolling(20, min_periods=10).mean()
        f["avg_range_pct"] = avg_rng / d.c * 100
        f["vol_ratio"] = d.v / d.v.rolling(20).mean().shift(1)
        f["range_ratio"] = rng / avg_rng
        f["tight6"] = (d.h.rolling(6).max() - d.l.rolling(6).min()) / d.c * 100
        h52 = d.h.rolling(250, min_periods=120).max()
        f["dist52"] = (h52 - d.c) / h52 * 100
        f["ret20"] = d.c.pct_change(20) * 100
        f["big60"] = (ret.abs() >= 5).rolling(60, min_periods=40).sum()
        near = ((ret.abs() - 5).abs() <= 0.35) | ((ret.abs() - 10).abs() <= 0.35) | ((ret.abs() - 20).abs() <= 0.35)
        f["atlim"] = near & (((ret > 0) & (d.c >= d.h * 0.9995)) | ((ret < 0) & (d.c <= d.l * 1.0005)))
        ok = (d.c >= CFG["min_price"]) & (f.avg_range_pct >= CFG["min_avg_range_pct"]) & ((f.trades >= CFG["min_trades"]) | f.trades.isna())
        f["ok_prev"] = ok.shift(1).fillna(False).astype(bool)
        f["tv_prev"] = f.med_tv.shift(1)
        f["liquid"] = (ok & (f.med_tv >= CFG["min_median_turnover_cr"])).astype(bool)
        f["liq_prev"] = f.liquid.shift(1).fillna(False).astype(bool)
        f["n_ret"], f["n_gap"], f["n_oc"] = f.ret.shift(-1), f.gap.shift(-1), f.oc.shift(-1)
        f["n_range"] = ((d.h - d.l) / d.o * 100).shift(-1)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def bigmoves(P, dates, n=400):
    """Research: liquid stocks that move 8%, 10%, 15% or up to a price limit in ONE day. How often, can you catch them, what came before?"""
    pn = _bm_panel(P)
    first = pd.Timestamp(dates[-n]) if len(dates) >= n else pd.Timestamp(dates[0])
    pn = pn[pn.date >= first]
    days = pn.date.nunique()
    months = max(days / 21.0, 1)
    ev = pn[pn.liq_prev & pn.ret.notna()]
    L = []
    w = L.append
    w(f"BIG MOVES STUDY: Nifty 500 stocks that were liquid the day before (median Rs {CFG['min_median_turnover_cr']:.0f} crore or more traded a day), "
      f"{days} trading days ({str(pn.date.min().date())} to {str(pn.date.max().date())}), about {len(ev) // max(days, 1)} stocks a day.")
    w("'Move' = closing price vs the previous close. Up and down are counted separately.")

    rows = []
    for t in (6, 8, 10, 12, 15):
        up, dn = ev.ret >= t, ev.ret <= -t
        rows.append({"move": f"{t}%+", "up, per month": up.sum() / months, "down, per month": dn.sum() / months,
                     "up, per day": up.sum() / days, "different stocks (up)": ev[up].symbol.nunique(), "different stocks (down)": ev[dn].symbol.nunique()})
    lim = ev[ev.atlim]
    rows.append({"move": "closed at a 5/10/20% price limit", "up, per month": (lim.ret > 0).sum() / months, "down, per month": (lim.ret < 0).sum() / months,
                 "up, per day": (lim.ret > 0).sum() / days, "different stocks (up)": lim[lim.ret > 0].symbol.nunique(),
                 "different stocks (down)": lim[lim.ret < 0].symbol.nunique()})
    w("\n23) How often does a liquid stock move this much in one day?")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    rows = []
    for tier in (40, 100, 300):
        e = pn[pn.ok_prev & (pn.tv_prev >= tier) & pn.ret.notna()]
        rows.append({"traded a day (median)": f"Rs {tier} crore+", "stocks a day": len(e) / max(days, 1),
                     "8%+ up, per month": (e.ret >= 8).sum() / months, "8%+ down, per month": (e.ret <= -8).sum() / months,
                     "10%+ up, per month": (e.ret >= 10).sum() / months, "price limit, up, per month": ((e.ret > 0) & e.atlim).sum() / months})
    w("\n23b) The same by how liquid the stock is (more liquid = fewer big moves)")
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    def dirx(x, s):
        x = x.copy()
        x["gap_d"], x["oc_d"] = x.gap * s, x.oc * s
        x["best_d"] = x.oh if s > 0 else -x.ol
        x["strong"] = (x.closepos >= 0.8) if s > 0 else (x.closepos <= 0.2)
        return x
    for s, nm in ((1, "UP"), (-1, "DOWN")):
        x = dirx(ev[ev.ret * s >= 8], s)
        if len(x) < 20:
            continue
        b = pd.cut(x.gap_d, [-99, 0, 3, 6, 99], labels=["opened against the move", "gap 0 to 3%", "gap 3 to 6%", "gap 6%+"])
        g = x.groupby(b, observed=True).agg(cases=("ret", "count"), avg_gap=("gap_d", "mean"), open_to_close=("oc_d", "mean"),
                                            best_after_open=("best_d", "mean"), strong=("strong", "mean"))
        g.insert(0, "share of events (%)", g.cases / g.cases.sum() * 100)
        g["strong"] = g.strong * 100
        g = g.rename(columns={"strong": "closed near the day's extreme (%)"})
        w(f"\n24) Can you catch an 8%+ {nm} day? {len(x)} events, by how the stock OPENED (numbers are in the direction of the move)")
        w(g.round(2).to_string())
    w("   'open_to_close' is what a buyer (seller) at the official open captured. 'best_after_open' is the best point reached after the open.")

    for s, nm in ((1, "UP"), (-1, "DOWN")):
        x = dirx(ev[(ev.gap * s >= 2)], s)
        if len(x) < 50:
            continue
        b = pd.cut(x.gap_d, [2, 3, 5, 8, 100], labels=["gap 2 to 3%", "gap 3 to 5%", "gap 5 to 8%", "gap 8%+"], right=False)
        g = x.groupby(b, observed=True).agg(cases=("ret", "count"), c8=("ret", lambda v: (v * s >= 8).mean() * 100), c10=("ret", lambda v: (v * s >= 10).mean() * 100),
                                            open_to_close=("oc_d", "mean"), oc3=("oc_d", lambda v: (v >= 3).mean() * 100), oc_m3=("oc_d", lambda v: (v <= -3).mean() * 100),
                                            best_after_open=("best_d", "mean"))
        g = g.rename(columns={"c8": "ended 8%+ away (%)", "c10": "ended 10%+ away (%)", "oc3": "open-to-close +3% or more (%)", "oc_m3": "open-to-close -3% or worse (%)"})
        w(f"\n25) What happens after a gap {nm}? (all liquid stocks that opened 2%+ {'above' if s > 0 else 'below'} the previous close; numbers in the direction of the gap)")
        w(g.round(2).to_string())

    u = pn[pn.liquid & pn.n_ret.notna()].copy()
    feats = [("big60", "days with a 5%+ move in the last 60"), ("avg_range_pct", "usual daily range (%)"), ("vol_ratio", "volume vs 20-day average"),
             ("range_ratio", "today's range vs usual"), ("ret", "today's move (%)"), ("ret20", "20-day move (%)"),
             ("dist52", "distance below the 52-week high (%)"), ("tight6", "6-day range (%)")]
    base8, baseu, based = (u.n_ret.abs() >= 8).mean() * 100, (u.n_ret >= 8).mean() * 100, (u.n_ret <= -8).mean() * 100
    w(f"\n26) What came before? Next-day 8%+ move by group of each feature, measured at the close. All liquid stocks: {base8:.2f}% of stock-days move 8%+ "
      f"(up {baseu:.2f}%, down {based:.2f}%)")
    rows = []
    for ft, lab in feats:
        x = u.dropna(subset=[ft])
        try:
            q = pd.qcut(x[ft], 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        for k in sorted(q.unique()):
            y = x[q == k]
            rows.append({"feature": lab, "group (0 low, 4 high)": int(k), "feature avg": y[ft].mean(), "next-day 8%+ (%)": (y.n_ret.abs() >= 8).mean() * 100,
                         "up 8%+ (%)": (y.n_ret >= 8).mean() * 100, "down 8%+ (%)": (y.n_ret <= -8).mean() * 100, "lift": (y.n_ret.abs() >= 8).mean() * 100 / max(base8, 1e-9)})
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    uu = u.dropna(subset=["vol_ratio", "range_ratio", "big60", "avg_range_pct", "ret", "ret20", "dist52"]).copy()
    uu["absret"] = uu.ret.abs()
    g = uu.groupby("date")
    rk = {c: g[c].rank(pct=True) for c in ("avg_range_pct", "vol_ratio", "range_ratio", "absret", "big60", "ret20")}
    rk["near52"] = g["dist52"].rank(pct=True, ascending=False)
    scores = {"volatility+surge (the current list)": (2 * rk["avg_range_pct"] + rk["vol_ratio"] + rk["range_ratio"]) / 4,
              "surge (volume + range today)": (rk["vol_ratio"] + rk["range_ratio"]) / 2,
              "big mover today + volume": (rk["absret"] + rk["vol_ratio"]) / 2,
              "jumpy (many 5%+ days lately)": rk["big60"],
              "jumpy + surge": (2 * rk["big60"] + rk["vol_ratio"] + rk["range_ratio"]) / 4,
              "jumpy + big mover + volume": (2 * rk["big60"] + rk["absret"] + rk["vol_ratio"]) / 4,
              "breakout (20-day gain, near 52-week high, volume)": (rk["ret20"] + rk["near52"] + rk["vol_ratio"]) / 3}
    nabs = uu.n_ret.abs()
    rows = [{"list": "all liquid stocks", "stock-days": len(uu), "8%+ away (%)": (nabs >= 8).mean() * 100, "up 8%+ (%)": (uu.n_ret >= 8).mean() * 100,
             "down 8%+ (%)": (uu.n_ret <= -8).mean() * 100, "10%+ away (%)": (nabs >= 10).mean() * 100, "average move (%)": nabs.mean(), "lift 8%+": 1.0}]
    best = None
    for nm, sc in scores.items():
        uu["_s"] = sc
        uu["_r"] = uu.groupby("date")["_s"].rank(ascending=False, method="first")
        for top in (10, 20):
            t = uu[uu._r <= top]
            hit = (t.n_ret.abs() >= 8).mean() * 100
            rows.append({"list": f"top {top}: {nm}", "stock-days": len(t), "8%+ away (%)": hit, "up 8%+ (%)": (t.n_ret >= 8).mean() * 100,
                         "down 8%+ (%)": (t.n_ret <= -8).mean() * 100, "10%+ away (%)": (t.n_ret.abs() >= 10).mean() * 100,
                         "average move (%)": t.n_ret.abs().mean(), "lift 8%+": hit / max(base8, 1e-9)})
            if top == 20 and (best is None or hit > best[0]):
                best = (hit, nm, sc.copy())
    w("\n27) Which list finds tomorrow's 8%+ movers best? Top 10 and top 20 of each day (all liquid stocks as the comparison)")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    if best:
        uu["_s"] = best[2]
        uu["_r"] = uu.groupby("date")["_s"].rank(ascending=False, method="first")
        t = uu[uu._r <= 20]
        qa = pd.PeriodIndex(t.date, freq="Q").astype(str)
        qb = pd.PeriodIndex(uu.date, freq="Q").astype(str)
        tb = pd.DataFrame({"top 20: 8%+ away (%)": t.groupby(qa).n_ret.apply(lambda v: (v.abs() >= 8).mean() * 100),
                           "all liquid: 8%+ away (%)": uu.groupby(qb).n_ret.apply(lambda v: (v.abs() >= 8).mean() * 100),
                           "stock-days in top 20": t.groupby(qa).size()}).round(2)
        tb["lift"] = (tb.iloc[:, 0] / tb.iloc[:, 1]).round(1)
        w(f"\n27b) Is the best list ('{best[1]}', top 20) steady by quarter?")
        w(tb.to_string())

    w("\n28) When do 8%+ days happen? Number of liquid stocks with an 8%+ move, by month (results seasons show up as peaks)")
    e8 = ev[ev.ret.abs() >= 8]
    mt = pd.DataFrame({"up": e8[e8.ret > 0].groupby(e8[e8.ret > 0].date.dt.to_period("M")).size(),
                       "down": e8[e8.ret < 0].groupby(e8[e8.ret < 0].date.dt.to_period("M")).size()}).fillna(0).astype(int)
    mt["trading days"] = pn.groupby(pn.date.dt.to_period("M")).date.nunique()
    mt["per day"] = ((mt.up + mt.down) / mt["trading days"]).round(2)
    w(mt.to_string())

    for s, nm in ((1, "UP"), (-1, "DOWN")):
        x = u[(u.ret * s >= 8)]
        if len(x) < 30:
            continue
        w(f"\n29) The day AFTER an 8%+ {nm} day (liquid stocks, {len(x)} cases): does it keep going? Numbers in the direction of the first move")
        w(pd.DataFrame({"cases": [len(x)], "next-day gap": [(x.n_gap * s).mean()], "next-day open-to-close": [(x.n_oc * s).mean()],
                        "next day closes further in the same direction (%)": [((x.n_ret * s) > 0).mean() * 100],
                        "next day another 8%+ (%)": [((x.n_ret * s) >= 8).mean() * 100],
                        "next day gives back 4%+ (%)": [((x.n_ret * s) <= -4).mean() * 100]}).round(2).to_string(index=False))
    w("\n   For learning only. Direction is not predicted by these lists. Stocks that make big moves often do so on company news (results, orders, rumours), which no price list can see. "
      "Samples of big moves are small, so treat all numbers as a first look.")
    txt = "\n".join(L)
    OUT.mkdir(exist_ok=True)
    (OUT / "bigmoves_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0][:140])
    return txt


def _sec_panel(P, tier_min=25):
    """Every NSE stock-day with genuine trading (median traded value at least tier_min crore, enough trades), plus its sector label."""
    frames = []
    for sym, a in P.items():
        if len(a["c"]) < 150 or any(w in sym for w in CFG["exclude_words"]):
            continue
        d = pd.DataFrame({k: a[k] for k in ("o", "h", "l", "c", "v", "tv", "pc", "nt", "dl", "c_off")})
        pc = d.pc.where(d.pc > 0, d.c.shift(1))
        ret = ((d.c / pc - 1) * 100).where(lambda x: x.abs() <= 45)
        rng = d.h - d.l
        avg_rng = rng.rolling(20).mean()
        med_tv = d.tv.rolling(CFG["median_days"], min_periods=40).median()
        trades = d.nt.rolling(20, min_periods=10).mean()
        avg_pct = avg_rng / d.c * 100
        ok = (d.c >= CFG["min_price"]) & (avg_pct >= CFG["min_avg_range_pct"]) & ((trades >= CFG["min_trades"]) | trades.isna()) & (med_tv >= tier_min)
        if not ok.any():
            continue
        f = pd.DataFrame({"symbol": sym, "date": pd.to_datetime(a["date"])})
        f["sector"] = SECTORS_ALL.get(sym)
        f["ret"], f["gap"], f["oc"] = ret, (d.o / pc - 1) * 100, (d.c / d.o - 1) * 100
        f["open"], f["high"], f["low"], f["close"], f["prev_close"], f["official_close"], f["volume"] = d.o, d.h, d.l, d.c, pc, d.c_off, d.v
        f["med_tv"], f["trades"], f["avg_range_pct"] = med_tv, trades, avg_pct
        f["range_today_pct"] = rng / d.c * 100
        f["vol_ratio"] = d.v / d.v.rolling(20).mean().shift(1)
        f["range_ratio"] = rng / avg_rng
        f["tight6"] = (d.h.rolling(6).max() - d.l.rolling(6).min()) / d.c * 100
        f["delivery_ratio"] = d.dl / d.dl.rolling(20).mean().shift(1)
        near = ((ret.abs() - 5).abs() <= 0.35) | ((ret.abs() - 10).abs() <= 0.35) | ((ret.abs() - 20).abs() <= 0.35)
        f["atlim"] = (near & (((ret > 0) & (d.c >= d.h * 0.9995)) | ((ret < 0) & (d.c <= d.l * 1.0005)))).astype(bool)
        f["n_ret"], f["n_gap"], f["n_oc"] = ret.shift(-1), f.gap.shift(-1), f.oc.shift(-1)
        f["n_range"] = ((d.h - d.l) / d.o * 100).shift(-1)
        f["n_hi"], f["n_lo"] = ((d.h / pc - 1) * 100).shift(-1), ((d.l / pc - 1) * 100).shift(-1)
        frames.append(f[ok])
    return pd.concat(frames, ignore_index=True)


def _sector_frame(pn, tier, min_peers=4):
    """Rows of genuinely traded, sector-labelled stocks, with what the OTHER stocks of the same sector did that day."""
    u = pn[(pn.med_tv >= tier) & pn.ret.notna() & pn.sector.notna()].copy()
    if u.empty:
        return u
    u["rc"] = u.ret.clip(-15, 15)
    u["vr"] = u.vol_ratio.clip(0, 6).fillna(1)
    u["rr"] = u.range_ratio.clip(0, 5).fillna(1)
    u["up1"] = (u.rc >= 1).astype(int)
    u["dn1"] = (u.rc <= -1).astype(int)
    g = u.groupby(["date", "sector"])
    n = g.rc.transform("size")
    for c in ("rc", "vr", "rr", "up1", "dn1"):
        u["s_" + c] = g[c].transform("sum")
    m = (n - 1).where(n > 1)
    u["n_sec"], u["n_peers"] = n, n - 1
    u["peer_ret"] = (u.s_rc - u.rc) / m
    u["peer_vr"] = (u.s_vr - u.vr) / m
    u["peer_rr"] = (u.s_rr - u.rr) / m
    same = np.where(u.ret > 0, u.s_up1 - u.up1, np.where(u.ret < 0, u.s_dn1 - u.dn1, np.nan))
    u["same_n"] = same
    u["share_same"] = same / m
    u["sgn"] = np.sign(u.ret)
    u["aligned"] = u.peer_ret * u.sgn
    u["sec_ret"] = u.s_rc / n
    u["absret"] = u.ret.abs()
    u["d_n_ret"], u["d_oc"], u["d_gap"] = u.n_ret * u.sgn, u.n_oc * u.sgn, u.n_gap * u.sgn
    return u[u.n_peers >= min_peers]


def _cand(u, relax=False):
    a, al, sh = (2.0, 0.3, 0.3) if relax else (3.0, 0.5, 0.4)
    return u[(u.absret >= a) & (u.aligned >= al) & (u.share_same >= sh) & ~u.atlim].copy()


def _sector_score(c):
    g = c.groupby("date")
    r = lambda col: g[col].rank(pct=True)
    return (2 * r("avg_range_pct") + r("vol_ratio") + r("range_ratio") + 2 * r("aligned") + r("share_same")) / 7 * 100


def _top_per_day(c, score, top):
    c = c.assign(_s=score)
    c["_r"] = c.groupby("date")["_s"].rank(ascending=False, method="first")
    return c[c._r <= top]


def _wide_for_day(pn, d0, top=10):
    """The More movement list as it would have been on a past day (same ranking, same sector cap)."""
    tier = CFG["sector_min_median_turnover_cr"]
    day = pn[(pn.date == pd.Timestamp(d0)) & (pn.med_tv >= tier) & pn.ret.notna() & ~pn.atlim].dropna(subset=["avg_range_pct", "vol_ratio", "range_ratio"]).copy()
    if day.empty:
        return []
    r = lambda c: day[c].rank(pct=True)
    day["score"] = (2 * r("avg_range_pct") + r("vol_ratio") + r("range_ratio")) / 4 * 100
    out, per = [], {}
    for _, x in day.sort_values("score", ascending=False).iterrows():
        key = x.sector if isinstance(x.sector, str) else "No sector label"
        if per.get(key, 0) >= CFG["sector_cap_new"]:
            continue
        per[key] = per.get(key, 0) + 1
        out.append({"symbol": x.symbol, "sector": x.sector if isinstance(x.sector, str) else None, "close": _clean(x.close), "today_ret": _clean(x.ret), "score": _clean(x.score)})
        if len(out) >= top:
            break
    return out


def wide_history(P, pn, dates, days=45):
    """Save the More movement list in each saved scan, and its next-day results once they exist."""
    ds = [str(d) for d in dates]
    n_new = n_res = 0
    for pf in sorted((OUT / "history").glob("*.json"))[-days:]:
        h = json.loads(pf.read_text())
        if "movers" not in h or h["asof"] not in ds:
            continue
        k, changed = ds.index(h["asof"]), False
        if not h.get("wide"):
            h["wide"] = _wide_for_day(pn, h["asof"])
            changed, n_new = True, n_new + 1
        oc = h.get("outcomes")
        if h.get("wide") and oc and not oc.get("wide_rows") and k + 1 < len(ds):
            oc["wide_rows"] = mover_outcomes(P, h["wide"], ds[k + 1])
            changed, n_res = True, n_res + 1
        if changed:
            pf.write_text(json.dumps(h, indent=1))
    print(f"More movement history: {n_new} lists saved, {n_res} results filled.")


def _stocks_in(view):
    """Every stock dict in the view (lists, sector windows, 52-week highs)."""
    for l in view.get("lists", {}).values():
        yield from l.get("picks", [])
    yield from view.get("high52", [])


def attach_charts(view, P):
    """30-day price line and 52-week low/high for every stock shown."""
    cache = {}
    for d in _stocks_in(view):
        sym = d.get("symbol")
        if sym not in cache:
            a = P.get(sym)
            if a is None or len(a["c"]) < 5:
                cache[sym] = {}
            else:
                cache[sym] = {"sp": [round(float(v), 2) for v in a["c"][-30:]], "lo52": round(float(np.min(a["l"][-250:])), 2), "hi52": round(float(np.max(a["h"][-250:])), 2)}
        d.update(cache[sym])


INDEX_LIST = [("Nifty 50", ["^NSEI"], "main"), ("Bank Nifty", ["^NSEBANK"], "main"), ("India VIX", ["^INDIAVIX"], "main"), ("Sensex", ["^BSESN"], "main"),
              ("Nifty Next 50", ["^NSMIDCP"], "main"),
              ("Nifty IT", ["^CNXIT"], "sectors"), ("Nifty Auto", ["^CNXAUTO"], "sectors"), ("Nifty Pharma", ["^CNXPHARMA"], "sectors"), ("Nifty FMCG", ["^CNXFMCG"], "sectors"),
              ("Nifty Metal", ["^CNXMETAL"], "sectors"), ("Nifty Realty", ["^CNXREALTY"], "sectors"), ("Nifty Media", ["^CNXMEDIA"], "sectors"),
              ("Nifty Energy", ["^CNXENERGY"], "sectors"), ("Nifty Infra", ["^CNXINFRA"], "sectors"), ("Nifty PSU Bank", ["^CNXPSUBANK"], "sectors"),
              ("Nifty Financial Services", ["^CNXFIN", "NIFTY_FIN_SERVICE.NS"], "sectors"), ("Nifty Private Bank", ["NIFTY_PVT_BANK.NS"], "sectors"),
              ("Nifty Oil & Gas", ["NIFTY_OIL_AND_GAS.NS"], "sectors"), ("Nifty Consumer Durables", ["NIFTY_CONSR_DURBL.NS"], "sectors"),
              ("Nifty Healthcare", ["NIFTY_HEALTHCARE.NS"], "sectors"), ("Nifty Commodities", ["^CNXCMDT"], "sectors"), ("Nifty Services", ["^CNXSERVICE"], "sectors")]


def _stats_from_levels(c):
    """Today, 1 week, 1 month, 6 months and 1 year change plus the 52-week range, from a series of index levels."""
    c = c.dropna()
    if len(c) < 3:
        return None
    last = float(c.iloc[-1])

    def back(n):
        return round((last / float(c.iloc[-1 - n]) - 1) * 100, 2) if len(c) > n else None
    w = c.iloc[-252:]
    hi, lo = float(w.max()), float(w.min())
    return {"close": round(last, 2), "d1": back(1), "w1": back(5), "m1": back(21), "m6": back(126), "y1": back(252),
            "hi52": round(hi, 2), "lo52": round(lo, 2), "pos52": int(round((last - lo) / (hi - lo) * 100)) if hi > lo else None, "date": str(c.index[-1].date())}


def fetch_indices(asof):
    """Official NSE indices from Yahoo (main and sector). Any index Yahoo does not return is skipped quietly."""
    try:
        import yfinance as yf
    except Exception:
        return {}
    ticks = sorted({tk for _, tks, _ in INDEX_LIST for tk in tks})
    try:
        df = yf.download(ticks, period="2y", interval="1d", progress=False, auto_adjust=False, group_by="ticker", threads=False)
    except Exception as e:
        print("Indices skipped:", str(e)[:100])
        return {}
    out = {"main": [], "sectors": []}
    for nm, tks, kind in INDEX_LIST:
        for tk in tks:
            try:
                sr = df[tk]["Close"].dropna()
                if len(sr) < 30 or (pd.Timestamp(asof) - pd.Timestamp(sr.index[-1])).days > 4:
                    continue
                st = _stats_from_levels(sr)
                if st:
                    st["name"] = nm
                    out[kind].append(st)
                    break
            except Exception:
                continue
    print(f"Official indices: {len(out['main'])} main, {len(out['sectors'])} sector.")
    return out


def sector_baskets(pn, asof):
    """Our own sector figures: the average move of each NSE sector's genuinely traded stocks, chained into a level."""
    x = pn[(pn.med_tv >= CFG["sector_min_median_turnover_cr"]) & pn.ret.notna() & pn.sector.notna()]
    if x.empty:
        return []
    r = x.assign(rc=x.ret.clip(-15, 15)).groupby(["date", "sector"]).rc.mean().unstack("sector")
    out = []
    for nm in r.columns:
        s = r[nm].dropna()
        if len(s) < 40 or (pd.Timestamp(asof) - s.index[-1]).days > 4:
            continue
        st = _stats_from_levels((1 + s / 100).cumprod() * 100)
        if st:
            st["name"], st["close"], st["hi52"], st["lo52"] = nm, None, None, None
            out.append(st)
    print(f"Sector baskets: {len(out)} sectors.")
    return out


def _swing_for_day(sp, d0, top=10):
    floor = CFG["screen_min_median_turnover_cr"]
    x = sp[(sp.date == pd.Timestamp(d0)) & (sp.med_tv >= floor) & ~sp.atlim & sp.ret.notna()]
    b = x[(x.new_high | (x.dist52 <= 2)) & (x.vol_ratio >= 1.5)].sort_values("vol_ratio", ascending=False).head(top)
    return [{"symbol": r.symbol, "sector": r.sector if isinstance(r.sector, str) else None, "close": _clean(r.close)} for r in b.itertuples()]


def swing_history(sp, dates, days=45):
    """Keep each day's swing list in its saved scan (rebuilt from past data for older days)."""
    ds = [str(d) for d in dates]
    n = 0
    for pf in sorted((OUT / "history").glob("*.json"))[-days:]:
        h = json.loads(pf.read_text())
        if "movers" not in h or h["asof"] not in ds or h.get("swing") is not None:
            continue
        h["swing"] = _swing_for_day(sp, h["asof"])
        pf.write_text(json.dumps(h, indent=1))
        n += 1
    print(f"Swing history: {n} lists saved.")


def swing_track(P, days=45):
    """How each past swing list did after 1 day, 1 week (5), 15 and 30 trading days, and whether it still looks good."""
    lists, agg = [], {1: [], 5: [], 15: [], 30: []}
    for pf in sorted((OUT / "history").glob("*.json"))[-days:]:
        h = json.loads(pf.read_text())
        if not h.get("swing"):
            continue
        d0, picks = pd.Timestamp(h["asof"]), []
        for p in h["swing"]:
            a = P.get(p["symbol"])
            if a is None:
                continue
            sd, c = pd.to_datetime(a["date"]), np.asarray(a["c"], float)
            i0 = int(sd.searchsorted(d0))
            if i0 >= len(sd) or sd[i0] != d0 or i0 >= len(c):
                continue
            ref = float(c[i0])
            row = {"symbol": p["symbol"], "sector": p.get("sector"), "ref": round(ref, 2)}
            for hz in agg:
                j = i0 + hz
                row[f"h{hz}"] = round((c[j] / ref - 1) * 100, 2) if j < len(c) else None
                if row[f"h{hz}"] is not None:
                    agg[hz].append(row[f"h{hz}"])
            now, since = (c[-1] / ref - 1) * 100, len(c) - 1 - i0
            sma = float(np.mean(c[-20:]))
            row["now"], row["days"] = round(float(now), 2), int(since)
            row["status"] = "done" if since >= 30 else "weak" if (now <= -5 or (now < 0 and c[-1] < sma)) else "good" if (now > 0 and c[-1] >= sma) else "watch"
            picks.append(row)
        if picks:
            lists.append({"date": h["asof"], "picks": picks})
    lists.sort(key=lambda z: z["date"], reverse=True)
    summ = {f"h{k}": {"avg": round(float(np.mean(v)), 2), "up": int(sum(1 for x in v if x > 0)), "n": len(v)} for k, v in agg.items() if v}
    print(f"Swing tracker: {len(lists)} lists followed.")
    return {"summary": summ, "lists": lists}


def _png(size):
    import struct, zlib
    y, x = np.mgrid[0:size, 0:size].astype(float)
    t = (x + y) / (2 * size)
    img = np.zeros((size, size, 4), np.uint8)
    img[..., 0], img[..., 1], img[..., 2], img[..., 3] = (29 + 9 * t), (58 + 100 * t), (138 + 90 * t), 255
    r = size * 0.22
    cx, cy = np.clip(x, r, size - r), np.clip(y, r, size - r)
    img[..., 3] = np.where((x - cx) ** 2 + (y - cy) ** 2 <= r * r, 255, 0)
    for k, (h, col) in enumerate(((0.30, (11, 154, 74)), (0.46, (255, 255, 255)), (0.62, (212, 48, 58)))):
        x0 = int(size * (0.2 + 0.22 * k)); w = int(size * 0.13); y1 = int(size * 0.78); y0 = int(size * (0.78 - h))
        img[y0:y1, x0:x0 + w, :3] = col
        img[int(y0 - size * 0.07):int(y1 + size * 0.05), x0 + w // 2 - max(size // 90, 1):x0 + w // 2 + max(size // 90, 1), :3] = col
    raw = b"".join(b"\x00" + img[i].tobytes() for i in range(size))
    ch = lambda tag, d: struct.pack(">I", len(d)) + tag + d + struct.pack(">I", zlib.crc32(tag + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 9)) + ch(b"IEND", b"")


def write_phone_app_files():
    """Files that let people add the dashboard to the phone home screen like an app (written into docs/)."""
    d = BASE / "docs"
    d.mkdir(exist_ok=True)
    (d / "manifest.webmanifest").write_text(json.dumps({"name": "Tomorrow's Movers", "short_name": "Movers", "start_url": "./", "scope": "./", "display": "standalone",
        "background_color": "#f2f5fa", "theme_color": "#2563eb", "icons": [{"src": "icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}]}, indent=1))
    (d / "sw.js").write_text("""try{importScripts('https://cdn.onesignal.com/sdks/web/v16/OneSignalSDK.sw.js')}catch(e){}
const C='mv-v1';
self.addEventListener('install',e=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==C).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const r=e.request;if(r.method!=='GET'||!r.url.startsWith(self.location.origin))return;
e.respondWith(fetch(r,{cache:'no-store'}).then(res=>{const cp=res.clone();caches.open(C).then(c=>c.put(r,cp));return res}).catch(()=>caches.match(r)))});
""")
    for n in (192, 512):
        (d / f"icon-{n}.png").write_bytes(_png(n))


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 3)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _why(usual, vol):
    """One plain sentence on why a stock is on the list."""
    try:
        s = f"Swings about {float(usual):.1f}% on a normal day"
    except (TypeError, ValueError):
        return "Moves a lot on a normal day."
    if vol is None or not np.isfinite(vol):
        return s + "."
    if vol >= 1.5:
        s += f" and traded {vol:.1f}x its usual volume today"
    elif vol >= 0.8:
        s += ", with normal trading volume today"
    else:
        s += ", but was quieter than usual today"
    return s + "."


def sector_pick(pn, asof, top=10):
    """Tonight's broad list: ALL genuinely traded NSE stocks ranked by usual volatility + volume surge. The sector is shown as context only
    (the study showed that requiring the sector to agree did not find tomorrow's movers better)."""
    tier = CFG["sector_min_median_turnover_cr"]
    d0 = pd.Timestamp(asof)
    day = pn[(pn.date == d0) & (pn.med_tv >= tier) & pn.ret.notna() & ~pn.atlim].dropna(subset=["avg_range_pct", "vol_ratio", "range_ratio"]).copy()
    out = {"sector_picks": [], "sector_top": []}
    if day.empty:
        return out
    sf = _sector_frame(pn[pn.date == d0], tier, min_peers=2)
    sec = sf.groupby("sector").agg(n=("rc", "size"), sec_ret=("rc", "mean"), up=("up1", "sum"), down=("dn1", "sum"), surge=("vr", "mean")) if len(sf) else pd.DataFrame()
    r = lambda col: day[col].rank(pct=True)
    day["score"] = (2 * r("avg_range_pct") + r("vol_ratio") + r("range_ratio")) / 4 * 100
    day = day.sort_values("score", ascending=False)
    picks, per = [], {}
    for _, x in day.iterrows():
        key = x.sector if isinstance(x.sector, str) else "No sector label"
        if per.get(key, 0) >= CFG["sector_cap_new"]:
            continue
        per[key] = per.get(key, 0) + 1
        d = {k: _clean(x[k]) for k in ("symbol", "sector", "close", "open", "high", "low", "prev_close", "official_close", "volume", "vol_ratio",
                                       "range_today_pct", "avg_range_pct", "tight6", "delivery_ratio", "trades", "score")}
        d["today_ret"] = _clean(x.ret)
        d["median_turnover_cr"] = _clean(x.med_tv)
        d["rank"], d["usual_move"], d["volume_x"] = len(picks) + 1, _clean(x.avg_range_pct), _clean(x.vol_ratio)
        d["why"] = _why(x.avg_range_pct, x.vol_ratio)
        if key in per and isinstance(x.sector, str) and x.sector in sec.index:
            s_ = sec.loc[x.sector]
            d["peer_txt"] = f"{x.sector} today: average {s_.sec_ret:+.1f}%, {int(s_.up)} of {int(s_.n)} stocks up 1%+, {int(s_.down)} down 1%+"
        else:
            d["peer_txt"] = "No NSE sector label"
        picks.append(d)
        if len(picks) >= top:
            break
    cnt = pd.Series([p["sector"] or "No sector label" for p in picks]).value_counts() if picks else pd.Series(dtype=int)
    if len(sec):
        sec = sec[sec.n >= 6]
        sec = sec.reindex(sec.sec_ret.abs().sort_values(ascending=False).index).head(6)
        out["sector_top"] = [{"sector": s, "n": int(q.n), "avg": _clean(q.sec_ret), "up": int(q.up), "down": int(q.down), "surge": _clean(q.surge),
                              "picks": int(cnt.get(s, 0))} for s, q in sec.iterrows()]
    out["sector_picks"] = picks
    secall = sf.groupby("sector").agg(n=("rc", "size"), move=("rc", "mean"), up=("up1", "sum"), down=("dn1", "sum")) if len(sf) else pd.DataFrame()

    def blocks(df):
        res = []
        for nm, q in secall.iterrows():
            g = df[df.sector == nm].head(6)
            if len(g) < 1:
                continue
            ps = []
            for k_, (_, x) in enumerate(g.iterrows(), 1):
                ps.append({"rank": k_, "symbol": x.symbol, "sector": nm, "close": _clean(x.close), "today_ret": _clean(x.ret), "usual_move": _clean(x.avg_range_pct),
                           "volume_x": _clean(x.vol_ratio), "why": _why(x.avg_range_pct, x.vol_ratio)})
            res.append({"name": nm, "move": _clean(q.move), "up": int(q.up), "down": int(q.down), "n": int(q.n), "picks": ps})
        res.sort(key=lambda z: -abs(z["move"] or 0))
        return res
    out["sector_all"] = blocks(day)
    ez = pn[(pn.date == d0) & (pn.med_tv >= CFG["min_median_turnover_cr"]) & pn.ret.notna() & ~pn.atlim].dropna(subset=["avg_range_pct", "vol_ratio", "range_ratio"]).copy()
    if len(SECTORS) >= 300:
        ez = ez[ez.symbol.isin(list(SECTORS))]
    if len(ez):
        re_ = lambda col: ez[col].rank(pct=True)
        ez["score"] = (2 * re_("avg_range_pct") + re_("vol_ratio") + re_("range_ratio")) / 4 * 100
        out["sector_all_easy"] = blocks(ez.sort_values("score", ascending=False))
    else:
        out["sector_all_easy"] = []
    out["sector_note"] = {"tier": tier, "stocks_ranked": int(len(day))}
    print(f"Broad picks: {len(picks)} stocks from {len(cnt)} groups ({len(day)} genuinely traded stocks ranked).")
    return out


def sector_study(pn, dates, n=400):
    """Research: do stocks that move TOGETHER with their sector peers move more (or keep going) the next day?"""
    first = pd.Timestamp(dates[-n]) if len(dates) >= n else pd.Timestamp(dates[0])
    pn = pn[pn.date >= first]
    days = pn.date.nunique()
    L = []
    w = L.append
    w(f"SECTOR STUDY: all NSE stocks with genuine trading and a sector label, {days} trading days ({str(pn.date.min().date())} to {str(pn.date.max().date())}).")
    w("Sector = NSE industry. For every stock, 'peers' are the OTHER genuinely traded stocks of the same sector that day. "
      "'Aligned peer move' = average peer move in the direction of the stock's own move (positive = the sector moved the same way).")
    rows = []
    for tier in (25, 50, 100):
        x = pn[pn.med_tv >= tier]
        lab = x[x.sector.notna()]
        u = _sector_frame(pn, tier)
        rows.append({"median traded a day": f"Rs {tier} crore+", "stocks a day": len(x) / days, "with a sector label": len(lab) / days,
                     "in a sector with 5+ stocks": len(u) / days, "sectors": lab.sector.nunique(),
                     "liquid stocks per sector": (u.n_sec.mean() if len(u) else np.nan)})
    w("\n30) How many stocks pass the genuine-trading test (at least 10,000 trades a day, price Rs 50+, not at a price limit)?")
    w(pd.DataFrame(rows).round(1).to_string(index=False))

    tier = CFG["sector_min_median_turnover_cr"]
    u = _sector_frame(pn, tier)
    if u.empty or u.n_ret.notna().sum() < 500:
        w("\nNot enough sector-labelled data for the tests (is the sector list available?).")
        txt = "\n".join(L)
        (OUT / "sector_report.txt").write_text(txt, encoding="utf-8")
        write_evaluation()
        return txt

    def line(t):
        t = t[t.n_ret.notna()]
        if not len(t):
            return None
        return {"stock-days": len(t), "per day": len(t) / days, "next day closed 4%+ away (%)": (t.n_ret.abs() >= 4).mean() * 100,
                "6%+ (%)": (t.n_ret.abs() >= 6).mean() * 100, "8%+ (%)": (t.n_ret.abs() >= 8).mean() * 100,
                "avg day range (%)": t.n_range.mean(), "kept the same direction (%)": (t.d_n_ret > 0).mean() * 100,
                "avg close vs prev close, in that direction (%)": t.d_n_ret.mean(), "avg open-to-close, in that direction (%)": t.d_oc.mean()}

    mv = u[(u.absret >= 4) & ~u.atlim & u.n_ret.notna()]
    w(f"\n31) Does it matter what the sector did? Liquid stocks (Rs {tier} crore+) that moved 4%+ today ({len(mv)} cases). Next day, by what their sector peers did today")
    b = pd.cut(mv.aligned, [-99, -0.5, 0.5, 1.5, 99], labels=["peers moved the OPPOSITE way", "peers flat", "peers moved the same way, mildly", "peers moved the same way, strongly"])
    rows = [dict(group=str(k), **line(g)) for k, g in mv.groupby(b, observed=True) if len(g) >= 20]
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    b = pd.cut(mv.share_same, [-0.01, 0.25, 0.5, 0.75, 1.01], labels=["under 25% of peers moved the same way", "25 to 50%", "50 to 75%", "75%+"])
    w("   ... by the share of sector peers that moved 1%+ the same way")
    rows = [dict(group=str(k), **line(g)) for k, g in mv.groupby(b, observed=True) if len(g) >= 20]
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    al = u[(u.absret >= 1) & u.n_ret.notna()]
    w(f"   Comparison, all stocks that moved 1%+ today ({len(al)} cases): " +
      ", ".join(f"{k} {v:.2f}" for k, v in (line(al) or {}).items() if k in ("next day closed 4%+ away (%)", "avg day range (%)", "kept the same direction (%)")))

    sd = u.assign(nrc=u.n_ret.clip(-15, 15)).assign(nabs=lambda x: x.nrc.abs(), big4=lambda x: (x.n_ret.abs() >= 4).astype(float).where(x.n_ret.notna()))
    sd = sd.groupby(["date", "sector"]).agg(n=("rc", "size"), sec_ret=("rc", "mean"), nxt=("nrc", "mean"), nabs=("nabs", "mean"),
                                            big=("big4", "mean"), rng=("n_range", "mean")).reset_index()
    sd = sd[(sd.n >= 6) & sd.nxt.notna()]
    sd["rk"] = sd.groupby("date").sec_ret.transform(lambda x: x.abs().rank(ascending=False, method="first"))
    sd["cont"] = sd.nxt * np.sign(sd.sec_ret)
    rows = []
    for lab, m in (("top 3 sectors by size of today's move", sd.rk <= 3), ("all other sectors", sd.rk > 3),
                   ("sector moved 1.5%+ (either way)", sd.sec_ret.abs() >= 1.5), ("sector moved less than 0.5%", sd.sec_ret.abs() < 0.5)):
        x = sd[m]
        rows.append({"sector-days": lab, "cases": len(x), "avg stock move next day (%)": x.nabs.mean(), "stocks closing 4%+ away (%)": x.big.mean() * 100,
                     "avg day range (%)": x.rng.mean(), "sector kept going (%)": (x.cont > 0).mean() * 100, "avg sector move in that direction (%)": x.cont.mean()})
    w("\n32) Do hot sectors stay hot? Sectors with 6+ genuinely traded stocks, next day")
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    uu = u.dropna(subset=["avg_range_pct", "vol_ratio", "range_ratio"]).copy()
    allr = line(uu)
    rows = [dict(list="all genuinely traded stocks", **allr)]
    g = uu.groupby("date")
    base_s = (2 * g.avg_range_pct.rank(pct=True) + g.vol_ratio.rank(pct=True) + g.range_ratio.rank(pct=True)) / 4 * 100
    mvall = uu[(uu.absret >= 3) & ~uu.atlim]
    gm = mvall.groupby("date")
    mv_s = (2 * gm.avg_range_pct.rank(pct=True) + gm.vol_ratio.rank(pct=True) + gm.range_ratio.rank(pct=True)) / 4 * 100
    cands = {"new: sector-confirmed movers": (_cand(uu), None), "new, strong sector move only": (_cand(uu)[lambda x: (x.aligned >= 1.5) & (x.share_same >= 0.5)], None)}
    best_new = None
    for top in (10, 20):
        t = _top_per_day(uu, base_s.reindex(uu.index), top)
        rows.append({"list": f"top {top}: usual volatility + surge (no sector check)", **line(t)})
        t = _top_per_day(mvall, mv_s, top)
        rows.append({"list": f"top {top}: movers of 3%+ today, same ranking, no sector check", **line(t)})
        for nm, (c, _) in cands.items():
            if len(c):
                t = _top_per_day(c, _sector_score(c), top)
                r_ = line(t)
                if r_:
                    rows.append({"list": f"top {top}: {nm}", **r_})
                    if nm.startswith("new: ") and top == 20:
                        best_new = t
    w(f"\n33) Which list finds tomorrow's movers? Top 10 and top 20 each day (Rs {tier} crore+ stocks; the first row is the comparison)")
    t33 = pd.DataFrame(rows)
    t33["lift 4%+"] = t33["next day closed 4%+ away (%)"] / max(allr["next day closed 4%+ away (%)"], 1e-9)
    w(t33.round(2).to_string(index=False))

    rows = []
    for tr in (25, 50, 100):
        ut = _sector_frame(pn, tr).dropna(subset=["avg_range_pct", "vol_ratio", "range_ratio"])
        c = _cand(ut)
        if len(c):
            t = _top_per_day(c, _sector_score(c), 20)
            r_ = line(t)
            a_ = line(ut)
            if r_ and a_:
                rows.append({"median traded a day": f"Rs {tr} crore+", "picks a day": r_["per day"], "picks: 4%+ away (%)": r_["next day closed 4%+ away (%)"],
                             "all: 4%+ away (%)": a_["next day closed 4%+ away (%)"], "lift": r_["next day closed 4%+ away (%)"] / max(a_["next day closed 4%+ away (%)"], 1e-9),
                             "picks: 8%+ (%)": r_["8%+ (%)"], "all: 8%+ (%)": a_["8%+ (%)"], "kept direction (%)": r_["kept the same direction (%)"]})
    w("\n33b) The new top 20 at different liquidity levels")
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    if best_new is not None and len(best_new):
        qa = pd.PeriodIndex(best_new.date, freq="Q").astype(str)
        qb = pd.PeriodIndex(uu.date, freq="Q").astype(str)
        tb = pd.DataFrame({"picks: 4%+ away (%)": best_new.groupby(qa).n_ret.apply(lambda v: (v.abs() >= 4).mean() * 100),
                           "all: 4%+ away (%)": uu.groupby(qb).n_ret.apply(lambda v: (v.abs() >= 4).mean() * 100),
                           "kept direction (%)": best_new.groupby(qa).d_n_ret.apply(lambda v: (v > 0).mean() * 100),
                           "avg in direction (%)": best_new.groupby(qa).d_n_ret.mean(), "stock-days": best_new.groupby(qa).size()}).round(2)
        tb["lift"] = (tb.iloc[:, 0] / tb.iloc[:, 1]).round(1)
        w("\n34) Is the new top 20 steady by quarter?")
        w(tb.to_string())
    w("\n   For learning only. 'Kept the same direction' = the stock closed next day further in the direction it moved today (about 50% would be a coin flip). "
      "Stocks of one sector move together, so the real number of independent cases is smaller than it looks.")
    txt = "\n".join(L)
    OUT.mkdir(exist_ok=True)
    (OUT / "sector_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0][:140])
    return txt


from numpy.lib.stride_tricks import sliding_window_view


def _scr_panel(P, floor=10):
    """Daily-chart screens (NR7, 52-week high, retracement zone) for ALL NSE stocks with genuine trading, with what happened after."""
    W = 120
    frames = []
    for sym, a in P.items():
        if len(a["c"]) < 160 or any(w in sym for w in CFG["exclude_words"]):
            continue
        d = pd.DataFrame({k: a[k] for k in ("o", "h", "l", "c", "v", "tv", "pc", "nt", "dl", "c_off")})
        med_tv = d.tv.rolling(CFG["median_days"], min_periods=40).median()
        trades = d.nt.rolling(20, min_periods=10).mean()
        rng = d.h - d.l
        avg_rng = rng.rolling(20).mean()
        avg_pct = avg_rng / d.c * 100
        ok = (d.c >= CFG["min_price"]) & (med_tv >= floor) & (avg_pct >= CFG["min_avg_range_pct"]) & ((trades >= CFG["screen_min_trades"]) | trades.isna())
        if not ok.any():
            continue
        pc = d.pc.where(d.pc > 0, d.c.shift(1))
        ret = ((d.c / pc - 1) * 100).where(lambda x: x.abs() <= 45)
        n = len(d)
        hi, lo, cl = d.h.values, d.l.values, d.c.values
        retr, swing, dsince = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        if n > W:
            wh, wl = sliding_window_view(hi, W), sliding_window_view(lo, W)
            iH = wh.argmax(axis=1)
            r_ = np.arange(len(wh))
            Hv, Lv = wh[r_, iH], np.minimum.accumulate(wl, axis=1)[r_, iH]
            span = Hv - Lv
            with np.errstate(invalid="ignore", divide="ignore"):
                retr[W - 1:] = np.where(span > 0, (Hv - cl[W - 1:]) / span, np.nan)
                swing[W - 1:] = np.where(Lv > 0, (Hv / Lv - 1) * 100, np.nan)
            dsince[W - 1:] = (W - 1) - iH
        f = pd.DataFrame({"symbol": sym, "date": pd.to_datetime(a["date"])})
        f["sector"] = SECTORS_ALL.get(sym)
        f["ret"] = ret
        f["open"], f["high"], f["low"], f["close"], f["prev_close"], f["official_close"], f["volume"] = d.o, d.h, d.l, d.c, pc, d.c_off, d.v
        f["med_tv"], f["trades"], f["avg_range_pct"] = med_tv, trades, avg_pct
        f["range_today_pct"] = rng / d.c * 100
        f["range_x"] = rng / avg_rng
        f["vol_ratio"] = d.v / d.v.rolling(20).mean().shift(1)
        f["tight6"] = (d.h.rolling(6).max() - d.l.rolling(6).min()) / d.c * 100
        f["delivery_ratio"] = d.dl / d.dl.rolling(20).mean().shift(1)
        f["nr7"] = ((rng <= rng.rolling(7).min()) & (rng > 0)).astype(bool)
        f["inside"] = ((d.h <= d.h.shift(1)) & (d.l >= d.l.shift(1))).astype(bool)
        h250 = d.h.shift(1).rolling(250, min_periods=200).max()
        f["new_high"] = (d.h > h250).astype(bool)
        top_ = np.maximum(h250, d.h)
        f["dist52"] = np.where(h250.notna(), (top_ - d.c) / top_ * 100, np.nan)
        f["retr"], f["swing"], f["dsince"] = retr, swing, dsince
        f["bull"] = ((d.c > d.h.shift(1)) & (d.c >= d.o)).astype(bool)
        o1 = d.o.shift(-1)
        for k in (5, 10, 20):
            f[f"f{k}"] = (d.c.shift(-k) / o1 - 1) * 100
        f["mae10"] = (d.l.shift(-1)[::-1].rolling(10).min()[::-1] / o1 - 1) * 100
        f["mfe10"] = (d.h.shift(-1)[::-1].rolling(10).max()[::-1] / o1 - 1) * 100
        f["n_open"], f["n_high"], f["n_low"], f["n_close"] = o1, d.h.shift(-1), d.l.shift(-1), d.c.shift(-1)
        f["n_ret"] = ret.shift(-1)
        f["n_range"] = ((d.h - d.l) / d.o * 100).shift(-1)
        near = ((ret.abs() - 5).abs() <= 0.35) | ((ret.abs() - 10).abs() <= 0.35) | ((ret.abs() - 20).abs() <= 0.35)
        f["atlim"] = (near & (((ret > 0) & (d.c >= d.h * 0.9995)) | ((ret < 0) & (d.c <= d.l * 1.0005)))).astype(bool)
        frames.append(f[ok])
    return pd.concat(frames, ignore_index=True)


def screen_pick(sp, asof):
    """Tonight's NR7, 52-week-high and 52-65% pullback lists."""
    floor = CFG["screen_min_median_turnover_cr"]
    x = sp[(sp.date == pd.Timestamp(asof)) & (sp.med_tv >= floor) & ~sp.atlim & sp.ret.notna()].copy()
    keys = ("symbol", "sector", "close", "open", "high", "low", "prev_close", "official_close", "volume", "vol_ratio",
            "range_today_pct", "avg_range_pct", "tight6", "delivery_ratio", "trades")

    def pack(r, tags):
        d = {k: _clean(r[k]) for k in keys}
        d["today_ret"], d["median_turnover_cr"], d["score"], d["tags"] = _clean(r.ret), _clean(r.med_tv), None, tags
        d["peer_txt"] = None if isinstance(r.sector, str) else "No NSE sector label"
        return d
    out = {"nr7": [], "high52": [], "zone": []}
    if x.empty:
        return {"screens": out}
    a = x[x.nr7].copy()
    a["_k"] = a.range_x
    for _, r in a.sort_values("_k").head(10).iterrows():
        tg = ["Narrowest range in 7 days", f"Range {r.range_x:.1f}x usual"]
        if r.inside:
            tg.append("Inside day")
        if pd.notna(r.dist52):
            tg.append(f"{r.dist52:.0f}% below 52-week high")
        out["nr7"].append(pack(r, tg))
    b = x[(x.new_high | (x.dist52 <= 2)) & (x.vol_ratio >= 1.5)].sort_values("vol_ratio", ascending=False).head(10)
    for _, r in b.iterrows():
        out["high52"].append(pack(r, ["New 52-week high" if r.new_high else f"{r.dist52:.1f}% from 52-week high", f"Volume {r.vol_ratio:.1f}x normal"]))
    z = x[(x.swing >= 25) & x.dsince.between(3, 60) & x.retr.between(0.52, 0.65)].copy()
    z["_k"] = z.bull.astype(int) * 1000 + z.swing
    for _, r in z.sort_values("_k", ascending=False).head(10).iterrows():
        tg = [f"Pulled back {r.retr * 100:.0f}% of a {r.swing:.0f}% rise", f"High was {int(r.dsince)} days ago"]
        tg.append("Bullish day: closed above yesterday's high" if r.bull else "No bullish day yet")
        out["zone"].append(pack(r, tg))
    print(f"Screens: NR7 {len(out['nr7'])}, 52-week high {len(out['high52'])}, 52-65% zone {len(out['zone'])} "
          f"(of {len(x)} genuinely traded stocks, Rs {floor} crore+).")
    return {"screens": out, "screen_note": {"floor": floor, "stocks": int(len(x))}}


def screen_study(sp, dates, n=400):
    """Research: NR7, 52-week high and the 52-65% retracement zone on ALL genuinely traded NSE stocks."""
    first = pd.Timestamp(dates[-n]) if len(dates) >= n else pd.Timestamp(dates[0])
    sp = sp[sp.date >= first]
    days = sp.date.nunique()
    months = max(days / 21.0, 1)
    cost = CFG.get("fade_cost", 0.1)
    floor = CFG["screen_min_median_turnover_cr"]
    L = []
    w = L.append
    w(f"SCREEN STUDY: NR7, 52-week high and the 52% to 65% pullback zone, all NSE stocks with genuine trading ({days} trading days, "
      f"{str(sp.date.min().date())} to {str(sp.date.max().date())}).")
    rows = []
    for fl in (10, 15, 25, 50, 100):
        x = sp[sp.med_tv >= fl]
        rows.append({"median traded a day": f"Rs {fl} crore+", "stocks a day": len(x) / days, "with a sector label": x.sector.notna().sum() / days,
                     "WITHOUT a sector label": x.sector.isna().sum() / days})
    w(f"\n35) How many genuinely traded stocks have no sector label? (at least {CFG['screen_min_trades']} trades a day, price Rs 50+). The screens below use Rs {floor} crore+")
    w(pd.DataFrame(rows).round(1).to_string(index=False))
    sp_all = sp
    sp = sp[sp.med_tv >= floor]
    for k in (5, 10, 20):
        sp[f"x{k}"] = sp[f"f{k}"] - sp.groupby("date")[f"f{k}"].transform("mean")
    sp["oc_n"] = (sp.n_close / sp.n_open - 1) * 100
    base = sp[sp.n_ret.notna()]

    def bo(x):
        x = x[x.n_ret.notna() & x.n_open.notna()]
        if not len(x):
            return None
        H, Lw = x.high, x.low
        lt, st = x.n_high >= H, x.n_low <= Lw
        el, es = np.maximum(x.n_open, H), np.minimum(x.n_open, Lw)
        rl = np.where(x.n_low <= Lw, Lw / el - 1, x.n_close / el - 1) * 100 - cost
        rs = np.where(x.n_high >= H, (es - H) / es, (es - x.n_close) / es) * 100 - cost
        risk = ((H - Lw) / H * 100)
        return {"cases": len(x), "per month": len(x) / months, "next-day range (%)": x.n_range.mean(), "closed 4%+ away (%)": (x.n_ret.abs() >= 4).mean() * 100,
                "stop distance (%)": risk.mean(), "buy-break triggered (%)": lt.mean() * 100, "buy-break avg net (%)": rl[lt.values].mean() if lt.any() else np.nan,
                "buy-break win (%)": (rl[lt.values] > 0).mean() * 100 if lt.any() else np.nan,
                "sell-break triggered (%)": st.mean() * 100, "sell-break avg net (%)": rs[st.values].mean() if st.any() else np.nan,
                "sell-break win (%)": (rs[st.values] > 0).mean() * 100 if st.any() else np.nan}
    rows = []
    for lab, m in (("all stock-days (comparison)", base.index == base.index), ("NR7 (narrowest range of 7 days)", base.nr7), ("NR7 + inside day", base.nr7 & base.inside),
                   ("NR7 within 10% of the 52-week high", base.nr7 & (base.dist52 <= 10)), ("NR7, stock has no sector label", base.nr7 & base.sector.isna())):
        r_ = bo(base[m])
        if r_ and r_["cases"] >= 20:
            rows.append(dict(group=lab, **r_))
    w("\n36) NR7: next day. Buy-break = buy when price goes above today's high (at the open if it gaps above), stop at today's low, sell at the close. "
      f"Sell-break = the mirror. Costs {cost}% per trade")
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    def swing(x):
        x = x[x.f10.notna()]
        if len(x) < 5:
            return None
        return {"cases": len(x), "days": x.date.nunique(), "per month": len(x) / months, "avg 5 days (%)": x.f5.mean(), "avg 10 days (%)": x.f10.mean(),
                "avg 20 days (%)": x.f20.mean(), "10 days vs all stocks (%)": x.x10.mean(), "20 days vs all stocks (%)": x.x20.mean(),
                "up after 10 days (%)": (x.f10 > 0).mean() * 100, "worst dip in 10 days (%)": x.mae10.mean(), "best rise in 10 days (%)": x.mfe10.mean()}
    rows = []
    for lab, m in (("all stock-days (comparison)", sp.index == sp.index), ("new 52-week high today", sp.new_high),
                   ("new 52-week high, volume 1.5x+", sp.new_high & (sp.vol_ratio >= 1.5)),
                   ("within 3% of the 52-week high (no new high)", (~sp.new_high) & (sp.dist52 <= 3)), ("within 3% of the high, volume 1.5x+", (~sp.new_high) & (sp.dist52 <= 3) & (sp.vol_ratio >= 1.5))):
        r_ = swing(sp[m])
        if r_:
            rows.append(dict(group=lab, **r_))
    w("\n37) 52-week high. Entry at the next day's open, then the close 5, 10 and 20 trading days later. 'vs all stocks' = minus the average of all genuinely traded stocks on the same days")
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    zs = sp[(sp.swing >= 25) & sp.dsince.between(3, 60)]
    rows = []
    for lab, lo_, hi_ in (("pulled back 23% to 38%", 0.236, 0.38), ("38% to 52%", 0.38, 0.52), ("52% to 65% (your zone)", 0.52, 0.65), ("65% to 80%", 0.65, 0.80)):
        r_ = swing(zs[(zs.retr >= lo_) & (zs.retr < hi_)] if hi_ < 0.65 or lo_ < 0.52 or lab.startswith("65") else zs[(zs.retr >= lo_) & (zs.retr <= hi_)])
        if r_:
            rows.append(dict(group=lab, **r_))
    z = zs[zs.retr.between(0.52, 0.65)]
    for lab, m in (("52-65% zone + bullish day (closed above yesterday's high)", z.bull), ("52-65% zone, no bullish day", ~z.bull),
                   ("52-65% zone + bullish day + volume 1.2x+", z.bull & (z.vol_ratio >= 1.2)),
                   ("52-65% zone + bullish day, within 15% of the 52-week high", z.bull & (z.dist52 <= 15))):
        r_ = swing(z[m])
        if r_:
            rows.append(dict(group=lab, **r_))
    w("\n38) Pullback zone: stocks that rose 25%+ in the last 120 days, topped 3 to 60 days ago, and are now down 23% to 80% of that rise. Same forward returns")
    w(pd.DataFrame(rows).round(2).to_string(index=False))

    nxt = []
    for lab, m in (("52-65% zone + bullish day, next day", z.bull), ("52-65% zone, any day, next day", z.index == z.index), ("new 52-week high, volume 1.5x+, next day", None)):
        x = sp[sp.new_high & (sp.vol_ratio >= 1.5)] if m is None else z[m]
        x = x[x.n_ret.notna()]
        if len(x) >= 20:
            nxt.append({"group": lab, "cases": len(x), "open-to-close (%)": x.oc_n.mean(), "up (%)": (x.oc_n > 0).mean() * 100, "close vs prev close (%)": x.n_ret.mean(),
                        "next-day range (%)": x.n_range.mean(), "closed 4%+ away (%)": (x.n_ret.abs() >= 4).mean() * 100})
    if nxt:
        w("\n39) The NEXT DAY only (for intraday use): what these stocks did on the day after the signal. All genuinely traded stocks for comparison: "
          f"open-to-close {base.oc_n.mean():+.2f}%, range {base.n_range.mean():.2f}%, closed 4%+ away {(base.n_ret.abs() >= 4).mean() * 100:.1f}%")
        w(pd.DataFrame(nxt).round(2).to_string(index=False))

    rows = []
    for lab, m in (("new 52-week high, volume 1.5x+", sp.new_high & (sp.vol_ratio >= 1.5)), ("52-65% zone + bullish day", sp.index.isin(z[z.bull].index))):
        x = sp[m]
        x = x[x.x10.notna()]
        ds = sorted(x.date.unique())
        if len(ds) >= 10:
            h = len(ds) // 2
            for nm, part in (("first half", x[x.date.isin(ds[:h])]), ("second half", x[x.date.isin(ds[h:])])):
                rows.append({"screen": lab, "period": nm, "cases": len(part), "10 days vs all stocks (%)": part.x10.mean(), "up after 10 days (%)": (part.f10 > 0).mean() * 100})
    if rows:
        w("\n40) Is it steady? First half of the days against the second half")
        w(pd.DataFrame(rows).round(2).to_string(index=False))
    rows = []
    for fl in (10, 15, 25, 50, 100):
        x = sp_all[(sp_all.med_tv >= fl) & ~sp_all.atlim & sp_all.n_ret.notna()].dropna(subset=["avg_range_pct", "vol_ratio", "range_x"]).copy()
        if x.empty:
            continue
        g = x.groupby("date")
        x["_s"] = (2 * g.avg_range_pct.rank(pct=True) + g.vol_ratio.rank(pct=True) + g.range_x.rank(pct=True)) / 4
        x["_r"] = x.groupby("date")["_s"].rank(ascending=False, method="first")
        for top in (10, 20):
            t = x[x._r <= top]
            rows.append({"median traded a day": f"Rs {fl} crore+", "list": f"top {top}", "stocks to choose from": len(x) / days,
                         "closed 4%+ away (%)": (t.n_ret.abs() >= 4).mean() * 100, "8%+ (%)": (t.n_ret.abs() >= 8).mean() * 100,
                         "avg day range (%)": t.n_range.mean(), "all stocks: 4%+ (%)": (x.n_ret.abs() >= 4).mean() * 100,
                         "median traded of the picks (Rs crore)": t.med_tv.median(), "picks with no sector label (%)": t.sector.isna().mean() * 100})
    w("\n41) Does a lower liquidity floor find more movers? Top 10 and top 20 each day by usual volatility + surge (no sector check). Lower floor = more movers but thinner trading")
    w(pd.DataFrame(rows).round(2).to_string(index=False))
    w("\n   For learning only. Forward windows overlap and stocks move together, so the real number of independent cases is smaller than it looks. "
      "A swing result below the cost of trading (about 0.2% to 0.3% for a round trip with taxes) is not an edge.")
    txt = "\n".join(L)
    OUT.mkdir(exist_ok=True)
    (OUT / "screen_report.txt").write_text(txt, encoding="utf-8")
    write_evaluation()
    print(txt.split("\n")[0][:140])
    return txt


# ======================= Scanner tests (Chartink-style scans) =======================
def _rsi_series(c, n=14):
    d = c.diff()
    ag, al = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + ag / al.where(al > 0))


def _tf_now(c, freq):
    """Weekly ('W-FRI') or monthly ('M') RSI(14), MACD histogram(12,26,9), SMA200 and EMA200, where the unfinished current bar closes at today's close."""
    per = c.index.to_period(freq)
    wc = c.groupby(per).last()
    d = wc.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-d).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    e12, e26 = wc.ewm(span=12, adjust=False).mean(), wc.ewm(span=26, adjust=False).mean()
    mac = e12 - e26
    sig = mac.ewm(span=9, adjust=False).mean()
    e200, s199 = wc.ewm(span=200, adjust=False).mean(), wc.rolling(199).sum()
    p = wc.index.get_indexer(per) - 1
    ok = p >= 0
    take = lambda s: np.where(ok, s.values[np.clip(p, 0, None)], np.nan)
    pcl, ag_, al_, e12_, e26_, sig_, e200_, s199_ = take(wc), take(ag), take(al), take(e12), take(e26), take(sig), take(e200), take(s199)
    x = c.values.astype(float)
    dl = x - pcl
    agn, aln = (13 * ag_ + np.clip(dl, 0, None)) / 14, (13 * al_ + np.clip(-dl, 0, None)) / 14
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(aln > 0, 100 - 100 / (1 + agn / aln), np.where(agn > 0, 100.0, np.nan))
    e12n, e26n = e12_ + (2 / 13) * (x - e12_), e26_ + (2 / 27) * (x - e26_)
    macn = e12n - e26n
    hist = macn - (sig_ + (2 / 10) * (macn - sig_))
    pos = p + 1  # number of finished periods before this one
    out = pd.DataFrame({"rsi": rsi, "macdh": hist, "sma200": (s199_ + x) / 200, "ema200": e200_ + (2 / 201) * (x - e200_)}, index=c.index)
    out.loc[pos < 35, ["rsi", "macdh"]] = np.nan
    out.loc[pos < 200, "ema200"] = np.nan
    return out


def _scan_flags(df, long=False):
    """True/False for each day: does the stock pass scanner A, B, C, D at that day's close? df has o,h,l,c,v on a date index."""
    c, o, h, l, v = df.c, df.o, df.h, df.l, df.v
    sma = lambda n: c.rolling(n).mean()
    rsi = _rsi_series(c)
    wk = _tf_now(c, "W-FRI")
    s10, s20, s50 = sma(10), sma(20), sma(50)
    low10 = c.rolling(10).min()
    out = pd.DataFrame(index=df.index)
    out["A"] = (wk.rsi > 50) & (s10 < c) & (s10.shift(5) > c.shift(5)) & (c.shift(1) < o.shift(1)) & (c > o)
    out["C"] = (rsi > 55) & (c > 1.08 * low10)
    out["D"] = ((c > s20) & (s20 > s50) & (rsi > 55) & (wk.rsi > 55) & (v > 1.3 * v.rolling(20).mean()) & (c > 0.95 * h.rolling(60).max())
                & (c > 0.90 * h.rolling(260).max()) & (c > o) & (c > 1.02 * low10) & (c > 0.98 * h.rolling(20).max()))
    if long:
        mo = _tf_now(c, "M")
        d200, e200 = sma(200), c.ewm(span=200, adjust=False).mean()
        e200 = e200.where(c.expanding().count() >= 200)
        mrsi, mh = mo.rsi, mo.macdh
        out["B"] = ((c > d200) & (c > e200) & (c > wk.sma200) & (c > wk.ema200) & (c > mo.ema200) & (rsi > 51) & (wk.rsi > 51) & (mrsi > 51)
                    & (_macd_hist(c) > 0) & (wk.macdh > 0) & (mh > 0) & (c > h.shift(200)))
    return out.fillna(False).astype(bool)


def _macd_hist(c):
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return m - m.ewm(span=9, adjust=False).mean()


SCANS = [
    {"id": "A", "name": "Bounce back into an uptrend", "kind": "Swing", "plain": [
        "Weekly RSI above 50 (the trend is up)", "Closed above its 10-day average, after being below it 5 days ago",
        "Red candle yesterday, green candle today", "Large stocks only (Nifty 500)"]},
    {"id": "B", "name": "Strong long-term trend", "kind": "Swing", "plain": [
        "Above the 200-day average on daily, weekly and monthly charts", "RSI above 51 and MACD positive on all three charts",
        "Price higher than 200 days ago"]},
    {"id": "C", "name": "RSI 55+ and up 8% from the recent low", "kind": "Swing", "plain": [
        "RSI above 55", "Closed 8% or more above the lowest close of the last 10 days"]},
    {"id": "D", "name": "Breakout near highs with volume", "kind": "Swing", "plain": [
        "Above its 20-day average, which is above the 50-day average", "RSI above 55 on daily and weekly charts",
        "Volume 1.3 times normal, green candle", "Within 2% of its 20-day high and 5% of its 60-day high"]}]


def _sim_exit(o, h, l, c, i, stop, tgt, cap, trail=False):
    """Buy at the open of day i. Return (result %, days held). Stop is checked before target (cautious). trail: stop follows the highest close."""
    ent = o[i]
    if not ent > 0:
        return None
    hi_close = ent
    for j in range(i, min(i + cap, len(c))):
        st = (hi_close if trail else ent) * (1 - stop / 100)
        if l[j] <= st:
            return (st / ent - 1) * 100, j - i + 1
        if tgt and h[j] >= ent * (1 + tgt / 100):
            return tgt, j - i + 1
        hi_close = max(hi_close, c[j])
    j = min(i + cap, len(c)) - 1
    return (c[j] / ent - 1) * 100, j - i + 1


def scan_backtest(frames, flags, sid, cost_intraday=0.1, cost_swing=0.3):
    """Signal at the close of day t, buy at the open of day t+1. Compare with the average of all liquid stocks over the same days."""
    rows, base = [], {h: [] for h in (1, 5, 10, 20)}
    for sym, df in frames.items():
        fl = flags.get(sym)
        if fl is None or len(df) < 60:
            continue
        o, h, l, c = (df[k].values.astype(float) for k in ("o", "h", "l", "c"))
        n = len(df)
        idx = np.where(fl[sid].values[:n - 21])[0]
        for i in idx:
            e = i + 1
            if not o[e] > 0:
                continue
            r = {"sym": sym, "date": df.index[i], "r1": (c[e] / o[e] - 1) * 100 - cost_intraday}
            for hz in (5, 10, 20):
                r[f"r{hz}"] = (c[e + hz - 1] / o[e] - 1) * 100 - cost_swing
            for nm, (s, t, cap, tr) in {"x1": (5, 10, 20, False), "x2": (5, 15, 20, False), "x3": (7, 0, 30, True)}.items():
                z = _sim_exit(o, h, l, c, e, s, t, cap, tr)
                r[nm], r[nm + "d"] = (z[0] - cost_swing, z[1]) if z else (np.nan, np.nan)
            z = _sim_exit(o, h, l, c, e, 1.5, 3.0, 1, False)
            r["i1"] = (z[0] - cost_intraday) if z else np.nan
            z = _sim_exit(o, h, l, c, e, 1.5, 4.5, 1, False)
            r["i2"] = (z[0] - cost_intraday) if z else np.nan
            rows.append(r)
    if not rows:
        return None
    x = pd.DataFrame(rows)
    # the same measure for the average stock on the same days (all stocks, no scan)
    allr = {1: [], 5: [], 10: [], 20: []}
    dates = set(x.date)
    for sym, df in frames.items():
        o, c = df.o.values.astype(float), df.c.values.astype(float)
        n = len(df)
        if n < 60:
            continue
        di = df.index[:n - 21]
        m = np.array([d in dates for d in di])
        for hz in allr:
            ret = (c[hz: n - 21 + hz] / o[1: n - 20] - 1) * 100 - (cost_intraday if hz == 1 else cost_swing)
            allr[hz].append(pd.Series(ret[m], index=di[m]))
    avg = {}
    for hz, lst in allr.items():
        s = pd.concat(lst) if lst else pd.Series(dtype=float)
        avg[hz] = s.groupby(level=0).mean() if len(s) else pd.Series(dtype=float)
    out = {"signals": int(len(x)), "stocks": int(x.sym.nunique()), "days": int(x.date.nunique()), "from": str(x.date.min().date()), "to": str(x.date.max().date())}
    for hz, col in ((1, "r1"), (5, "r5"), (10, "r10"), (20, "r20")):
        b = x.date.map(avg[hz]).astype(float) if len(avg[hz]) else pd.Series(0.0, index=x.index)
        out[f"h{hz}"] = {"avg": round(float(x[col].mean()), 2), "win": round(float((x[col] > 0).mean() * 100), 0), "vs_all": round(float((x[col] - b).mean()), 2)}
    out["exits"] = [{"rule": nm, "avg": round(float(x[c].mean()), 2), "win": round(float((x[c] > 0).mean() * 100), 0), "days": round(float(x[c + "d"].mean()), 1) if c + "d" in x else (10 if c == "r10" else 1)}
                    for nm, c in (("Sell after 10 days", "r10"), ("Stop 5%, target 10%", "x1"), ("Stop 5%, target 15%", "x2"), ("Trailing stop 7%", "x3"),
                                  ("Next day: stop 1.5%, target 3%", "i1"), ("Next day: stop 1.5%, target 4.5%", "i2"))]
    xs = x.sort_values("date")
    half = len(xs) // 2
    out["halves"] = [round(float(xs.r10.iloc[:half].mean()), 2), round(float(xs.r10.iloc[half:].mean()), 2)] if half > 5 else None
    return out


def scan_verdict(t):
    if not t or t["signals"] < 100:
        return "Too few signals to judge."
    e, hv = t["h10"]["vs_all"], t.get("halves")
    steady = hv and hv[0] > 0 and hv[1] > 0
    if e >= 0.5 and steady:
        return "Did better than an average stock after 10 days, in both halves of the test. Worth watching."
    if e > 0.2:
        return "Slightly better than an average stock, but not steady enough to trust yet."
    if e >= -0.2:
        return "About the same as an average stock. No clear edge."
    return "Did worse than an average stock."


def scans_today(frames_last, flags_last, P, asof):
    """Stocks that pass each scan on the latest day."""
    out = {}
    for sid in ("A", "B", "C", "D"):
        lst = []
        for sym, fl in flags_last.items():
            if sid in fl.index and bool(fl[sid]):
                a = P.get(sym)
                if a is None:
                    continue
                c = a["c"]
                lst.append({"symbol": sym, "sector": SECTORS_ALL.get(sym), "close": round(float(c[-1]), 2), "today_ret": round(float((c[-1] / c[-2] - 1) * 100), 2) if len(c) > 1 else None,
                            "tv": round(float(np.median(a["tv"][-60:])), 1)})
        lst.sort(key=lambda z: -z["tv"])
        out[sid] = lst[:30]
    return out


def _frames_from_P(P, min_cr=25):
    """Daily frames for every stock that is liquid enough, from our own NSE data."""
    fr = {}
    for sym, a in P.items():
        if len(a["c"]) < 270 or any(w in sym for w in CFG["exclude_words"]):
            continue
        if np.median(a["tv"][-60:]) < min_cr:
            continue
        fr[sym] = pd.DataFrame({"o": a["o"], "h": a["h"], "l": a["l"], "c": a["c"], "v": a["v"]}, index=pd.to_datetime(a["date"]))
    return fr


def run_scan_tests(P, long_frames=None, quick=False):
    """Backtest A, C, D (and B when long history exists). Returns the dict saved to results/scan_tests.json."""
    nifty = len(SECTORS) >= 300
    frames = long_frames if long_frames else _frames_from_P(P)
    res, flags, today = {}, {}, {}
    for sym, df in frames.items():
        fl = _scan_flags(df, long=bool(long_frames))
        if long_frames:  # about Rs 10 crore a day and price Rs 50+, so thin or penny stocks do not count
            liq = ((df.c * df.v).rolling(20).mean() >= 1e8) & (df.c >= 50)
            for col in fl.columns:
                fl[col] = fl[col] & liq
        elif nifty and sym not in SECTORS:
            fl["A"] = False
        flags[sym] = fl
    if long_frames:
        lst = []
        for sym, fl in flags.items():
            if bool(fl["B"].iloc[-1]):
                df = frames[sym]
                lst.append({"symbol": sym, "sector": SECTORS_ALL.get(sym), "close": round(float(df.c.iloc[-1]), 2), "today_ret": round(float((df.c.iloc[-1] / df.c.iloc[-2] - 1) * 100), 2),
                            "tv": round(float((df.c * df.v).tail(60).median() / 1e7), 1)})
        lst.sort(key=lambda z: -z["tv"])
        today["B"] = lst[:30]
    for sc in SCANS:
        if sc["id"] == "B" and not long_frames:
            res["B"] = {"test": None, "note": "Needs 10 to 16 years of data. Run the Scanner tests workflow once to download it."}
            continue
        t = scan_backtest(frames, flags, sc["id"])
        res[sc["id"]] = {"test": t, "verdict": scan_verdict(t)}
    meta = {"source": "Nifty 500 stocks, long history from Yahoo" if long_frames else "our own NSE data (about 2 years)", "made": str(date.today())}
    print("Scan tests:", {k: (v["test"] or {}).get("signals") for k, v in res.items()})
    return {"meta": meta, "scans": res, "today": today}


LONGHIST = BASE / "data" / "longhist.pkl.gz"


def download_longhist(years=12):
    """One-time download of long daily history for the Nifty 500 (needed for the 200-week and 200-month averages of scan B)."""
    import gzip, pickle
    import yfinance as yf
    syms = sorted(SECTORS)
    if not syms:
        raise SystemExit("The Nifty 500 list is not available.")
    frames = {}
    for i in range(0, len(syms), 40):
        b = syms[i:i + 40]
        try:
            df = yf.download([s + ".NS" for s in b], period=f"{years}y", interval="1d", auto_adjust=True, progress=False, group_by="ticker", threads=True)
        except Exception as e:
            print("  batch failed:", str(e)[:80])
            continue
        for s in b:
            try:
                sub = df[s + ".NS"][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except Exception:
                continue
            if len(sub) >= 300:
                sub.columns = ["o", "h", "l", "c", "v"]
                frames[s] = sub
        print(f"  {min(i + 40, len(syms))}/{len(syms)} asked, {len(frames)} usable")
    LONGHIST.parent.mkdir(exist_ok=True)
    with gzip.open(LONGHIST, "wb") as fh:
        pickle.dump(frames, fh)
    return frames


def load_longhist():
    import gzip, pickle
    if not LONGHIST.exists():
        return None
    with gzip.open(LONGHIST, "rb") as fh:
        return pickle.load(fh)


def scans_update(P, asof, latest):
    """Tonight: which stocks pass each scan. Tests are redone every 14 days (or when the file is missing)."""
    frames = _frames_from_P(P)
    nifty = len(SECTORS) >= 300
    last = {}
    for sym, df in frames.items():
        fl = _scan_flags(df).iloc[-1].copy()
        if nifty and sym not in SECTORS:
            fl["A"] = False
        last[sym] = fl
    latest["scans_today"] = scans_today(frames, last, P, asof)
    f = OUT / "scan_tests.json"
    if not f.exists() or time.time() - f.stat().st_mtime > 14 * 86400:
        f.write_text(json.dumps(run_scan_tests(P)))


def build_universe(pn, asof, P, floor=25):
    """Every genuinely traded stock (Rs 25 crore+), ranked, in a compact form for the Manual selection screen."""
    d0 = pd.Timestamp(asof)
    day = pn[(pn.date == d0) & (pn.med_tv >= floor) & pn.ret.notna() & ~pn.atlim].dropna(subset=["avg_range_pct", "vol_ratio", "range_ratio"]).copy()
    if day.empty:
        return {"sectors": [], "rows": []}
    r = lambda c: day[c].rank(pct=True)
    day["score"] = (2 * r("avg_range_pct") + r("vol_ratio") + r("range_ratio")) / 4 * 100
    secs = sorted(str(s) for s in day.sector.dropna().unique())
    si = {s: i for i, s in enumerate(secs)}
    rows = []
    for x in day.sort_values("score", ascending=False).itertuples():
        a = P.get(x.symbol)
        if a is None or len(a["c"]) < 5:
            continue
        rows.append({"s": x.symbol, "k": si.get(x.sector, -1), "t": round(float(x.med_tv), 1), "q": round(float(x.score), 1), "r": round(float(x.ret), 2),
                     "u": round(float(x.avg_range_pct), 2), "v": round(float(x.vol_ratio), 2), "c": round(float(x.close), 2),
                     "sp": [round(float(v), 2) for v in a["c"][-30:]], "lo": round(float(np.min(a["l"][-250:])), 2), "hi": round(float(np.max(a["h"][-250:])), 2)})
    return {"sectors": secs, "rows": rows}


def build_moves(pn, asof, days=10, floor=25):
    """What each stock did on the day AFTER each of the last days list days: [open gap, high, low, close], all in % of the list day's close."""
    ds = sorted(d for d in pn.date.unique() if pd.Timestamp(d) < pd.Timestamp(asof))[-days:]
    out = {}
    for d in ds:
        x = pn[(pn.date == d) & (pn.med_tv >= floor) & pn.n_ret.notna() & pn.n_gap.notna() & pn.n_hi.notna() & pn.n_lo.notna()]
        out[str(pd.Timestamp(d).date())] = {r.symbol: [round(float(r.n_gap), 2), round(float(r.n_hi), 2), round(float(r.n_lo), 2), round(float(r.n_ret), 2)] for r in x.itertuples()}
    return out


def _next_trading_day(d):
    d = d + timedelta(days=1)
    while d.weekday() >= 5 or d.isoformat() in HOLIDAYS:
        d += timedelta(days=1)
    return d


def send_notifications(latest, force=False):
    """Push messages through OneSignal: one now (tomorrow's list is ready) and one scheduled for 8:45 AM before the next market open."""
    import uuid
    app, key = os.environ.get("ONESIGNAL_APP_ID", "").strip(), os.environ.get("ONESIGNAL_API_KEY", "").strip()
    if not (app and key):
        print("Notifications skipped: ONESIGNAL_APP_ID and ONESIGNAL_API_KEY are not set.")
        return
    mark = OUT / ".notified"
    asof = latest["asof"]
    if not force and mark.exists() and mark.read_text().strip() == asof:
        print("Notifications already sent for", asof)
        return
    picks = ((latest.get("view") or {}).get("lists", {}).get("wide", {}).get("picks")) or latest.get("sector_picks") or []
    names = ", ".join(p["symbol"] for p in picks[:5])
    if not names:
        print("Notifications skipped: no list.")
        return
    url = os.environ.get("SITE_URL", "https://apps-pocket.github.io/movers/")
    nxt = _next_trading_day(date.fromisoformat(asof))
    msgs = [("Tomorrow's list is ready", f"Stocks that can move on {nxt.strftime('%a %d %b')}: {names}", None),
            ("Today's stocks", f"From last night's scan: {names}", f"{nxt.isoformat()} 08:45:00 GMT+0530")]
    for head, body, when in msgs:
        payload = {"app_id": app, "target_channel": "push", "included_segments": ["Subscribed Users"], "headings": {"en": head}, "contents": {"en": body}, "url": url,
                   "idempotency_key": str(uuid.uuid5(uuid.NAMESPACE_URL, f"movers-{asof}-{head}"))}
        if when:
            payload["send_after"] = when
        try:
            r = requests.post("https://api.onesignal.com/notifications?c=push", json=payload, headers={"Authorization": f"Key {key}", "Content-Type": "application/json"}, timeout=30)
            print(f"Notification '{head}': HTTP {r.status_code} {r.text[:120]}")
        except Exception as e:
            print("Notification failed:", str(e)[:100])
    mark.write_text(asof)


def ensure_rules(P, dates):
    """When the scoring rules change, rebuild the last 60 saved lists once so History matches the new rules."""
    f = OUT / "rules.txt"
    if f.exists() and f.read_text().strip() == RULES:
        return
    print("New rules: rebuilding the last 60 lists ...")
    backfill(P, dates, 60)
    f.write_text(RULES)


def nightly(P, dates):
    asof = str(dates[-1])
    OUT.mkdir(exist_ok=True); (OUT / "history").mkdir(exist_ok=True)
    B = breadth_series(P)
    prune_history(dates)
    ensure_rules(P, dates)
    latest = save_scan(P, asof, B)
    fill_outcomes(P, dates)
    pn = sp = None
    try:
        pn = _sec_panel(P)
        latest.update(sector_pick(pn, asof))
    except Exception as e:
        print("Broad picks skipped:", str(e)[:120])
    try:
        sp = _scr_panel(P)
        latest.update(screen_pick(sp, asof))
    except Exception as e:
        print("Screens skipped:", str(e)[:120])
    try:
        if pn is not None:
            wide_history(P, pn, dates)
    except Exception as e:
        print("More movement history skipped:", str(e)[:120])
    try:
        if pn is not None:
            latest["universe"] = build_universe(pn, asof, P)
            latest["moves"] = build_moves(pn, asof)
            print(f"Manual selection: {len(latest['universe']['rows'])} stocks, next-day moves for {len(latest['moves'])} days.")
    except Exception as e:
        print("Manual selection data skipped:", str(e)[:100])
    try:
        scans_update(P, asof, latest)
    except Exception as e:
        print("Scanner tests skipped:", str(e)[:120])
    try:
        latest["indices"] = fetch_indices(asof)
    except Exception as e:
        print("Indices skipped:", str(e)[:100])
    try:
        if pn is not None:
            latest["baskets"] = sector_baskets(pn, asof)
    except Exception as e:
        print("Sector baskets skipped:", str(e)[:100])
    try:
        if sp is not None:
            swing_history(sp, dates)
        latest["swing"] = swing_track(P)
    except Exception as e:
        print("Swing tracker skipped:", str(e)[:100])
    try:
        latest["view"] = build_view(latest)
        attach_charts(latest["view"], P)
    except Exception as e:
        print("Dashboard view skipped:", str(e)[:120])
    (OUT / "latest.json").write_text(json.dumps(latest, indent=1))
    (OUT / "breadth.json").write_text(json.dumps([
        {"date": str(ix.date()), "above": int(r.above), "below": int(r.below), "pct": round(float(r.pct), 1)}
        for ix, r in B.tail(150).iterrows()]))
    (OUT / "index.json").write_text(json.dumps(sorted((f.stem for f in (OUT / "history").glob("*.json")), reverse=True)))
    m = latest["market"]
    print(f"{asof}: {m['mood']} market. Breadth {m.get('pct_above_20ema')}% above 20 EMA "
          f"({m.get('breadth_5d_change', 0):+} pts in 5 days). {m['liquid_stocks']} liquid stocks ranked.")
    print("Tomorrow's movers (direction not predicted):")
    for x in latest["movers"]:
        print(f"  {x['symbol']:<12} close {x['close']:>9}  today {x['today_ret']:+5.1f}%  vol {x['vol_ratio']:.1f}x  "
              f"usual range {x['avg_range_pct']:.1f}%  score {x['score']:.0f}")
    build_dashboard(latest, B)
    try:  # the long scorecard is recalculated once per new trading day (it feeds the dashboard tiles next time)
        f = OUT / "stats.json"
        old = json.loads(f.read_text()) if f.exists() else {}
        if old.get("asof") != asof or old.get("sc_version") != SCORECARD_VERSION:
            scorecard(P, dates, 400, quiet=True)
    except Exception as e:
        print("Scorecard skipped:", e)
    try:
        bigmoves(P, dates)
    except Exception as e:
        print("Big moves study skipped:", str(e)[:120])
    try:
        if pn is not None:
            sector_study(pn, dates)
    except Exception as e:
        print("Sector study skipped:", str(e)[:120])
    try:
        if sp is not None:
            screen_study(sp, dates)
    except Exception as e:
        print("Screen study skipped:", str(e)[:120])
    try:
        fade_update()
    except Exception as e:
        print("Fade test skipped:", str(e)[:120])
    try:
        bounce_update(P, dates)
    except Exception as e:
        print("Bounce test skipped:", str(e)[:120])
    try:
        orb_update()
    except Exception as e:
        print("Opening range test skipped:", str(e)[:120])
    try:
        vwap_update()
    except Exception as e:
        print("VWAP test skipped:", str(e)[:120])
    try:
        index_update()
    except Exception as e:
        print("Index test skipped:", str(e)[:120])


def backfill(P, dates, n):
    OUT.mkdir(exist_ok=True); (OUT / "history").mkdir(exist_ok=True)
    B = breadth_series(P)
    prune_history(dates)
    for d in dates[-n - 1:-1]:
        save_scan(P, str(d), B)
    fill_outcomes(P, dates)
    print(f"Saved {n} past days of movers lists with their next-day results. Now run: python scanner.py")


def write_stats(df):
    """Fresh numbers for the dashboard: hit rates of the daily top-20 movers and the opening-gap table."""
    df = df[df.gap_next.abs() < 19.9].copy()
    df["cc"] = ((1 + df.gap_next / 100) * (1 + df.open_to_close_next / 100) - 1) * 100
    g = df.groupby("date")
    mv = g["vol_ratio"].rank(pct=True) + g["range_ratio_today"].rank(pct=True) + df.today_ret.abs().groupby(df["date"]).rank(pct=True)
    df["score"] = mv + g["tight_6d_pct"].rank(pct=True)
    ranked = df.sort_values(["date", "score"], ascending=[True, False])
    top = ranked.groupby("date").head(20)
    top10 = ranked.groupby("date").head(10)

    def rates(x):
        r = {f"cc>={t}": round(float((x.cc.abs() >= t).mean() * 100), 2) for t in (2, 4, 6, 8, 10, 15)}
        r.update({f"range>={t}": round(float((x.range_next_pct >= t).mean() * 100), 2) for t in (5, 8, 12)})
        return r

    edges = [-99, -5, -3, -1.5, -0.5, 0.5, 1.5, 3, 5, 99]

    def gap_table(x):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            y = x[(x.gap_next >= lo) & (x.gap_next < hi)]
            if len(y) >= 30:
                out.append({"lo": lo, "hi": hi, "n": int(len(y)), "avg_oc": round(float(y.open_to_close_next.mean()), 2),
                            "pos_pct": round(float((y.open_to_close_next > 0).mean() * 100), 1)})
        return out

    stats = {"list_rates": rates(top), "list_rates_10": rates(top10), "universe_rates": rates(df), "gap_table": gap_table(df),
             "movers_gap_table": gap_table(top), "source": f"study of {len(df):,} stock-days"}
    OUT.mkdir(exist_ok=True)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print("Saved fresh numbers for the dashboard (results/stats.json).")


def check_symbol(sym, rows=6):
    """Print the raw NSE numbers for one stock so you can compare them with your chart."""
    out = []
    for f in sorted(CACHE.glob("*.csv"))[-rows:]:
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        df = df[(df["SYMBOL"].astype(str).str.strip() == sym.upper()) & (df["SERIES"].astype(str).str.strip() == "EQ")]
        if len(df):
            r = df.iloc[0]
            hi, lo, last = float(r["HIGH_PRICE"]), float(r["LOW_PRICE"]), float(r["LAST_PRICE"])
            out.append({"date": f.stem, "open": r["OPEN_PRICE"], "high": hi, "low": lo, "last_price": last,
                        "official_close": r["CLOSE_PRICE"], "prev_close": r["PREV_CLOSE"],
                        "range_rs": round(hi - lo, 2), "range_pct_of_close": round((hi - lo) / last * 100, 2),
                        "volume": r["TTL_TRD_QNTY"]})
    if not out:
        print(f"{sym.upper()} not found in the downloaded NSE files (EQ series)."); return
    print(pd.DataFrame(out).to_string(index=False))
    print("Compare with your chart: last_price = last traded price, official_close = NSE closing price (VWAP of last 30 min).")


def breadth_series(P):
    """Market breadth: how many stocks close above their 20-day EMA, for every date in the data."""
    frames = []
    for sym, a in P.items():
        if len(a["c"]) < 40:
            continue
        e = pd.Series(a["c"]).ewm(span=20, adjust=False).mean().values
        frames.append(pd.DataFrame({"date": a["date"][20:], "up": a["c"][20:] > e[20:]}))
    allf = pd.concat(frames)
    b = allf.groupby("date")["up"].agg(above="sum", total="count")
    b["below"] = b["total"] - b["above"]
    b["pct"] = b["above"] / b["total"] * 100
    b.index = pd.to_datetime(b.index)
    return b.sort_index()


def breadth_info(B, asof):
    try:
        i = B.index.get_loc(pd.Timestamp(asof))
    except KeyError:
        return {}
    out = {"pct_above_20ema": round(float(B["pct"].iloc[i]), 1)}
    if i >= 5:
        out["breadth_5d_change"] = round(float(B["pct"].iloc[i] - B["pct"].iloc[i - 5]), 1)
    return out


def simulate(P, p, nd, cost=0.1):
    """Simulate one intraday trade: buy the breakout above the trigger, exit at the close or at the stop.
    Daily candles cannot show which came first, so if the low touched the stop we assume the stop was hit."""
    a = P.get(p["symbol"])
    if a is None:
        return None
    i = np.searchsorted(a["date"], np.datetime64(nd))
    if i >= len(a["date"]) or a["date"][i] != np.datetime64(nd):
        return None
    o, h, l, c = (float(a[k][i]) for k in ("o", "h", "l", "c"))
    trig = p["trigger"]
    if o >= trig:
        entry = o
    elif h >= trig:
        entry = trig
    else:
        return None  # trigger never touched, no trade
    res = {"entry": round(entry, 2), "extended": bool(entry > p["gap_limit"])}
    for name, stop in (("wide", p["stop_ref"]), ("tight", max(p["stop_ref"], entry * 0.985))):
        exit_ = stop if (l <= stop < entry) else c
        res["pnl_" + name] = round((exit_ / entry - 1) * 100 - cost, 3)
    return res


def summarize(label, d, col):
    if d.empty:
        print(f"  {label}: no trades"); return
    w = d[col] > 0
    aw = d.loc[w, col].mean() if w.any() else 0.0
    al = d.loc[~w, col].mean() if (~w).any() else 0.0
    print(f"  {label}: {len(d)} trades, win {w.mean() * 100:.0f}%, avg {d[col].mean():+.2f}% per trade, "
          f"avg win {aw:+.2f}%, avg loss {al:+.2f}%")


def study(P):
    """Research mode: for ALL liquid stock-days, which of today's features relate to tomorrow's
    open-to-close return and tomorrow's range? Shows 5 groups (quintiles) for each feature."""
    frames = []
    for sym, a in P.items():
        if len(a["c"]) < 260 or any(w in sym for w in CFG["exclude_words"]):
            continue
        d = pd.DataFrame({k: a[k] for k in ("o", "h", "l", "c", "v", "tv", "dl")})
        rng = d.h - d.l
        avg_rng = rng.rolling(20).mean()
        f = pd.DataFrame({"symbol": sym, "date": a["date"]})
        f["today_ret"] = d.c.pct_change() * 100
        f["vol_ratio"] = d.v / d.v.rolling(20).mean().shift(1)
        f["delivery_ratio"] = d.dl / d.dl.rolling(20).mean().shift(1)
        f["close_pos_today"] = np.where(rng > 0, (d.c - d.l) / rng.where(rng > 0), np.nan)
        f["range_ratio_today"] = rng / avg_rng
        f["tight_6d_pct"] = (d.h.rolling(6).max() - d.l.rolling(6).min()) / d.c * 100
        h52 = d.h.rolling(250, min_periods=120).max()
        f["dist_52w_high_pct"] = (h52 - d.c) / h52 * 100
        f["ret_20d"] = d.c.pct_change(20) * 100
        f["gap_next"] = (d.o.shift(-1) / d.c - 1) * 100
        f["open_to_close_next"] = (d.c.shift(-1) / d.o.shift(-1) - 1) * 100
        f["range_next_pct"] = (d.h.shift(-1) - d.l.shift(-1)) / d.o.shift(-1) * 100
        f["range_next_ratio"] = (d.h.shift(-1) - d.l.shift(-1)) / avg_rng
        keep = (d.c >= CFG["min_price"]) & (d.tv.rolling(20).mean() >= CFG["min_turnover_cr"]) \
            & ((avg_rng / d.c * 100) >= CFG["min_avg_range_pct"])
        frames.append(f[keep & f["open_to_close_next"].notna()])
    df = pd.concat(frames, ignore_index=True)
    for col in ("gap_next", "open_to_close_next"):
        df[col] = df[col].clip(-20, 20)
    print(f"Study: {len(df):,} stock-days, {df['symbol'].nunique()} stocks, {df['date'].nunique()} days")
    print(f"Baseline (all stocks): next-day open-to-close {df['open_to_close_next'].mean():+.3f}%, "
          f"gap {df['gap_next'].mean():+.3f}%, range {df['range_next_pct'].mean():.2f}% "
          f"(range vs 20d avg: {df['range_next_ratio'].mean():.2f}x)")
    print("Costs for an intraday trade are about 0.1%, so an edge must be clearly above that.")
    feats = ["today_ret", "vol_ratio", "delivery_ratio", "close_pos_today", "range_ratio_today",
             "tight_6d_pct", "dist_52w_high_pct", "ret_20d"]
    rows = []
    for ft in feats:
        x = df.dropna(subset=[ft])
        try:
            x = x.assign(q=pd.qcut(x[ft], 5, labels=False, duplicates="drop"))
        except ValueError:
            continue
        g = x.groupby("q").agg(n=("symbol", "count"), feature_avg=(ft, "mean"),
                               gap=("gap_next", "mean"), open_to_close=("open_to_close_next", "mean"),
                               range_pct=("range_next_pct", "mean"), range_x=("range_next_ratio", "mean")).round(3)
        print(f"\n{ft}  (group 0 = lowest 20%, group 4 = highest 20%)")
        print(g)
        if len(g) >= 2:
            rows.append((ft, g["open_to_close"].iloc[-1] - g["open_to_close"].iloc[0],
                         g["range_x"].iloc[-1] - g["range_x"].iloc[0]))
    print("\nSummary: top group minus bottom group")
    for ft, d1, d2 in rows:
        print(f"  {ft:<20} open-to-close {d1:+.3f}%   range {d2:+.2f}x")
    write_stats(df)


def backtest(P, dates, n):
    rows = []
    B = breadth_series(P)
    for i in range(len(dates) - n - 1, len(dates) - 1):
        d, nd = str(dates[i]), str(dates[i + 1])
        picks, market, _ = scan(P, d)
        bi = breadth_info(B, d)
        for p in picks:
            o = outcomes(P, [p], d, nd)
            if not o:
                continue
            r = o[0]
            r.update({"asof": d, "score": p["score"], "mood": market["mood"],
                      "breadth": bi.get("pct_above_20ema"), "breadth_chg": bi.get("breadth_5d_change")})
            sim = simulate(P, p, nd)
            r.update(sim if sim else {"entry": None, "extended": None, "pnl_wide": None, "pnl_tight": None})
            rows.append(r)
    if not rows:
        print("No backtest rows. Not enough history (need 200+ days before each test day)."); return
    df = pd.DataFrame(rows)
    df["band"] = pd.cut(df["score"], [0, 50, 65, 80, 101], labels=["<50", "50-65", "65-80", "80+"])
    print(f"Picks tested: {len(df)} over {df['asof'].nunique()} days")
    print(f"Trigger hit rate: {df['trigger_hit'].mean() * 100:.1f}%")
    print(f"Avg next-day close vs prev close: {df['close_vs_prev_close_pct'].mean():.2f}%")
    print("\nSimulated intraday trades (buy breakout above trigger, exit at close or stop, 0.1% costs):")
    t = df[df["entry"].notna()]
    for col, nm in (("pnl_wide", "stop = range low"), ("pnl_tight", "stop = 1.5% below entry (or range low)")):
        print(f"Stop rule: {nm}")
        summarize("all trades", t, col)
        summarize("skip gap-ups above limit", t[t["extended"] == False], col)
        summarize("skip gap-ups + skip Weak market days", t[(t["extended"] == False) & (t["mood"] != "Weak")], col)
        summarize("score 50+ only", t[t["score"] >= 50], col)
        summarize("breadth rising (5 days) only", t[t["breadth_chg"] > 0], col)
    print("\nBy score band (tight stop):")
    print(t.groupby("band", observed=True).agg(trades=("symbol", "count"),
          win_rate=("pnl_tight", lambda x: (x > 0).mean()), avg_pnl=("pnl_tight", "mean")).round(2))
    print("\nBy market mood (tight stop):")
    print(t.groupby("mood").agg(trades=("symbol", "count"),
          win_rate=("pnl_tight", lambda x: (x > 0).mean()), avg_pnl=("pnl_tight", "mean")).round(2))
    t = t.assign(breadth_dir=np.where(t["breadth_chg"] > 0, "rising", "falling"))
    print("\nBy breadth direction (tight stop):")
    print(t.groupby("breadth_dir").agg(trades=("symbol", "count"),
          win_rate=("pnl_tight", lambda x: (x > 0).mean()), avg_pnl=("pnl_tight", "mean")).round(2))
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "backtest.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", type=int, default=0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--check", metavar="SYMBOL", help="show raw NSE numbers for one stock, to compare with your chart")
    ap.add_argument("--close", choices=["last", "official"], default="last",
                    help="which closing price to use: last traded price (default) or NSE official close")
    ap.add_argument("--backfill", type=int, default=0, help="save movers lists for the last N past days (fills History)")
    ap.add_argument("--access", action="store_true", help="rebuild the dashboard from saved results (used when access.txt changes)")
    ap.add_argument("--notify", action="store_true", help="send the push notifications for the latest scan (after the site is updated)")
    ap.add_argument("--longhist", action="store_true", help="download long Nifty 500 history (one time, for scan B)")
    ap.add_argument("--scantests", action="store_true", help="run the scanner backtests")
    ap.add_argument("--long", action="store_true", help="use the long history for --scantests")
    ap.add_argument("--screens", action="store_true", help="NR7, 52-week high and 52-65% pullback screens with their study")
    ap.add_argument("--sectors", action="store_true", help="sector picks: today's list and the study of sector-confirmed movers")
    ap.add_argument("--bigmoves", action="store_true", help="research: stocks that move 8% to 20% in one day, how often and what comes before")
    ap.add_argument("--vwap", action="store_true", help="VWAP stretch test with real 1-minute prices")
    ap.add_argument("--orb", action="store_true", help="opening range breakout test with real 1-minute prices")
    ap.add_argument("--index", action="store_true", help="index gap test with many years of daily data")
    ap.add_argument("--bounce", action="store_true", help="test the gap-down bounce with real 1-minute prices")
    ap.add_argument("--fade", action="store_true", help="test the open-to-close fade with real 1-minute prices (needs saved lists)")
    ap.add_argument("--evaluate", type=int, default=0, help="scorecard: how the nightly lists did on the next day (last N days)")
    ap.add_argument("--study", action="store_true", help="research mode: which features predict next-day moves")
    ap.add_argument("--history", type=int, default=CFG["history_days"],
                    help="trading days of NSE data to keep, e.g. 750 for a longer backtest")
    ap.add_argument("--source", choices=["auto", "nse", "yahoo"], default="auto")
    a = ap.parse_args()
    if a.notify:
        latest = json.loads((OUT / "latest.json").read_text())
        send_notifications(latest)
        sys.exit()
    if a.longhist:
        load_sectors(fetch=not a.offline)
        fr = download_longhist()
        print(f"Saved long history for {len(fr)} stocks to {LONGHIST}")
        sys.exit()
    if a.access:
        latest = json.loads((OUT / "latest.json").read_text())
        bj = json.loads((OUT / "breadth.json").read_text())
        B = pd.DataFrame(bj)
        B.index = pd.to_datetime(B.pop("date"))
        nv = build_view(latest)
        v = latest.get("view") or nv
        v["scans"] = nv["scans"]
        if "push" in nv:
            v["push"] = nv["push"]
        latest["view"] = v
        build_dashboard(latest, B)
        sys.exit()
    CLOSE_FIELD = a.close
    if a.check:
        check_symbol(a.check); sys.exit()
    if a.source == "yahoo":
        data = load_yahoo()
    else:
        if not a.offline:
            update_cache(max(a.history, CFG["eval_history"]))
        n_files = len(list(CACHE.glob("*.csv")))
        if a.source == "auto" and n_files < 210 and not a.offline:
            print(f"NSE gave only {n_files} days of data. Switching to Yahoo Finance.")
            data = load_yahoo()
        else:
            data = load_all()
    data = drop_non_trading_days(data)
    P = prep(data)
    dates = sorted(data["date"].dt.date.unique())
    load_sectors(fetch=not a.offline)
    if a.scantests:
        lf = load_longhist() if a.long else None
        if a.long and not lf:
            raise SystemExit("No long history found. Run --longhist first.")
        res = run_scan_tests(P, lf)
        OUT.mkdir(exist_ok=True)
        (OUT / "scan_tests.json").write_text(json.dumps(res))
        print("Saved results/scan_tests.json")
    elif a.screens:
        _sp = _scr_panel(P)
        _r = screen_pick(_sp, dates[-1])
        for k_, v_ in _r["screens"].items():
            print(k_, [x_["symbol"] for x_ in v_])
        screen_study(_sp, dates)
    elif a.sectors:
        _pn = _sec_panel(P)
        r_ = sector_pick(_pn, dates[-1])
        for x in r_["sector_picks"]:
            print(f"  {x['symbol']:<12} {x['sector'][:26]:<26} {x['today_ret']:+5.1f}%  {x['peer_txt']}")
        sector_study(_pn, dates)
    elif a.bigmoves:
        bigmoves(P, dates)
    elif a.vwap:
        vwap_update()
    elif a.orb:
        orb_update()
    elif a.index:
        index_update()
    elif a.bounce:
        bounce_update(P, dates)
    elif a.fade:
        fade_update()
    elif a.evaluate:
        scorecard(P, dates, a.evaluate)
    elif a.backfill:
        backfill(P, dates, a.backfill)
    elif a.study:
        study(P)
    elif a.backtest:
        backtest(P, dates, a.backtest)
    else:
        nightly(P, dates)

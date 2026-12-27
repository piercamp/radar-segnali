"""Scarica prezzi (Yahoo), bilanci e date delle trimestrali (SEC). Gira su GitHub Actions.

Regola: ogni dato SEC porta la data di deposito, e la prova lo usa solo dal giorno dopo.
"""
from __future__ import annotations

import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from radar.data_sources import SEC_HEADERS, LiveProvider

CACHE = Path("cache_prova")
INIZIO = "2015-06-01"
VOCI = {
    "ricavi": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
               "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"],
    "costo": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold"],
    "scorte": ["InventoryNet"],
    "utile": ["NetIncomeLoss", "ProfitLoss"],
    "cassa_op": ["NetCashProvidedByUsedInOperatingActivities",
                 "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "invest": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "attivo": ["Assets"],
    "debito_lt": ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations", "ConvertibleNotesPayableNoncurrent"],
    "debito_bt": ["DebtCurrent", "LongTermDebtCurrent"],
    "azioni": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"],
}


FRAZIONAMENTI: list = []


class Freno:
    """Massimo n richieste al secondo verso la SEC (limite ufficiale: 10)."""
    def __init__(self, n=8):
        self.passo, self.prossimo, self.l = 1 / n, 0.0, threading.Lock()

    def __call__(self):
        with self.l:
            ora = time.monotonic()
            self.prossimo = max(self.prossimo, ora) + self.passo
            attesa = self.prossimo - self.passo - ora
        if attesa > 0:
            time.sleep(attesa)


FRENO = Freno()


def _json(url):
    for k in range(4):
        FRENO()
        try:
            r = requests.get(url, headers=SEC_HEADERS, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 * (k + 1))
    return None


def prezzi(tickers, chunk=150):
    import yfinance as yf
    parti = []
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for k in range(3):
            try:
                d = yf.download(part, start=INIZIO, interval="1d", auto_adjust=True, group_by="column",
                                threads=True, progress=False, actions=True)
                if len(d):
                    fr = d["Stock Splits"].stack()
                    FRAZIONAMENTI.extend((t, str(g.date()), float(v)) for (g, t), v in fr[fr > 0].items())
                    parti.append(d[["Open", "High", "Low", "Close", "Volume"]].astype("float32"))
                    break
            except Exception as e:
                print("prezzi", i, e, flush=True)
            time.sleep(5 * (k + 1))
        print("prezzi", i + len(part), "/", len(tickers), flush=True)
        time.sleep(1)
    out = {}
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        m = pd.concat([p[c] for p in parti], axis=1)
        out[c] = m.loc[:, ~m.columns.duplicated()].sort_index()
    idx = out["Close"]["SPY"].dropna().index          # calendario di borsa = sedute di SPY
    return {c: m.reindex(idx) for c, m in out.items()}


def estrai_voci(facts: dict) -> dict:
    """voce -> lista (inizio, fine, valore, depositato), solo il primo deposito di ogni periodo."""
    g = (facts or {}).get("facts", {}).get("us-gaap", {})
    out = {}
    for voce, nomi in VOCI.items():
        visti = {}
        for nome in nomi:                               # ordine = priorità
            nuovi = {}
            for x in g.get(nome, {}).get("units", {}).get("shares" if voce == "azioni" else "USD", []):
                k = (x.get("start"), x["end"])
                if k in visti:
                    continue
                if k not in nuovi or x["filed"] < nuovi[k][1]:
                    nuovi[k] = (x["val"], x["filed"])
            visti.update(nuovi)
        out[voce] = [(a, b, v, f) for (a, b), (v, f) in visti.items() if b >= "2014-06-01"]
    return out


def societa(cik: int) -> dict:
    base = "https://data.sec.gov/submissions/"
    s = _json(f"{base}CIK{cik:010d}.json")
    if not s:
        return {"sic": None, "conti": [], "voci": {}}
    blocchi = [s["filings"]["recent"]]
    for f in s["filings"].get("files", []):
        if f.get("filingTo", "9999") >= "2015-01-01":
            b = _json(base + f["name"])
            if b:
                blocchi.append(b)
    conti = sorted({d for b in blocchi for form, d, it in zip(b["form"], b["filingDate"], b["items"])
                    if form == "8-K" and "2.02" in (it or "")})
    facts = _json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    return {"sic": s.get("sic") or None, "conti": conti, "voci": estrai_voci(facts)}


def insider(cik_ok: set) -> pd.DataFrame:
    """Acquisti a mercato (codice P) di dirigenti e consiglieri, dagli archivi trimestrali SEC dei Form 4."""
    import io
    import zipfile
    parti = []
    for q in pd.period_range("2016Q1", pd.Timestamp.today().to_period("Q"), freq="Q"):
        url = f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q.year}q{q.quarter}_form345.zip"
        FRENO()
        try:
            r = requests.get(url, headers=SEC_HEADERS, timeout=180)
            if r.status_code != 200:
                print("insider", q, r.status_code, flush=True); continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            leggi = lambda n, c: pd.read_csv(z.open(n), sep="\t", usecols=c, dtype=str, on_bad_lines="skip")
            tr = leggi("NONDERIV_TRANS.tsv", ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
            tr = tr[tr["TRANS_CODE"] == "P"]
            sb = leggi("SUBMISSION.tsv", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK"])
            ow = leggi("REPORTINGOWNER.tsv", ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
            ow = ow[ow["RPTOWNER_RELATIONSHIP"].str.contains("Officer|Director", case=False, na=False)].drop_duplicates("ACCESSION_NUMBER")
            tr["usd"] = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce") * pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
            m = tr.groupby("ACCESSION_NUMBER", as_index=False)["usd"].sum().merge(sb).merge(ow)
            m["cik"] = pd.to_numeric(m["ISSUERCIK"], errors="coerce")
            m["dep"] = pd.to_datetime(m["FILING_DATE"], errors="coerce", format="mixed")
            parti.append(m.loc[m["cik"].isin(cik_ok), ["cik", "dep", "RPTOWNERCIK", "usd"]])
            print("insider", q, len(parti[-1]), flush=True)
        except Exception as e:
            print("insider", q, repr(e), flush=True)
    return pd.concat(parti, ignore_index=True) if parti else pd.DataFrame(columns=["cik", "dep", "RPTOWNERCIK", "usd"])


def main():
    CACHE.mkdir(exist_ok=True)
    uni = LiveProvider().universe(["NYSE", "Nasdaq"])
    p = prezzi(uni["ticker"].tolist() + ["SPY"])
    contro = (p["Close"] * p["Volume"]).rolling(20).mean()
    ok = (contro >= 20e6).sum() >= 60
    tick = [t for t in ok[ok].index if t != "SPY"]
    cik = dict(zip(uni["ticker"], uni["cik"].astype(int)))
    # una sola classe di azioni per società: la più scambiata
    ordine = contro[tick].mean().sort_values(ascending=False).index
    scelti, visti = [], set()
    for t in ordine:
        if t in cik and cik[t] not in visti:
            visti.add(cik[t]); scelti.append(t)
    print("titoli con prezzi", p["Close"].shape[1], "liquidi", len(scelti), flush=True)
    soc, fatti = {}, 0
    with ThreadPoolExecutor(8) as ex:
        for t, r in zip(scelti, ex.map(lambda t: societa(cik[t]), scelti)):
            soc[t] = r
            fatti += 1
            if fatti % 200 == 0:
                print("SEC", fatti, "/", len(scelti), flush=True)
    p = {c: m[scelti + ["SPY"]] for c, m in p.items()}
    with open(CACHE / "dati.pkl", "wb") as f:
        pickle.dump({"prezzi": p, "soc": soc, "universo": int(len(uni)), "cik": {t: cik[t] for t in scelti},
                     "frazionamenti": sorted(set(FRAZIONAMENTI)), "insider": insider({cik[t] for t in scelti})}, f)


if __name__ == "__main__":
    if (CACHE / "dati.pkl").exists():
        print("dati già in cache"); sys.exit()
    main()

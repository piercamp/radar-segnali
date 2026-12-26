"""Tracciamento dei segnali: registra i migliori di ogni seduta e misura cosa è successo dopo."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def append_signals(log_path: Path, risultati: pd.DataFrame, data: str, n: int) -> pd.DataFrame:
    top = risultati[risultati["idoneo"]].head(n)
    nuovi = pd.DataFrame({"data_segnale": data, "ticker": top["ticker"],
                          "punteggio": top["punteggio"], "prezzo_segnale": top["chiusura"]})
    if log_path.exists():
        log = pd.read_csv(log_path)
        log = log[log["data_segnale"] != data]  # riesecuzione della stessa seduta: sovrascrive
        log = pd.concat([log, nuovi], ignore_index=True)
    else:
        log = nuovi
    log.to_csv(log_path, index=False)
    return log


def evaluate(log: pd.DataFrame, prices: dict[str, pd.DataFrame], orizzonti: list[int]) -> pd.DataFrame:
    """Rendimento a N sedute di ogni segnale, e differenza rispetto a SPY nello stesso periodo."""
    spy = prices.get("SPY")
    righe = []
    for _, s in log.iterrows():
        df = prices.get(s["ticker"])
        rec = s.to_dict()
        for n in orizzonti:
            rec[f"rend_{n}g"] = rec[f"vs_spy_{n}g"] = np.nan
            if df is None or spy is None:
                continue
            idx = df.index[df.index.strftime("%Y-%m-%d") >= s["data_segnale"]]
            if len(idx) <= n:
                continue
            i0 = df.index.get_loc(idx[0])
            p0, pn = df["Close"].iloc[i0], df["Close"].iloc[i0 + n]
            r = pn / p0 - 1
            sp = spy["Close"]
            j0 = sp.index.searchsorted(df.index[i0])
            rs = sp.iloc[min(j0 + n, len(sp) - 1)] / sp.iloc[j0] - 1
            rec[f"rend_{n}g"], rec[f"vs_spy_{n}g"] = r, r - rs
        righe.append(rec)
    return pd.DataFrame(righe)


def summary(ev: pd.DataFrame, orizzonti: list[int]) -> dict:
    out = {"segnali_totali": int(len(ev))}
    for n in orizzonti:
        col = ev.get(f"vs_spy_{n}g")
        if col is None or col.dropna().empty:
            out[f"{n}g"] = "dati insufficienti"
            continue
        c = col.dropna()
        out[f"{n}g"] = {"segnali_misurati": int(len(c)),
                        "quota_meglio_di_spy": round(float((c > 0).mean()), 2),
                        "extra_rendimento_medio": round(float(c.mean()), 4)}
    return out


# --- Allerte effettive del radar mattina -------------------------------------------------------
# I radar mattina e sera (attività pianificate) aggiungono una riga per ogni allerta a output/allerte_log.csv
# (o una riga con ticker "NESSUNA" nei giorni senza allerte). Qui si simula cosa sarebbe successo
# seguendo le regole del regolamento: ingresso all'apertura della seduta del giorno dell'allerta
# (per il radar sera, che esce a seduta in corso, all'apertura della seduta successiva),
# stop -3%, presa parziale +2% (metà, poi stop a pareggio), target +5%, uscita a chiusura dopo
# max_sedute. Se nello stesso giorno sono toccati stop e livello di profitto si assume prima lo stop
# (ipotesi prudente: con i soli prezzi giornalieri l'ordine non è noto).

COLONNE_ALLERTE = ["data_allerta", "radar", "seduta_dati", "ticker", "punteggio", "segnali_6", "chiusura_rif"]


def simulate_alert(df: pd.DataFrame, data: str, stop=-0.03, parz=0.02, target=0.05,
                   max_sedute=20, costo=0.01, dal_giorno_dopo=False) -> dict:
    giorni_idx = df.index.strftime("%Y-%m-%d")
    idx = df.index[giorni_idx > data] if dal_giorno_dopo else df.index[giorni_idx >= data]
    if len(idx) == 0:
        return {"esito": "in attesa"}
    i0 = df.index.get_loc(idx[0])
    entry = float(df["Open"].iloc[i0])
    lv_stop, lv_parz, lv_tgt = entry * (1 + stop), entry * (1 + parz), entry * (1 + target)
    quota, realizzato, preso_parz = 1.0, 0.0, False
    esito, uscita_data = None, None
    giorni = df.iloc[i0:i0 + max_sedute]
    for k, (d, r) in enumerate(giorni.iterrows()):
        o, h, l, c = r["Open"], r["High"], r["Low"], r["Close"]
        s = entry if preso_parz else lv_stop
        if k > 0 and o <= s:                      # apertura già sotto lo stop: si esce all'apertura
            realizzato += quota * (o / entry - 1); quota = 0
            esito = "pareggio dopo parziale" if preso_parz else "stop (in apertura)"
        elif l <= s:
            realizzato += quota * (s / entry - 1); quota = 0
            esito = "pareggio dopo parziale" if preso_parz else "stop"
        else:
            if not preso_parz and h >= lv_parz:
                realizzato += 0.5 * parz; quota = 0.5; preso_parz = True
            if h >= lv_tgt:
                realizzato += quota * target; quota = 0; esito = "target"
        if quota == 0:
            uscita_data = str(d.date()); break
    if quota > 0:
        if len(giorni) < max_sedute:
            return {"esito": "aperta", "ingresso": round(entry, 4),
                    "rend_corrente": round(realizzato + quota * (giorni["Close"].iloc[-1] / entry - 1), 4)}
        realizzato += quota * (giorni["Close"].iloc[-1] / entry - 1)
        esito, uscita_data = "scadenza 20 sedute", str(giorni.index[-1].date())
    return {"esito": esito, "ingresso": round(entry, 4), "data_uscita": uscita_data,
            "rend_lordo": round(realizzato, 4), "rend_netto": round(realizzato - costo, 4)}


def evaluate_alerts(path: Path, prices: dict[str, pd.DataFrame], ev_segnali_orizzonti=(1, 5, 20)):
    if not path.exists():
        return pd.DataFrame(), {"allerte_totali": 0, "nota": "registro vuoto"}
    log = pd.read_csv(path, dtype={"ticker": str})
    if "radar" not in log:
        log["radar"] = "mattina"
    log["radar"] = log["radar"].fillna("mattina")
    giorni_radar = int(log["data_allerta"].nunique())
    al = log[log["ticker"].fillna("NESSUNA").str.upper() != "NESSUNA"].copy()
    righe = []
    for _, a in al.iterrows():
        df = prices.get(a["ticker"])
        rec = a.to_dict()
        rec.update(simulate_alert(df, a["data_allerta"], dal_giorno_dopo=a["radar"] == "sera") if df is not None else {"esito": "prezzi N/D"})
        righe.append(rec)
    ev = pd.DataFrame(righe)
    # finché tutte le allerte sono aperte la colonna rend_netto non esiste
    chiuse = ev[ev["rend_netto"].notna()] if "rend_netto" in ev else ev.iloc[0:0]
    out = {"giorni_radar_registrati": giorni_radar, **_sintesi(al, chiuse)}
    out["per_radar"] = {
        r: {"giorni_registrati": int(log.loc[log["radar"] == r, "data_allerta"].nunique()),
            **_sintesi(al[al["radar"] == r], chiuse[chiuse["radar"] == r] if len(chiuse) else chiuse)}
        for r in ("mattina", "sera")}
    return ev, out


def _sintesi(al: pd.DataFrame, chiuse: pd.DataFrame) -> dict:
    out = {"allerte_totali": int(len(al)), "allerte_chiuse": int(len(chiuse))}
    if len(chiuse):
        rn = chiuse["rend_netto"]
        out.update({"quota_in_utile_netto": round(float((rn > 0).mean()), 2),
                    "rend_netto_medio": round(float(rn.mean()), 4),
                    "risultato_eur_200_per_allerta": round(float(rn.sum() * 200), 1),
                    "esiti": chiuse["esito"].value_counts().to_dict()})
    return out

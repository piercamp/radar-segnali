"""Prova storica di criteri diversi, con le stesse regole di misura per tutti.

- Segnale calcolato a chiusura, ingresso all'apertura della seduta dopo.
- Ogni operazione è confrontata con SPY e con la media dei titoli liquidi negli stessi giorni.
  Il secondo confronto è il più severo: usa gli stessi titoli sopravvissuti fino a oggi.
- Due periodi: 2017-2022 (sviluppo) e 2023-2026 (verifica).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="Mean of empty slice")

OUT = Path(__file__).resolve().parent / "risultati"
PERIODI = {"2017-2022": ("2017-01-01", "2022-12-31"), "2023-2026": ("2023-01-01", "2026-12-31")}
COSTI = (0.01, 0.025)


# ---------------------------------------------------------------- bilanci
def trimestri(righe) -> pd.DataFrame:
    """Valori trimestrali; il quarto trimestre è anno meno i tre già pubblicati."""
    q, anni = {}, []
    for a, b, v, f in righe:
        if not a:
            continue
        gg = (pd.Timestamp(b) - pd.Timestamp(a)).days
        if 80 <= gg <= 100:
            if b not in q or f < q[b][1]:
                q[b] = (float(v), f)
        elif 350 <= gg <= 380:
            anni.append((a, b, float(v), f))
    for a, b, v, f in anni:
        if b in q:
            continue
        tre = [x for x in q if a < x < b]
        if len(tre) == 3:
            q[b] = (v - sum(q[x][0] for x in tre), max([f] + [q[x][1] for x in tre]))
    d = pd.DataFrame([(b, v, f) for b, (v, f) in q.items()], columns=["fine", "val", "dep"])
    return d.sort_values("fine").reset_index(drop=True)


def indicatori(voci: dict) -> pd.DataFrame | None:
    r = trimestri(voci.get("ricavi", []))
    if len(r) < 7:
        return None
    r["fine"] = pd.to_datetime(r["fine"])
    d = r.rename(columns={"val": "ricavi"})
    c = trimestri(voci.get("costo", []))
    s = pd.DataFrame([(b, float(v), f) for a, b, v, f in voci.get("scorte", [])], columns=["fine", "scorte", "dep_s"])
    if len(c):
        c["fine"] = pd.to_datetime(c["fine"])
        d = d.merge(c.rename(columns={"val": "costo", "dep": "dep_c"}), on="fine", how="left")
    else:
        d["costo"], d["dep_c"] = np.nan, None
    if len(s):
        s["fine"] = pd.to_datetime(s["fine"])
        d = d.merge(s.sort_values("dep_s").drop_duplicates("fine"), on="fine", how="left")
    else:
        d["scorte"], d["dep_s"] = np.nan, None
    d["dep"] = pd.to_datetime(d[["dep", "dep_c", "dep_s"]].apply(lambda x: max(y for y in x if isinstance(y, str)), axis=1))
    d["marg"] = np.where(d["ricavi"] > 0, 1 - d["costo"] / d["ricavi"], np.nan)
    d["gg_sc"] = np.where((d["costo"] > 0) & (d["scorte"] > 0), d["scorte"] / d["costo"] * 91, np.nan)
    # confronto con lo stesso trimestre dell'anno prima (tolleranza 20 giorni)
    prima = d[["fine", "ricavi", "marg", "gg_sc"]].copy()
    prima["fine"] = prima["fine"] + pd.Timedelta(days=365)
    d = pd.merge_asof(d.sort_values("fine"), prima.sort_values("fine"), on="fine", direction="nearest",
                      tolerance=pd.Timedelta(days=20), suffixes=("", "_ap"))
    d["cresc"] = np.where(d["ricavi_ap"] > 0, d["ricavi"] / d["ricavi_ap"] - 1, np.nan)
    d["tesa"] = (d["gg_sc"] < d["gg_sc_ap"]) & (d["marg"] > d["marg_ap"])        # meno scorte e più margine
    d["con_scorte"] = d["gg_sc"].notna() & d["gg_sc_ap"].notna() & d["marg_ap"].notna()
    cont = d["fine"].diff().dt.days.between(80, 100)                               # trimestri consecutivi
    g = d["cresc"]
    d["accel"] = cont & cont.shift(1, fill_value=False) & (g > g.shift(1)) & (g.shift(1) > g.shift(2)) & (g >= 0.10)
    d["carenza"] = cont & d["tesa"] & d["tesa"].shift(1, fill_value=False) & (g > g.shift(1)) & (g >= 0.10)
    return d


# ---------------------------------------------------------------- mercato
class Mercato:
    def __init__(self, dati):
        p = dati["prezzi"]
        self.giorni = p["Close"].index
        self.tick = [t for t in p["Close"].columns if t != "SPY"]
        self.col = {t: j for j, t in enumerate(self.tick)}
        self.O, self.H, self.L, self.C, self.V = (p[k][self.tick].to_numpy("float64", copy=True) for k in ["Open", "High", "Low", "Close", "Volume"])
        self.spyO, self.spyC = p["Open"]["SPY"].to_numpy("float64"), p["Close"]["SPY"].to_numpy("float64")
        C = pd.DataFrame(self.C)
        self.contro = (C * self.V).rolling(20).mean().to_numpy()
        self.liq = (self.contro >= 20e6) & (self.C >= 5) & (C.notna().rolling(220).sum().to_numpy() >= 218)
        self.max52 = pd.DataFrame(self.H).rolling(252, min_periods=218).max().to_numpy()
        self.max63p = C.shift(1).rolling(63, min_periods=60).max().to_numpy()
        self.sma50, self.sma200 = C.rolling(50).mean().to_numpy(), C.rolling(200, min_periods=190).mean().to_numpy()
        self.r63, self.r126 = (C / C.shift(63) - 1).to_numpy(), (C / C.shift(126) - 1).to_numpy()
        s = pd.Series(self.spyC)
        self.spy_su = (s > s.rolling(200).mean()).to_numpy()
        self.spy63 = (s / s.shift(63) - 1).to_numpy()
        # media equipesata dei titoli liquidi: rendimento giornaliero e di prima giornata (apertura-chiusura)
        r = (C / C.shift(1) - 1).to_numpy()
        oc = self.C / self.O - 1
        m = np.vstack([np.zeros((1, len(self.tick)), bool), self.liq[:-1]])
        with np.errstate(all="ignore"):
            self.mr = np.nan_to_num(np.nanmean(np.where(m, np.clip(r, -.5, .5), np.nan), axis=1))
            self.moc = np.nan_to_num(np.nanmean(np.where(m, np.clip(oc, -.5, .5), np.nan), axis=1))
        self.mcum = np.cumprod(1 + self.mr)
        self.soc = dati["soc"]

    def i(self, data, dopo=True):
        """Prima seduta successiva (dopo=True) o uguale/successiva alla data."""
        return int(self.giorni.searchsorted(pd.Timestamp(data), side="right" if dopo else "left"))


def esegui(M, j, e, regola):
    """Simula una posizione aperta all'apertura della seduta e. Restituisce (seduta di uscita, rendimento lordo)."""
    T = len(M.giorni)
    if e >= T or not M.O[e, j] > 0:
        return None
    p0, tipo = M.O[e, j], regola["tipo"]
    fine = min(e + regola["max"], T) - 1 if "fine" not in regola else min(regola["fine"], T - 1)
    if fine < e:
        return None
    if tipo == "tempo":
        x = fine
        while x > e and not M.C[x, j] > 0:
            x -= 1
        return (x, M.C[x, j] / p0 - 1) if M.C[x, j] > 0 else None
    if tipo == "mobile":                                   # stop che sale: -k dal massimo di chiusura, uscita all'apertura dopo
        massimo, ult = p0, p0
        for k in range(e, fine + 1):
            c = M.C[k, j]
            if not c > 0:
                continue
            ult = c
            massimo = max(massimo, c)
            if c <= massimo * (1 - regola["k"]):
                if k + 1 < T and M.O[k + 1, j] > 0:
                    return k + 1, M.O[k + 1, j] / p0 - 1
                return k, c / p0 - 1
        return fine, ult / p0 - 1
    if tipo == "attuale":                                  # stop -3%, metà a +2% e stop a pareggio, resto a +5%
        q, r, h = 1.0, 0.0, False
        ult = p0
        for k in range(e, fine + 1):
            o, hi, lo, c = M.O[k, j], M.H[k, j], M.L[k, j], M.C[k, j]
            if not c > 0:
                continue
            ult = c
            s = p0 if h else p0 * .97
            if k > e and o <= s:
                return k, r + q * (o / p0 - 1)
            if regola.get("ottimista") and not h and hi >= p0 * 1.02:   # stesso giorno: prima il profitto, poi lo stop
                r, q, h = .01, .5, True
                if hi >= p0 * 1.05:
                    return k, .035
                s = p0 if lo <= p0 * .97 else 0
            if lo <= s:
                return k, r + q * (s / p0 - 1)
            if not h and hi >= p0 * 1.02:
                r, q, h = .01, .5, True
            if hi >= p0 * 1.05:
                return k, r + q * .05
        return fine, r + q * (ult / p0 - 1)
    raise ValueError(tipo)


def operazioni(M, segnali):
    """segnali: (seduta del segnale, colonna, rango, regola). Niente doppioni sullo stesso titolo mentre è aperto."""
    libero, out = {}, []
    for s, j, rango, reg in sorted(segnali, key=lambda x: (x[0], -x[2])):
        e = s + 1
        if e <= libero.get(j, -1):
            continue
        x = esegui(M, j, e, reg)
        if x is None or not np.isfinite(x[1]) or x[1] > 20:
            continue
        u, lordo = x
        libero[j] = u
        out.append((e, u, j, rango, lordo, M.spyC[u] / M.spyO[e] - 1, (1 + M.moc[e]) * M.mcum[u] / M.mcum[e] - 1))
    return pd.DataFrame(out, columns=["e", "u", "j", "rango", "lordo", "spy", "media"]).astype({"e": int, "u": int, "j": int})


def sintesi(M, op):
    out = {}
    for nome, (a, b) in PERIODI.items():
        g = M.giorni[op["e"].to_numpy(int)]
        d = op[(g >= a) & (g <= b)].copy()
        if len(d) < 20:
            out[nome] = {"operazioni": int(len(d)), "nota": "dati insufficienti"}
            continue
        mese = M.giorni[d["e"].to_numpy(int)].to_period("M")
        dm = (d["lordo"] - d["media"]).groupby(mese).mean()
        r = {"operazioni": int(len(d)), "giorni_medi": round(float((d["u"] - d["e"] + 1).mean()), 1),
             "lordo_medio": d["lordo"].mean(), "lordo_mediano": d["lordo"].median(),
             "vs_spy": (d["lordo"] - d["spy"]).mean(), "vs_media": (d["lordo"] - d["media"]).mean(),
             "t_vs_media": dm.mean() / dm.std() * len(dm) ** .5 if len(dm) > 5 and dm.std() > 0 else np.nan,
             "in_utile_lordo": (d["lordo"] > 0).mean(), "peggior_5pct": d["lordo"].quantile(.05)}
        for c in COSTI:
            r[f"netto_{c:.1%}"] = d["lordo"].mean() - c
            r[f"in_utile_netto_{c:.1%}"] = (d["lordo"] > c).mean()
            r[f"portafoglio_{c:.1%}"] = portafoglio(M, d, c, a, b)
        out[nome] = r
    return out


def portafoglio(M, d, costo, a, b):
    """1.000 di capitale, 5 posti da 200 non reinvestiti; a parità di giorno vince il rango più alto."""
    aperte, presi, chiuso = [], [], 0.0
    for r in d.sort_values(["e", "rango"], ascending=[True, False]).itertuples():
        chiuso += sum(x[2] for x in aperte if x[0] < r.e)
        aperte = [x for x in aperte if x[0] >= r.e]
        if 1000 + chiuso - 200 * len(aperte) < 200:
            continue
        if len(aperte) < 5 and all(x[1] != r.j for x in aperte):
            aperte.append((r.u, r.j, 200 * (r.lordo - costo))); presi.append((r.u, 200 * (r.lordo - costo)))
    mesi = pd.period_range(a, min(pd.Timestamp(b), M.giorni[-1]), freq="M")
    pnl = pd.Series(0.0, index=mesi)
    for u, x in presi:
        pnl[min(M.giorni[u].to_period("M"), mesi[-1])] += x
    cum = 1000 + pnl.cumsum()
    return {"operazioni_mese": len(presi) / len(mesi), "rend_mensile_medio": pnl.mean() / 1000,
            "mesi_positivi": (pnl > 0).mean(), "mesi_sopra_3_5": (pnl >= 35).mean(),
            "calo_massimo": float((cum / np.maximum(cum.cummax(), 1000) - 1).min()), "capitale_finale": float(cum.iloc[-1])}


# ---------------------------------------------------------------- criteri
def prepara_bilanci(M):
    return {t: x for t in M.tick if (x := indicatori(M.soc[t]["voci"])) is not None}


def prepara_conti(M):
    """Per titolo: sedute degli annunci e reazione (chiusura prima -> chiusura dopo) rispetto alla media."""
    out = {}
    T = len(M.giorni)
    for t in M.tick:
        j, ev = M.col[t], []
        for d in M.soc[t]["conti"]:
            k = M.i(d, dopo=False)
            if k < 1 or k + 1 >= T or (ev and k - ev[-1][0] < 40):   # sotto 40 sedute: non è un nuovo trimestre
                continue
            r = M.C[k + 1, j] / M.C[k - 1, j] - 1
            ev.append((k, r - (M.mcum[k + 1] / M.mcum[k - 1] - 1), r))
        out[t] = ev
    return out


def c_attuale(M, ottimista=False):
    with np.errstate(all="ignore"):
        trend = (M.C > M.sma200) * 10.0 + (M.sma50 > M.sma200) * 8.0 + (M.C > M.sma50) * 7.0
        ok = M.liq
        rk = lambda x: pd.DataFrame(np.where(ok, x, np.nan)).rank(axis=1, pct=True).to_numpy()
        ch = np.vstack([np.zeros((1, M.C.shape[1])), np.diff(M.C, axis=0)])
        su = pd.DataFrame(np.where(ch > 0, M.V, 0)).rolling(50).sum().to_numpy()
        giu = pd.DataFrame(np.where(ch < 0, M.V, 0)).rolling(50).sum().to_numpy()
        p = np.where(ok, trend + 15 * rk(M.r126) + 10 * rk(M.r63) + 7.5 * rk(su / giu) + 7.5 * rk(M.C / M.max52), -1)
    p = np.nan_to_num(p, nan=-1)
    reg = {"tipo": "attuale", "max": 20, "ottimista": ottimista}
    return [(s, int(j), p[s, j], reg) for s in range(252, len(p)) for j in np.argsort(-p[s])[:3] if p[s, j] > 0]


MOBILE = {"tipo": "mobile", "k": .20, "max": 120}


def c_carenza(M, B):
    out = []
    for t, d in B.items():
        j = M.col[t]
        for dep in d.loc[d["carenza"], "dep"]:
            k = M.i(dep)
            for s in range(k, min(k + 60, len(M.giorni))):
                if M.liq[s, j] and M.spy_su[s] and M.C[s, j] > M.max63p[s, j]:
                    out.append((s, j, M.r63[s, j], MOBILE)); break
    return out


def c_carenza_settore(M, B):
    """Carenza letta sul gruppo (SIC a 3 cifre): almeno 3 società con scorte, e almeno il 60% con meno scorte e più margine."""
    T, gruppi = len(M.giorni), {}
    for t, d in B.items():
        sic = M.soc[t]["sic"]
        d = d[d["con_scorte"]]
        if sic and len(d):
            gruppi.setdefault(sic[:3], []).append((M.col[t], d))
    out, storia = [], {}
    for g, membri in gruppi.items():
        if len(membri) < 3:
            continue
        stato = np.full((T, len(membri)), np.nan)
        for n, (j, d) in enumerate(membri):
            for dep, tesa in zip(d["dep"], d["tesa"]):
                k = M.i(dep)
                stato[k:k + 130, n] = float(tesa)
        n = np.isfinite(stato).sum(1)
        quota = np.where(n >= 3, np.nansum(stato, 1) / np.maximum(n, 1), 0)
        acceso = (n >= 3) & (quota >= .6)
        storia[g] = acceso
        for m, (j, d) in enumerate(membri):
            si = acceso & (stato[:, m] == 1) & M.liq[:, j] & M.spy_su & (M.C[:, j] > M.max63p[:, j])
            out += [(int(s), j, M.r63[s, j], MOBILE) for s in np.flatnonzero(si)]
    return out, storia


def c_aspettative(M, B):
    sic = {t: (M.soc[t]["sic"] or "")[:2] for t in M.tick}
    gr = {}
    for t, s in sic.items():
        if s:
            gr.setdefault(s, []).append(M.col[t])
    with np.errstate(all="ignore"):
        forte = {s: (np.nanmean(np.where(M.liq[:, c], (M.r63[:, c] > M.spy63[:, None]).astype(float), np.nan), axis=1) >= .5)
                 & (((M.r63[:, c] > M.spy63[:, None]) & M.liq[:, c]).sum(1) >= 3) for s, c in gr.items()}
    out = []
    for t, d in B.items():
        j, s2 = M.col[t], sic[t]
        if not s2:
            continue
        for dep in d.loc[d["accel"], "dep"]:
            k = M.i(dep)
            for s in range(k, min(k + 20, len(M.giorni))):
                if M.liq[s, j] and forte[s2][s] and M.C[s, j] >= .9 * M.max52[s, j]:
                    out.append((s, j, M.r63[s, j], MOBILE)); break
    return out


def c_massimi(M):
    out, mesi = [], M.giorni.to_period("M")
    for s in np.flatnonzero(np.r_[False, mesi[1:] != mesi[:-1]]):
        with np.errstate(all="ignore"):
            v = np.where(M.liq[s] & (M.C[s] >= .97 * M.max52[s]), M.r126[s], np.nan)
        for j in [x for x in np.argsort(-np.nan_to_num(v, nan=-9))[:10] if np.isfinite(v[x])]:
            out.append((int(s), int(j), v[j], {"tipo": "mobile", "k": .20, "max": 60}))
    return out


def c_trimestrali(M, E):
    """Data attesa = stesso trimestre dell'anno prima + 364 giorni: era conoscibile in anticipo."""
    T = len(M.giorni)
    pari = {}
    for t in M.tick:
        s = (M.soc[t]["sic"] or "")[:3]
        if s:
            pari.setdefault(s, []).append(t)
    annunci = {s: sorted((k + 1, t, x) for t in ts for k, x, _ in E[t] if np.isfinite(x)) for s, ts in pari.items()}
    seg = {k: [] for k in ["prima_tutti", "attrav_tutti", "prima_storia", "attrav_storia", "prima_pari", "attrav_pari", "attrav_entrambi"]}
    eventi = []
    for t in M.tick:
        j, ev = M.col[t], E[t]
        sett = (M.soc[t]["sic"] or "")[:3]
        for n in range(4, len(ev)):
            atteso = M.i(M.giorni[ev[n - 4][0]] + pd.Timedelta(days=364), dopo=False)
            vero, reaz, reaz_g = ev[n]
            if vero > atteso + 40 or atteso >= T:   # oltre 40 sedute manca un trimestre nei dati
                continue
            s = atteso - 11                                     # ingresso 10 sedute prima della data attesa
            if s < 252 or vero <= s + 1 or not M.liq[s, j] or not np.isfinite(reaz):
                continue
            passate = [x for k, x, _ in ev[:n] if k + 1 <= s and np.isfinite(x)][-8:]
            storia = len(passate) >= 6 and np.mean(passate) > .01 and np.mean(np.array(passate) > 0) >= .7 \
                and M.C[s, j] >= .9 * M.max52[s, j]
            rango = np.log(M.contro[s, j])
            prima = {"tipo": "tempo", "fine": min(atteso, vero) - 1 if vero < atteso else atteso - 1}
            if vero < atteso:                                   # annuncio anticipato: ci si trova dentro, si esce il giorno dopo
                prima = {"tipo": "tempo", "fine": min(vero + 1, atteso - 1)}
            attr = {"tipo": "tempo", "fine": min(vero + 1, atteso + 10)}   # se tarda troppo si esce comunque
            # società dello stesso gruppo che hanno già pubblicato nelle ultime 15 sedute, viste 4 sedute prima della data attesa
            sp = atteso - 4
            vic = [x for k, tt, x in annunci.get(sett, []) if sp - 15 <= k <= sp and tt != t]
            buoni = vero > sp + 1 and len(vic) >= 2 and np.mean(vic) >= .03 and M.liq[sp, j]
            seg["prima_tutti"].append((s, j, rango, prima)); seg["attrav_tutti"].append((s, j, rango, attr))
            if storia:
                q = np.mean(passate)
                seg["prima_storia"].append((s, j, q, prima)); seg["attrav_storia"].append((s, j, q, attr))
            if buoni:
                q = np.mean(vic)
                f = {"tipo": "tempo", "fine": max(atteso - 1, sp + 1)}
                if f["fine"] >= vero:
                    f = {"tipo": "tempo", "fine": vero + 1}
                seg["prima_pari"].append((sp, j, q, f)); seg["attrav_pari"].append((sp, j, q, attr))
            if storia and buoni:
                seg["attrav_entrambi"].append((sp, j, np.mean(vic), attr))
            eventi.append((M.giorni[vero], reaz, reaz_g, storia, buoni))
    ev = pd.DataFrame(eventi, columns=["data", "reaz", "reaz_g", "storia", "pari"])
    prev = {}
    for nome, (a, b) in PERIODI.items():
        d = ev[(ev["data"] >= a) & (ev["data"] <= b)]
        prev[nome] = {k: {"annunci": int(len(x)), "sale": (x["reaz_g"] > 0).mean(), "salto_su_10": (x["reaz_g"] >= .10).mean(),
                          "salto_giu_10": (x["reaz_g"] <= -.10).mean(), "reazione_media": x["reaz_g"].mean()} if len(x) else {"annunci": 0}
                      for k, x in {"tutti": d, "storia_positiva": d[d["storia"]], "pari_positivi": d[d["pari"]],
                                   "entrambi": d[d["storia"] & d["pari"]]}.items()}
    return seg, prev


def pulisci(x):
    if isinstance(x, dict):
        return {k: pulisci(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4) if np.isfinite(x) else None
    return x


def main(dati=None):
    if dati is None:
        with open("cache_prova/dati.pkl", "rb") as f:
            dati = pickle.load(f)
    M = Mercato(dati)
    B, E = prepara_bilanci(M), prepara_conti(M)
    sett, storia = c_carenza_settore(M, B)
    tri, prev = c_trimestrali(M, E)
    criteri = {"attuale_tecnico": c_attuale(M), "attuale_ottimista": c_attuale(M, True), "carenza_societa": c_carenza(M, B), "carenza_settore": sett,
               "aspettative_in_salita": c_aspettative(M, B), "massimi_52_settimane": c_massimi(M),
               **{f"trimestrali_{k}": v for k, v in tri.items()}}
    ris = {"copertura": {"prime_sedute": str(M.giorni[0].date()), "ultima_seduta": str(M.giorni[-1].date()),
                         "titoli": len(M.tick), "con_bilanci": len(B), "con_date_conti": sum(len(x) >= 8 for x in E.values()),
                         "annunci": sum(len(x) for x in E.values()), "universo_attuale": dati["universo"]}}
    bench = {}
    for n, (a, b) in PERIODI.items():
        k = np.flatnonzero((M.giorni >= a) & (M.giorni <= b))
        mesi = M.giorni[k[-1]].to_period("M").ordinal - M.giorni[k[0]].to_period("M").ordinal + 1
        rs, rm = M.spyC[k[-1]] / M.spyC[k[0]], M.mcum[k[-1]] / M.mcum[k[0]]
        bench[n] = {"spy_mensile_composto": rs ** (1 / mesi) - 1, "media_titoli_mensile_composto": rm ** (1 / mesi) - 1}
    ris["riferimenti"] = bench
    ris["criteri"], tutte = {}, []
    for nome, s in criteri.items():
        op = operazioni(M, s)
        ris["criteri"][nome] = sintesi(M, op)
        op["criterio"] = nome
        tutte.append(op)
        print(nome, len(s), len(op), flush=True)
    ris["previsione_annunci"] = prev
    ris["settori_in_carenza"] = {g: [str(M.giorni[i].date()) for i in np.flatnonzero(a & ~np.r_[False, a[:-1]])][-12:]
                                 for g, a in storia.items() if a.any()}
    OUT.mkdir(exist_ok=True)
    t = pd.concat(tutte)
    t["ticker"] = [M.tick[j] for j in t["j"]]
    t["ingresso"], t["uscita"] = M.giorni[t["e"].to_numpy(int)].strftime("%Y-%m-%d"), M.giorni[t["u"].to_numpy(int)].strftime("%Y-%m-%d")
    t[~t["criterio"].str.contains("tutti")][["criterio", "ticker", "ingresso", "uscita", "lordo", "spy", "media"]].round(4).to_csv(OUT / "operazioni.csv", index=False)
    (OUT / "risultati.json").write_text(json.dumps(pulisci(ris), indent=1, ensure_ascii=False))
    return ris, t, M


if __name__ == "__main__":
    main()

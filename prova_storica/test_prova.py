"""Collaudo su dati simulati: senza vantaggio la prova non deve trovarne; con un vantaggio inserito deve vederlo."""
import numpy as np
import pandas as pd

from prova_storica import prova


def finto(n=160, salto=0.0, seme=1):
    r = np.random.default_rng(seme)
    g = pd.bdate_range("2015-06-01", "2026-12-24"); T = len(g)
    tick = [f"T{i:03d}" for i in range(n)]
    mkt = r.normal(.0004, .009, T)
    rend = mkt[:, None] + r.normal(0, .015, (T, n))
    soc, trim = {}, pd.date_range("2015-03-31", "2026-09-30", freq="QE")
    for i, t in enumerate(tick):
        conti, ric, cos, sco = [], [], [], []
        v = 100.
        for q in trim:
            d = q + pd.Timedelta(days=int(15 + i * 7 % 60))   # annunci sparsi nel trimestre
            if d < g[-3]:
                conti.append(str(d.date()))
                k = g.searchsorted(d)
                rend[k, i] += r.normal(0, .05)
                rend[max(k - 8, 0):k, i] += salto / 8
            v *= 1 + r.normal(.03, .04)
            a = str((q - pd.offsets.QuarterEnd(1) + pd.Timedelta(days=1)).date()); dep = str((d + pd.Timedelta(days=5)).date())
            ric.append((a, str(q.date()), v, dep)); cos.append((a, str(q.date()), v * r.uniform(.5, .6), dep))
            sco.append((None, str(q.date()), v * r.uniform(.3, .5), dep))
        soc[t] = {"sic": str(3670 + i % 8 * 10), "conti": conti, "voci": {"ricavi": ric, "costo": cos, "scorte": sco}}
    C = 50 * np.exp(np.cumsum(rend, 0)); C = np.c_[C, 200 * np.exp(np.cumsum(mkt))]
    O = np.vstack([C[:1], C[:-1]]); hl = np.abs(r.normal(0, .006, C.shape))
    f = lambda x: pd.DataFrame(x, index=g, columns=tick + ["SPY"])
    return {"prezzi": {"Open": f(O), "High": f(np.maximum(O, C) * (1 + hl)), "Low": f(np.minimum(O, C) * (1 - hl)),
                       "Close": f(C), "Volume": f(np.full(C.shape, 5e7))}, "soc": soc, "universo": n}


def test_senza_vantaggio(tmp_path, monkeypatch):
    monkeypatch.setattr(prova, "OUT", tmp_path)
    ris, t, M = prova.main(finto())
    for k, v in ris["criteri"].items():
        for p in v.values():
            if p["operazioni"] > 300:
                assert abs(p["vs_media"]) < .012, (k, p)
    assert (t["u"] >= t["e"]).all()


def test_vantaggio_inserito(tmp_path, monkeypatch):
    monkeypatch.setattr(prova, "OUT", tmp_path)
    ris, *_ = prova.main(finto(salto=.03, seme=2))
    p = ris["criteri"]["trimestrali_prima_tutti"]["2023-2026"]
    assert p["vs_media"] > .015 and p["t_vs_media"] > 4


def test_quarto_trimestre():
    righe = [("2020-01-01", "2020-03-31", 10, "2020-05-01"), ("2020-04-01", "2020-06-30", 11, "2020-08-01"),
             ("2020-07-01", "2020-09-30", 12, "2020-11-01"), ("2020-01-01", "2020-12-31", 50, "2021-02-20")]
    d = prova.trimestri(righe)
    assert d["val"].tolist() == [10, 11, 12, 17] and d["dep"].iloc[-1] == "2021-02-20"


def test_regola_attuale():
    M = prova.Mercato(finto(n=12))
    M.O[300, 0] = 100; M.L[300, 0], M.H[300, 0], M.C[300, 0] = 99, 106, 105
    assert prova.esegui(M, 0, 300, {"tipo": "attuale", "max": 20}) == (300, .035)
    M.L[300, 0] = 96
    u, x = prova.esegui(M, 0, 300, {"tipo": "attuale", "max": 20})
    assert u == 300 and abs(x + .03) < 1e-9

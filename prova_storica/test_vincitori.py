"""Collaudo su dati simulati: nessun segnale deve sembrare utile se il futuro è casuale, e nessun dato futuro deve entrare."""
import numpy as np
import pandas as pd

from prova_storica import prova, vincitori
from prova_storica.test_prova import finto


def arricchisci(d):
    tick = [t for t in d["prezzi"]["Close"].columns if t != "SPY"]
    r = np.random.default_rng(5)
    ins = []
    for i, t in enumerate(tick):
        v = d["soc"][t]["voci"]
        v["utile"] = [(a, b, x * r.uniform(-.1, .2), f) for a, b, x, f in v["ricavi"]]
        v["azioni"] = [(a, b, 1e8, f) for a, b, x, f in v["ricavi"]]
        v["attivo"] = [(None, b, x * 5, f) for a, b, x, f in v["ricavi"]]
        for g in r.choice(pd.bdate_range("2016-06-01", "2026-12-01"), 6):
            ins += [(i, g, "1", 2e5), (i, g, "2", 2e5)]
    d["cik"] = {t: i for i, t in enumerate(tick)}
    d["frazionamenti"] = []
    d["insider"] = pd.DataFrame(ins, columns=["cik", "dep", "RPTOWNERCIK", "usd"])
    return d


def test_caso_puro(tmp_path):
    ris, d, e = vincitori.main(arricchisci(finto(n=160, seme=3)), tmp_path)
    t = [v[p]["t_extra"] for v in ris["segnali"].values() for p in v]
    assert len(t) > 20 and np.nanmean(np.abs(t) > 3) < .1, sorted(t)
    assert abs(ris["modello"]["rendimento_atteso"]["extra"]) < .03
    assert (e["massimo"] >= .5).all()


def test_niente_futuro():
    """Cambiando tutti i prezzi dopo una data, le fotografie precedenti devono restare identiche."""
    a = arricchisci(finto(n=24, seme=4)); b = arricchisci(finto(n=24, seme=4))
    taglio = pd.Timestamp("2021-06-30")
    for k in ["Open", "High", "Low", "Close"]:
        m = b["prezzi"][k]; m.loc[m.index > taglio] *= 1.7
    da, db = (vincitori.fotografie(prova.Mercato(x), x)[0] for x in (a, b))
    esiti = ["massimo", "minimo", "finale", "mobile", "quando", "extra", "spy6", "vince", "crolla", "data", "periodo"]
    fa, fb = (x[x["data"] <= taglio].drop(columns=esiti).set_index(["s", "j"]) for x in (da, db))
    i = fa.index.intersection(fb.index)
    assert len(i) > 500
    pd.testing.assert_frame_equal(fa.loc[i], fb.loc[i])


def test_cassa_cumulata():
    r = [("2020-01-01", "2020-03-31", 1, "a"), ("2020-01-01", "2020-06-30", 3, "b"), ("2020-01-01", "2020-09-30", 6, "c"), ("2020-01-01", "2020-12-31", 10, "d")]
    assert vincitori.ttm(r) == [("2020-12-31", 10.0, "d")]

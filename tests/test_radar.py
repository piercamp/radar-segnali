"""Collaudo con dati simulati: verifica filtri, N/D, veti, tracciamento."""
import datetime as dt
import json

import numpy as np
import pandas as pd

from radar import run
from radar.data_sources import _parse_form4

OGGI = dt.date(2026, 11, 12)


class FakeProvider:
    """Mercato simulato: 300 titoli, alcuni in trend, alcuni illiquidi, alcuni con storico corto."""

    def __init__(self, fine: dt.date, seed: int = 7):
        self.fine = fine
        rng = np.random.default_rng(seed)
        self.idx = pd.bdate_range(end=pd.Timestamp(fine), periods=300)
        self.tickers = [f"T{i:03d}" for i in range(300)]
        self.px = {}
        for i, t in enumerate(self.tickers):
            drift = 0.0015 if i < 40 else (-0.001 if i < 80 else 0.0)
            r = rng.normal(drift, 0.018, len(self.idx))
            c = 50 * np.exp(np.cumsum(r))
            vol = (2e6 if i % 10 else 5e3) * rng.uniform(0.6, 1.4, len(self.idx))  # ogni 10° illiquido
            df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": vol},
                              index=self.idx)
            self.px[t] = df.tail(100) if t == "T005" else df  # storico corto
        s = 400 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(self.idx))))
        self.px["NVDA"] = self.px["T001"].copy()
        self.px["SPY"] = pd.DataFrame({"Open": s, "High": s, "Low": s, "Close": s, "Volume": 1e8},
                                      index=self.idx)

    def universe(self, borse):
        return pd.DataFrame({"ticker": self.tickers, "name": [f"Società {t}" for t in self.tickers],
                             "cik": range(1, 301), "exchange": "NYSE"})

    def prices(self, tickers):
        return {t: self.px[t] for t in tickers if t in self.px}

    def insider_purchases(self, cik_by_ticker, giorni):
        out = {t: [] for t in cik_by_ticker}
        primi = list(cik_by_ticker)
        out[primi[0]] = [{"insider": "CEO A", "valore_usd": 800_000}, {"insider": "CFO B", "valore_usd": 300_000}]
        out[primi[3]] = None  # SEC non raggiungibile per questo titolo
        return out

    def short_volume(self, tickers):
        return {t: 0.55 for t in tickers}

    def fundamentals(self, tickers):
        base = {"revenueGrowth": 0.1, "earningsGrowth": 0.05, "operatingMargins": 0.2,
                "debtToEquity": 60, "forwardPE": 22, "sector": "Consumer Defensive",
                "prossima_trimestrale": self.fine + dt.timedelta(days=40)}
        out = {t: dict(base) for t in tickers}
        out[tickers[1]]["prossima_trimestrale"] = self.fine + dt.timedelta(days=2)  # veto
        out[tickers[2]] = {}  # fondamentali assenti
        return out


def test_end_to_end(tmp_path):
    p = FakeProvider(OGGI)
    rap = run.main(provider=p, out_dir=tmp_path, oggi=OGGI)
    c = pd.read_csv(tmp_path / "candidati_latest.csv")

    assert rap["seduta_completa"]
    assert c["idoneo"].sum() == 30 and len(c) <= 40
    assert "T005" not in set(c["ticker"])                                  # storico corto escluso
    assert not any(int(t[1:]) % 10 == 0 for t in c["ticker"])             # illiquidi esclusi
    assert c["punteggio"].between(0, 100).all()
    # i titoli simulati in trend dominano la classifica
    assert (c.head(10)["ticker"].str[1:].astype(int) < 40).mean() >= 0.7

    tutti = pd.read_csv(tmp_path / "storico" / f"candidati_{rap['seduta']}.csv")
    ordine = list(tutti["ticker"])
    veto = tutti[tutti["veto"].fillna("") != ""]
    assert len(veto) >= 1 and not veto["idoneo"].any()                    # veto trimestrale rispettato
    assert rap["fonti_ko"]["insider_N/D"] == 1

    m = pd.read_csv(tmp_path / "monitorati_latest.csv")
    assert set(m["ticker"]) >= {"NVDA"}
    log = pd.read_csv(tmp_path / "segnali_log.csv")
    assert len(log) == 10 and log["ticker"].isin(ordine).all()


def test_completezza_bassa_non_idonea(tmp_path):
    p = FakeProvider(OGGI)
    p.fundamentals = lambda tickers: {t: {} for t in tickers}             # nessun fondamentale
    p.insider_purchases = lambda m, g: {t: None for t in m}               # SEC giù
    run.main(provider=p, out_dir=tmp_path, oggi=OGGI)
    c = pd.read_csv(tmp_path / "candidati_latest.csv")
    assert (c["completezza"] < 0.85).all() and not c["idoneo"].any()      # N/D -> nessuna allerta


def test_copertura_insufficiente(tmp_path):
    p = FakeProvider(OGGI)
    full = p.prices
    p.prices = lambda tickers: {k: v for k, v in full(tickers).items() if not k.startswith("T") or int(k[1:]) < 100}
    rap = run.main(provider=p, out_dir=tmp_path, oggi=OGGI)
    assert not rap["seduta_completa"] and rap["candidati_idonei"] == 0


def test_tracciamento_performance(tmp_path):
    run.main(provider=FakeProvider(OGGI - dt.timedelta(days=42)), out_dir=tmp_path,
             oggi=OGGI - dt.timedelta(days=42))
    rap = run.main(provider=FakeProvider(OGGI), out_dir=tmp_path, oggi=OGGI)
    perf = rap["performance_segnali"]
    assert perf["segnali_totali"] == 20
    assert perf["20g"]["segnali_misurati"] == 10


def test_parse_form4():
    xml = """<ownershipDocument><reportingOwner><reportingOwnerId><rptOwnerName>Rossi Mario</rptOwnerName>
    </reportingOwnerId><reportingOwnerRelationship><officerTitle>CEO</officerTitle></reportingOwnerRelationship>
    </reportingOwner><nonDerivativeTable>
    <nonDerivativeTransaction><transactionCoding><transactionCode>P</transactionCode></transactionCoding>
    <transactionAmounts><transactionShares><value>1000</value></transactionShares>
    <transactionPricePerShare><value>150.5</value></transactionPricePerShare></transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction><transactionCoding><transactionCode>S</transactionCode></transactionCoding>
    <transactionAmounts><transactionShares><value>500</value></transactionShares>
    <transactionPricePerShare><value>151</value></transactionPricePerShare></transactionAmounts>
    </nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""
    out = _parse_form4(xml, "2026-11-10")
    assert len(out) == 1 and out[0]["valore_usd"] == 150500 and out[0]["ruolo"] == "CEO"


def _ohlc(righe):
    idx = pd.bdate_range("2026-12-01", periods=len(righe))
    return pd.DataFrame(righe, columns=["Open", "High", "Low", "Close"], index=idx)


def test_allerta_stop():
    from radar.track import simulate_alert
    df = _ohlc([(100, 101, 96, 97)] + [(97, 98, 96, 97)] * 25)
    r = simulate_alert(df, "2026-12-01")
    assert r["esito"] == "stop" and r["rend_lordo"] == -0.03 and r["rend_netto"] == -0.04


def test_allerta_parziale_poi_target():
    from radar.track import simulate_alert
    df = _ohlc([(100, 102.5, 99, 102), (102, 105.5, 101, 105)] + [(105, 106, 104, 105)] * 25)
    r = simulate_alert(df, "2026-12-01")
    assert r["esito"] == "target" and abs(r["rend_lordo"] - 0.035) < 1e-9


def test_allerta_parziale_poi_pareggio():
    from radar.track import simulate_alert
    df = _ohlc([(100, 102.5, 99, 101), (101, 101, 99.5, 100)] + [(100, 101, 99, 100)] * 25)
    r = simulate_alert(df, "2026-12-01")
    assert r["esito"] == "pareggio dopo parziale" and abs(r["rend_lordo"] - 0.01) < 1e-9


def test_allerta_aperta():
    from radar.track import simulate_alert
    df = _ohlc([(100, 101, 99, 100.5)] * 3)
    assert simulate_alert(df, "2026-12-01")["esito"] == "aperta"


def test_registro_allerte_nel_rapporto(tmp_path):
    (tmp_path / "allerte_log.csv").write_text(
        "data_allerta,seduta_dati,ticker,punteggio,segnali_6,chiusura_rif\n"
        "2026-09-01,2026-08-31,T001,80,4,50\n2026-09-02,2026-09-01,NESSUNA,,,\n")
    rap = run.main(provider=FakeProvider(OGGI), out_dir=tmp_path, oggi=OGGI)
    pa = rap["performance_allerte"]
    assert pa["giorni_radar_registrati"] == 2 and pa["allerte_totali"] == 1 and pa["allerte_chiuse"] == 1
    assert (tmp_path / "allerte_performance.csv").exists()


def test_allerta_sera_entra_il_giorno_dopo():
    from radar.track import simulate_alert
    df = _ohlc([(100, 101, 90, 91), (200, 201, 199, 200)] + [(200, 201, 199, 200)] * 3)
    r = simulate_alert(df, "2026-12-01", dal_giorno_dopo=True)
    assert r["ingresso"] == 200 and r["esito"] == "aperta"


def test_registra_allerte_su_server(tmp_path):
    import json
    import subprocess
    from radar.registra_allerte import leggi, registra

    def g(cwd, *a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True,
                              capture_output=True, text=True).stdout
    srv, a, b = tmp_path / "srv.git", tmp_path / "a", tmp_path / "b"
    g(tmp_path, "init", "--bare", "-b", "main", str(srv))
    g(tmp_path, "clone", str(srv), str(a))
    g(a, "checkout", "-B", "main")
    (a / "output").mkdir()
    (a / "output/allerte_log.csv").write_text(
        "data_allerta,seduta_dati,ticker,punteggio,segnali_6,chiusura_rif\n2026-12-01,2026-11-30,OLD,70,3,9\n")
    (a / "output/rapporto_latest.json").write_text(json.dumps({"seduta": "2026-12-24"}))
    (a / "output/candidati_latest.csv").write_text("ticker,punteggio,chiusura\nABC,80,10\nXYZ,79,20\n")
    g(a, "add", ".")
    g(a, "commit", "-m", "x")
    g(a, "push", "origin", "main")
    g(tmp_path, "clone", str(srv), str(b))
    registra(a, "mattina", ["ABC:4", "XYZ:3"], "2026-12-28", attesa=0)
    registra(b, "sera", [], "2026-12-28", attesa=0)            # copia vecchia: deve riallinearsi
    registra(a, "mattina", ["XYZ:5"], "2026-12-28", attesa=0)   # riesecuzione: niente doppioni
    righe = leggi(g(srv, "show", "main:output/allerte_log.csv"))
    assert [(r["radar"], r["ticker"], r["segnali_6"]) for r in righe] == [
        ("mattina", "OLD", "3"), ("sera", "NESSUNA", ""), ("mattina", "XYZ", "5")]
    try:
        registra(a, "sera", ["ZZZ"], "2026-12-28", attesa=0)
        assert False
    except ValueError:
        pass


def test_registro_con_sole_allerte_aperte(tmp_path):
    from radar.track import evaluate_alerts
    p = tmp_path / "allerte_log.csv"
    p.write_text("data_allerta,radar,seduta_dati,ticker,punteggio,segnali_6,chiusura_rif\n"
                 "2026-12-01,mattina,2026-11-30,ABC,80,4,100\n2026-12-01,sera,2026-11-30,NESSUNA,,,\n")
    ev, out = evaluate_alerts(p, {"ABC": _ohlc([(100, 101, 99, 100.5)] * 3)})
    assert ev["esito"].tolist() == ["aperta"] and out["allerte_totali"] == 1 and out["allerte_chiuse"] == 0
    assert out["per_radar"]["sera"] == {"giorni_registrati": 1, "allerte_totali": 0, "allerte_chiuse": 0}

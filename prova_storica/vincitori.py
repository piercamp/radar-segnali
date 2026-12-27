"""Che cosa precede un rialzo di almeno il 50% in 6 mesi?

Ogni fine mese si fotografano TUTTI i titoli liquidi con i soli dati noti quel giorno, poi si guarda che cosa
succede nelle 126 sedute dopo (ingresso all'apertura successiva). Così ogni segnale è misurato sia su chi è salito
sia su chi non è salito. Sviluppo: 2017-2022. Verifica: 2023-2026.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from prova_storica import prova

H = 126
SV, VE = "2017-2022", "2023-2026"


def ttm(righe):
    """Somma degli ultimi 4 trimestri; i flussi di cassa cumulati nell'anno vengono prima scomposti."""
    per = {(a, b): (float(v), f) for a, b, v, f in righe if a}
    q = {}
    for (a, b), (v, f) in sorted(per.items(), key=lambda x: x[0][1]):
        gg = (pd.Timestamp(b) - pd.Timestamp(a)).days
        if 80 <= gg <= 100:
            q.setdefault(b, (v, f))
        elif gg > 100:                                       # cumulato: tolgo il cumulato precedente con lo stesso inizio
            pr = [(bb, x) for (aa, bb), x in per.items() if aa == a and 80 <= (pd.Timestamp(b) - pd.Timestamp(bb)).days <= 100]
            if pr:
                q.setdefault(b, (v - pr[0][1][0], max(f, pr[0][1][1])))
    fini = sorted(q)
    out = []
    for i in range(3, len(fini)):
        w = fini[i - 3:i + 1]
        if (pd.Timestamp(w[3]) - pd.Timestamp(w[0])).days < 300:
            out.append((w[3], sum(q[x][0] for x in w), max(q[x][1] for x in w)))
    return out


def gradino(M, coppie, durata=200):
    """Serie giornaliera dell'ultimo valore noto; dopo `durata` sedute senza aggiornamenti il dato è scaduto."""
    v = np.full(len(M.giorni), np.nan)
    for dep, x in sorted(coppie, key=lambda y: y[0]):
        k = M.i(dep)
        v[k:k + durata] = x
    return v


def fotografie(M, dati):
    mesi = M.giorni.to_period("M")
    fine = np.flatnonzero(np.r_[mesi[1:] != mesi[:-1], False])
    fine = np.array([s for s in fine if M.giorni[s] >= pd.Timestamp("2016-12-30") and s + H < len(M.giorni)])
    N, C = len(M.tick), pd.DataFrame(M.C)
    with np.errstate(all="ignore"):
        r = (C / C.shift(1) - 1)
        g = {"forza_12m_escluso_ultimo": C.shift(21) / C.shift(252) - 1, "forza_6m": pd.DataFrame(M.r126),
             "forza_1m": C / C.shift(21) - 1, "vicinanza_max_52s": pd.DataFrame(M.C / M.max52),
             "volatilita": r.rolling(63).std(), "salto_max_1m": r.rolling(21).max(),
             "volumi_in_aumento": pd.DataFrame(M.contro) / pd.DataFrame(M.contro).rolling(126).mean(),
             "dimensione_scambi": np.log(pd.DataFrame(M.contro)), "sopra_media_200": pd.DataFrame(M.C / M.sma200 - 1)}
    F = {k: v.to_numpy()[fine] for k, v in g.items()}
    E, B = prova.prepara_conti(M), prova.prepara_bilanci(M)
    nomi = ["crescita_ricavi", "accelerazione_ricavi", "margine_in_aumento", "scorte_in_calo", "margine_netto", "cassa_su_valore",
            "debito_su_attivo", "prezzo_su_ricavi", "valore_mercato", "reazione_ultimi_conti", "insider_compratori", "insider_usd"]
    for k in nomi:
        F[k] = np.full((len(fine), N), np.nan)
    fraz = {}
    for t, d, x in dati["frazionamenti"]:
        fraz.setdefault(t, []).append((pd.Timestamp(d), x))
    ins = {c: g.sort_values("dep") for c, g in dati["insider"].groupby("cik")}
    ultimo_ins = dati["insider"]["dep"].max()
    for t in M.tick:
        j, v = M.col[t], M.soc[t]["voci"]
        if t in B:
            d = B[t]
            F["crescita_ricavi"][:, j] = gradino(M, list(zip(d["dep"], d["cresc"])))[fine]
            F["accelerazione_ricavi"][:, j] = gradino(M, list(zip(d["dep"], d["cresc"] - d["cresc"].shift(1))))[fine]
            F["margine_in_aumento"][:, j] = gradino(M, list(zip(d["dep"], d["marg"] - d["marg_ap"])))[fine]
            F["scorte_in_calo"][:, j] = gradino(M, list(zip(d["dep"], 1 - d["gg_sc"] / d["gg_sc_ap"])))[fine]
        ric, uti, co, ca = (gradino(M, [(f, x) for _, x, f in ttm(v.get(k, []))])[fine] for k in ["ricavi", "utile", "cassa_op", "invest"])
        punt = lambda k: gradino(M, [(f, float(x)) for a, b, x, f in sorted(v.get(k, []), key=lambda y: y[1])])[fine]
        att, dl, db = punt("attivo"), punt("debito_lt"), punt("debito_bt")
        az = []                                               # azioni riportate ai frazionamenti successivi al deposito
        for a, b, x, f in sorted(v.get("azioni", []), key=lambda y: y[1]):
            if a and (pd.Timestamp(b) - pd.Timestamp(a)).days <= 100:
                az.append((f, float(x) * np.prod([z for dd, z in fraz.get(t, []) if dd > pd.Timestamp(f)])))
        val = gradino(M, az)[fine] * M.C[fine, j]
        val[~(val > 2e7)] = np.nan
        with np.errstate(all="ignore"):
            F["margine_netto"][:, j] = np.where(ric > 0, np.clip(uti / ric, -5, 5), np.nan)
            F["cassa_su_valore"][:, j] = np.clip((co - np.nan_to_num(ca)) / val, -2, 2)
            F["debito_su_attivo"][:, j] = np.where(att > 0, (np.nan_to_num(dl) + np.nan_to_num(db)) / att, np.nan)
            F["prezzo_su_ricavi"][:, j] = np.where(ric > 0, val / ric, np.nan)
            F["valore_mercato"][:, j] = np.log(val)
        # la reazione è nota solo dalla seduta dopo l'annuncio
        F["reazione_ultimi_conti"][:, j] = gradino(M, [(M.giorni[k + 1] - pd.Timedelta(days=1), x) for k, x, _ in E[t] if np.isfinite(x)], 66)[fine]
        gi = ins.get(dati["cik"][t])
        for n, s in enumerate(fine):
            g0 = M.giorni[s]
            if g0 > ultimo_ins + pd.Timedelta(days=5):
                continue
            nc = us = 0.
            if gi is not None:
                w = gi[(gi["dep"] < g0) & (gi["dep"] >= g0 - pd.Timedelta(days=60))]
                nc, us = float(w["RPTOWNERCIK"].nunique()), float(w["usd"].sum())
            F["insider_compratori"][n, j], F["insider_usd"][n, j] = nc, us
    # gruppo (SIC a 3 cifre): forza mediana e quota di titoli già saliti del 50% in 6 mesi, escluso il titolo stesso
    gr = {}
    for t in M.tick:
        if M.soc[t]["sic"]:
            gr.setdefault(M.soc[t]["sic"][:3], []).append(M.col[t])
    F["forza_gruppo"], F["vincitori_nel_gruppo"] = np.full((len(fine), N), np.nan), np.full((len(fine), N), np.nan)
    L, R6 = M.liq[fine], M.r126[fine]
    for c in gr.values():
        for j in c:
            a = [x for x in c if x != j]
            if len(a) < 4:
                continue
            m = np.where(L[:, a], R6[:, a], np.nan); n = np.isfinite(m).sum(1); ok = n >= 4
            if ok.any():
                F["forza_gruppo"][ok, j] = np.nanmedian(m[ok], 1)
                F["vincitori_nel_gruppo"][ok, j] = np.nansum(m[ok] >= .5, 1) / n[ok]
    # accordo tra criteri diversi negli ultimi 45 giorni (circa 31 sedute)
    seg = {"car": prova.c_carenza(M, B), "asp": prova.c_aspettative(M, B), "mas": prova.c_massimi(M)}
    acc = np.zeros((len(M.giorni), N), "int8")
    for x in seg.values():
        a = np.zeros((len(M.giorni), N), bool)
        for s, j, *_ in x:
            a[s:s + 31, j] = True
        acc += a
    F["criteri_accesi"] = acc[fine].astype(float)
    # mercato
    s = pd.Series(M.spyC); dd = s / s.rolling(252, min_periods=100).max() - 1
    ripresa = ((dd.rolling(126, min_periods=20).min() <= -.15) & (s > s.rolling(50).mean())).to_numpy()
    F["mercato_in_ripresa"] = np.repeat(ripresa[fine][:, None], N, 1).astype(float)
    F["mercato_sopra_200"] = np.repeat(M.spy_su[fine][:, None], N, 1).astype(float)
    # esiti
    es = {k: np.full((len(fine), N), np.nan) for k in ["massimo", "minimo", "finale", "mobile", "quando"]}
    for n, s0 in enumerate(fine):
        p0 = M.O[s0 + 1]
        with np.errstate(all="ignore"):
            w = M.C[s0 + 1:s0 + 1 + H] / p0 - 1
            ok = M.liq[s0] & (p0 > 0) & (np.isfinite(w).sum(0) > 100)
            w = np.where(np.isfinite(w), w, -9.)
            es["massimo"][n] = np.where(ok, w.max(0), np.nan)
            es["quando"][n] = np.where(ok, w.argmax(0), np.nan)
            es["minimo"][n] = np.where(ok, np.where(w == -9., 9, w).min(0), np.nan)
            es["finale"][n] = np.where(ok & (w[-1] > -9), w[-1], np.nan)
        for j in np.flatnonzero(ok):
            x = prova.esegui(M, j, s0 + 1, {"tipo": "mobile", "k": .20, "max": H})
            if x and x[1] < 20:
                es["mobile"][n, j] = x[1]
    d = pd.DataFrame({k: v.ravel() for k, v in {**F, **es}.items()})
    d["s"], d["j"] = np.repeat(fine, N), np.tile(np.arange(N), len(fine))
    d = d[d["massimo"].notna() & d["finale"].notna()].reset_index(drop=True)
    d["data"] = M.giorni[d["s"].to_numpy(int)]
    d["periodo"] = np.where(d["data"] < "2022-12-31", SV, VE)
    d["vince"], d["crolla"] = d["massimo"] >= .5, d["minimo"] <= -.3
    d["extra"] = d["finale"] - d.groupby("s")["finale"].transform("mean")
    d["spy6"] = M.spyC[d["s"].to_numpy(int) + H] / M.spyO[d["s"].to_numpy(int) + 1] - 1
    return d, E


def t_nw(x, lag=6):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 15:
        return np.nan
    e = x - x.mean(); v = (e @ e) / n
    for l in range(1, lag):
        v += 2 * (1 - l / lag) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n) if v > 0 else np.nan


def riga(g):
    return {"casi": int(len(g)), "vince": g["vince"].mean(), "crolla": g["crolla"].mean(), "finale_medio": g["finale"].mean(),
            "finale_mediano": g["finale"].median(), "extra": g["extra"].mean(), "stop_mobile": g["mobile"].mean()}


def segnali(d, num):
    """Quinto più alto contro tutti gli altri titoli dello stesso mese."""
    out = {}
    for f in num:
        rk = d.groupby("s")[f].rank(pct=True, method="average")
        o = {}
        for p in (SV, VE):
            q = d["periodo"] == p
            alto, basso = q & (rk > .8), q & (rk <= .2)
            if alto.sum() < 200:
                continue
            ok = d[q & rk.notna()]
            m = d[alto].groupby("s")[["vince", "crolla", "extra"]].mean() - ok.groupby("s")[["vince", "crolla", "extra"]].mean()
            o[p] = {"quinto_alto": riga(d[alto]), "quinto_basso": riga(d[basso]), "tutti": riga(ok),
                    "t_vince": t_nw(m["vince"]), "t_extra": t_nw(m["extra"])}
        out[f] = o
    return out


def bandiere(d):
    b = {"due_criteri_accesi": d["criteri_accesi"] >= 2, "un_criterio_acceso": d["criteri_accesi"] == 1,
         "insider_2_o_piu_200k": (d["insider_compratori"] >= 2) & (d["insider_usd"] >= 2e5),
         "utile_e_cassa_positivi": (d["margine_netto"] > 0) & (d["cassa_su_valore"] > 0),
         "in_perdita_senza_cassa": (d["margine_netto"] < 0) & (d["cassa_su_valore"] < 0),
         "conti_accolti_bene": d["reazione_ultimi_conti"] >= .10,
         "carenza_scorte_e_margini": (d["scorte_in_calo"] > 0) & (d["margine_in_aumento"] > 0) & (d["crescita_ricavi"] >= .1),
         "mercato_in_ripresa": d["mercato_in_ripresa"] == 1, "crollato_del_50": d["vicinanza_max_52s"] <= .5,
         "gruppo_gia_partito": d["vincitori_nel_gruppo"] >= .2}
    b["ripresa_e_gruppo_partito"] = b["mercato_in_ripresa"] & b["gruppo_gia_partito"]
    out = {}
    for k, m in b.items():
        o = {}
        for p in (SV, VE):
            q = d["periodo"] == p
            g = d[q & m]
            if len(g) < 40:
                o[p] = {"casi": int(len(g))}; continue
            if k == "mercato_in_ripresa":
                o[p] = {**riga(g), "mesi": int(g["s"].nunique()), "altri_mesi": riga(d[q & ~m])}; continue
            x = g.groupby("s")[["vince", "extra"]].mean() - d[q].groupby("s")[["vince", "extra"]].mean()
            o[p] = {**riga(g), "mesi": int(g["s"].nunique()), "titoli": int(g["j"].nunique()), "t_vince": t_nw(x["vince"].dropna()), "t_extra": t_nw(x["extra"].dropna())}
        out[k] = o
    return out


def modello(d, num):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import roc_auc_score
    num = [f for f in num if d.loc[d["data"] < "2022-06-30", f].nunique() > 2 or f in ("mercato_in_ripresa", "mercato_sopra_200")]
    X = d[num].copy()
    fissi = {"mercato_in_ripresa", "mercato_sopra_200", "criteri_accesi"}
    for f in num:
        if f not in fissi:
            X[f] = d.groupby("s")[f].rank(pct=True)             # posizione nel mese: confrontabile tra anni diversi
    tr = (d["data"] < "2022-06-30").to_numpy()                   # gli esiti dello sviluppo finiscono prima della verifica
    te = (d["periodo"] == VE).to_numpy()
    par = dict(max_iter=200, learning_rate=.04, max_leaf_nodes=12, min_samples_leaf=300, l2_regularization=5, random_state=0)
    P = {k: HistGradientBoostingClassifier(**par).fit(X[tr], d.loc[tr, k]).predict_proba(X[te])[:, 1] for k in ["vince", "crolla"]}
    y = d["extra"].clip(-.6, 1.0)
    P["extra"] = HistGradientBoostingRegressor(**par).fit(X[tr], y[tr]).predict(X[te])
    v = d[te].copy()
    out = {"auc_vince": roc_auc_score(v["vince"], P["vince"]), "auc_crolla": roc_auc_score(v["crolla"], P["crolla"]),
           "auc_vince_solo_volatilita": roc_auc_score(v["vince"], v["volatilita"].fillna(0)), "tutti": riga(v)}
    q = lambda x: pd.Series(x, index=v.index).groupby(v["s"]).rank(pct=True)
    regole = {"probabilita_di_vincere": P["vince"], "vincere_meno_crollare": P["vince"] - P["crolla"], "rendimento_atteso": P["extra"],
              "solo_volatilita": v["volatilita"].fillna(0).to_numpy(),
              "scarta_a_rischio_poi_vince": np.where(q(P["crolla"]) <= .7, P["vince"], -1)}
    for k, x in regole.items():
        g = v[pd.Series(x, index=v.index).groupby(v["s"]).rank(ascending=False, method="first") <= 20]
        z = g.groupby("s")["extra"].mean()
        out[k] = {**riga(g), "t_extra": t_nw(z), "per_anno": {str(a): riga(h) for a, h in g.groupby(g["data"].dt.year)}}
    return out


def cause(M, d, E):
    """Episodi distinti (stesso titolo: almeno 126 sedute tra uno e l'altro). Da dove arriva il guadagno fino al massimo?"""
    gr = {}
    for t in M.tick:
        if M.soc[t]["sic"]:
            gr.setdefault(M.soc[t]["sic"][:3], []).append(M.col[t])
    libero, righe = {}, []
    for r in d[d["vince"]].sort_values("s").itertuples():
        if r.s < libero.get(r.j, -1):
            continue
        libero[r.j] = r.s + H
        t, a, b = M.tick[r.j], r.s + 1, r.s + 1 + int(r.quando)
        c = np.r_[M.O[a, r.j], M.C[a:b + 1, r.j]]
        c = pd.Series(c).ffill().to_numpy(); g = np.diff(np.log(c)); tot = g.sum()
        if tot <= 0:
            continue
        ev = np.zeros(len(g), bool)
        for k, *_ in E[t]:
            for z in (k, k + 1):
                if a <= z <= b:
                    ev[z - a] = True
        q_conti, nc = g[ev].sum() / tot, np.where(ev, 0, g)
        sic = (M.soc[t]["sic"] or "")[:3]
        altri = [x for x in gr.get(sic, []) if x != r.j and M.liq[r.s, x]]
        with np.errstate(all="ignore"):
            gm = np.nanmedian(M.C[b, altri] / M.O[a, altri] - 1) if len(altri) >= 4 else np.nan
        mk = M.mcum[b] / M.mcum[a] - 1
        righe.append({"ticker": t, "data": str(r.data.date()), "massimo": r.massimo, "sic": sic, "finale": r.finale, "quota_conti": q_conti,
                      "evento_secco": nc.max() / tot >= .4, "conti": q_conti >= .4, "gruppo": bool(gm >= .20), "mercato": bool(mk >= .15),
                      "ripartenza": bool(r.vicinanza_max_52s <= .6), "gia_forte": bool(r.vicinanza_max_52s >= .9)})
    e = pd.DataFrame(righe)
    ordine = [("evento_secco", "evento secco fuori dai conti"), ("conti", "conti trimestrali"), ("mercato", "rimbalzo del mercato"),
              ("gruppo", "tema di settore"), ("ripartenza", "ripartenza dopo un crollo")]
    e["causa"] = "salita graduale propria"
    for k, n in reversed(ordine):
        e.loc[e[k], "causa"] = n
    e["periodo"] = np.where(e["data"] < "2022-12-31", SV, VE)
    return e


def main(dati=None, out=prova.OUT):
    if dati is None:
        with open("cache_prova/dati.pkl", "rb") as f:
            dati = pickle.load(f)
    M = prova.Mercato(dati)
    d, E = fotografie(M, dati)
    esiti = {"massimo", "minimo", "finale", "mobile", "quando", "s", "j", "data", "periodo", "vince", "crolla", "extra", "spy6"}
    num = [c for c in d.columns if c not in esiti]
    e = cause(M, d, E)
    ris = {"copertura": {"fotografie": int(len(d)), "titoli": int(d["j"].nunique()), "mesi": int(d["s"].nunique()), "prima": str(d["data"].min().date()),
                         "ultima": str(d["data"].max().date()), "dati_presenti": {f: d[f].notna().mean() for f in num},
                         "insider_righe": int(len(dati["insider"])), "insider_fino_a": str(dati["insider"]["dep"].max())[:10]},
           "base": {p: {**riga(g), "spy": g.groupby("s")["spy6"].first().mean(), "tiene_50_a_fine": (g.loc[g["vince"], "finale"] >= .5).mean()} for p, g in d.groupby("periodo")},
           "per_anno": {str(a): riga(g) for a, g in d.groupby(d["data"].dt.year)},
           "segnali": segnali(d, [f for f in num if f not in ("mercato_in_ripresa", "mercato_sopra_200", "criteri_accesi")]),
           "bandiere": bandiere(d), "modello": modello(d, num),
           "cause": {p: {"episodi": int(len(g)), "principale": g["causa"].value_counts(normalize=True).to_dict(),
                         "presenti": {k: g[k].mean() for k in ["evento_secco", "conti", "gruppo", "mercato", "ripartenza", "gia_forte"]}} for p, g in e.groupby("periodo")},
           "esempi": {k: g.sort_values("massimo", ascending=False).head(15)[["ticker", "data", "massimo"]].to_dict("records") for k, g in e[e["data"] >= "2023"].groupby("causa")}}
    out.mkdir(exist_ok=True)
    e.round(3).to_csv(out / "episodi_50.csv", index=False)
    (out / "vincitori.json").write_text(json.dumps(prova.pulisci(ris), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    return ris, d, e


if __name__ == "__main__":
    main()

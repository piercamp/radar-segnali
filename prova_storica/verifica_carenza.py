"""Prova a smontare il segnale «meno scorte, più margine, ricavi +10%»."""
import json
import pickle

import numpy as np
import pandas as pd

from prova_storica import prova, vincitori as v


def r(g):
    return {"casi": int(len(g)), "titoli": int(g["j"].nunique()), "finale": g["finale"].mean(), "mediana": g["finale"].median(),
            "extra": g["extra"].mean(), "extra_mediana": g["extra"].median(), "vs_spy": (g["finale"] - g["spy6"]).mean(),
            "batte_spy": (g["finale"] > g["spy6"]).mean(), "vince": g["vince"].mean(), "crolla": g["crolla"].mean(),
            "t_spy": v.t_nw((g["finale"] - g["spy6"]).groupby(g["s"]).mean()), "t_extra": v.t_nw(g.groupby("s")["extra"].mean())}


def due(g):
    return {p: r(x) for p, x in g.groupby("periodo") if len(x) > 50}


def cinque(d, g, costo, n=5, giri=3000):
    """n titoli a caso tra quelli segnalati, tenuti 6 mesi, poi si ricomincia; capitale reinvestito."""
    rng, mesi = np.random.default_rng(0), sorted(d["s"].unique())
    out = {}
    for p, (a, b) in {"2017-2022": (0, 72), "2023-2026": (72, len(mesi))}.items():
        cap, sp = np.ones(giri), 1.0
        for s in mesi[a:b:6]:
            x = g.loc[g["s"] == s, "finale"].to_numpy()
            sp *= 1 + d.loc[d["s"] == s, "spy6"].iloc[0]
            if len(x) >= n:
                cap *= 1 + np.array([rng.choice(x, n, replace=False).mean() for _ in range(giri)]) - costo
        m = len(mesi[a:b:6]) * 6
        out[p] = {"mensile_mediano": np.median(cap) ** (1 / m) - 1, "mensile_sfortunato_10": np.quantile(cap, .1) ** (1 / m) - 1,
                  "mensile_fortunato_90": np.quantile(cap, .9) ** (1 / m) - 1, "spy_mensile": sp ** (1 / m) - 1, "batte_spy": (cap > sp).mean(), "mesi": m}
    return out


def main():
    with open("cache_prova/dati.pkl", "rb") as f:
        dati = pickle.load(f)
    M = prova.Mercato(dati)
    d, _ = v.fotografie(M, dati)
    d["sic"] = [(M.soc[M.tick[j]]["sic"] or "") for j in d["j"]]
    sc, mg, cr = d["scorte_in_calo"], d["margine_in_aumento"], d["crescita_ricavi"]
    g = d[(sc > 0) & (mg > 0) & (cr >= .1)]
    con = d[sc.notna() & mg.notna() & cr.notna()]
    chip = g["sic"].str[:3].isin(["367", "357", "355", "366"])
    alti = g.groupby("j")["extra"].sum().sort_values(ascending=False).index[:20]
    ris = {"segnale": due(g), "tutti_con_scorte": due(con), "solo_crescita_10": due(con[con["crescita_ricavi"] >= .1]),
           "per_anno": {str(a): r(x) for a, x in g.groupby(g["data"].dt.year)}, "senza_elettronica": due(g[~chip]), "solo_elettronica": due(g[chip]),
           "senza_20_titoli_migliori": due(g[~g["j"].isin(alti)]), "titoli_migliori": [M.tick[j] for j in alti],
           "non_volatili": due(g[g["volatilita"] <= .03]), "grandi": due(g[g["valore_mercato"] >= np.log(2e9)]),
           "in_utile": due(g[g["margine_netto"] > 0]), "in_utile_non_volatili": due(g[(g["margine_netto"] > 0) & (g["volatilita"] <= .03)]),
           "soglie_severe": due(d[(sc > .10) & (mg > .01) & (cr >= .15)]), "soglie_larghe": due(d[(sc > 0) & (mg > 0) & (cr >= .05)]),
           "cinque_titoli_costo_1": cinque(d, g, .01), "cinque_titoli_costo_2_5": cinque(d, g, .025),
           "venti_titoli_costo_1": cinque(d, g, .01, n=20), "segnalati_al_mese": g.groupby("s").size().describe().to_dict()}
    u = M.giorni[-1]                                           # nessun elenco di titoli attuali: è una prova, non un consiglio
    ris["ultima_seduta"] = str(u.date())
    (prova.OUT / "verifica_carenza.json").write_text(json.dumps(prova.pulisci(ris), indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

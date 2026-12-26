"""Registra su GitHub le allerte di un radar e verifica che siano arrivate davvero.

Uso, dalla cartella del repository:
  python3 -m radar.registra_allerte --radar mattina ABC:4 XYZ:3   (ticker:segnali su 6)
  python3 -m radar.registra_allerte --radar sera ABC              (senza segnali)
  python3 -m radar.registra_allerte --radar mattina               (nessuna allerta)
  python3 -m radar.registra_allerte --radar mattina --prova       (controlla l'accesso, non scrive)

Punteggio, chiusura e seduta vengono letti dai file del motore. Solo libreria standard.
Ultima riga stampata: "REGISTRO OK ..." oppure "REGISTRO ERRORE ..." (codice di uscita 1).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

COLONNE = ["data_allerta", "radar", "seduta_dati", "ticker", "punteggio", "segnali_6", "chiusura_rif"]
LOG = "output/allerte_log.csv"


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"git {args[0]}: {(r.stderr or r.stdout).strip()[-400:]}")
    return r.stdout


def leggi(testo: str) -> list[dict]:
    righe = list(csv.DictReader(io.StringIO(testo)))
    for r in righe:
        r["radar"] = r.get("radar") or "mattina"
    return righe


def nuove_righe(repo: Path, radar: str, allerte: list[str], data: str) -> list[dict]:
    seduta = json.loads((repo / "output/rapporto_latest.json").read_text())["seduta"]
    base = {"data_allerta": data, "radar": radar, "seduta_dati": seduta}
    if not allerte:
        return [{**base, "ticker": "NESSUNA", "punteggio": "", "segnali_6": "", "chiusura_rif": ""}]
    with open(repo / "output/candidati_latest.csv", newline="") as f:
        cand = {r["ticker"]: r for r in csv.DictReader(f)}
    righe = {}
    for a in allerte:
        t, _, seg = a.strip().upper().partition(":")
        if t not in cand:
            raise ValueError(f"{t} non è tra i candidati del motore")
        if seg and not (seg.isdigit() and int(seg) <= 6):
            raise ValueError(f"segnali non validi per {t}: {seg}")
        righe[t] = {**base, "ticker": t, "punteggio": cand[t]["punteggio"], "segnali_6": seg,
                    "chiusura_rif": cand[t]["chiusura"]}
    return list(righe.values())


def aggiorna(repo: Path, nuove: list[dict]) -> None:
    p = repo / LOG
    chiave = (nuove[0]["data_allerta"], nuove[0]["radar"])
    vecchie = [r for r in leggi(p.read_text()) if (r["data_allerta"], r["radar"]) != chiave] if p.exists() else []
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, COLONNE, lineterminator="\n")
        w.writeheader()
        w.writerows(vecchie + nuove)


def registra(repo: Path, radar: str, allerte: list[str], data: str, tentativi: int = 4, attesa: float = 5) -> str:
    git(repo, "config", "user.name", "piercamp")
    git(repo, "config", "user.email", "piercamp@users.noreply.github.com")
    if git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        raise RuntimeError("la copia locale contiene modifiche non salvate")
    if git(repo, "branch", "--show-current").strip() != "main":
        raise RuntimeError("la copia locale non è sul ramo main")
    # le allerte si basano sui file con cui il radar ha lavorato: si leggono prima di aggiornare la copia
    nuove = nuove_righe(repo, radar, allerte, data)
    errore = None
    for n in range(tentativi):
        if n:
            time.sleep(attesa * n)
        try:
            git(repo, "fetch", "origin", "main")
            git(repo, "reset", "--hard", "FETCH_HEAD")
            aggiorna(repo, nuove)
            git(repo, "add", LOG)
            if git(repo, "diff", "--cached", "--name-only").strip():
                git(repo, "commit", "-m", f"Allerte radar {radar} {data}")
                git(repo, "push", "origin", "HEAD:main")
            git(repo, "fetch", "origin", "main")   # verifica: si rilegge il file dal server
            salvate = [r for r in leggi(git(repo, "show", f"FETCH_HEAD:{LOG}"))
                       if (r["data_allerta"], r["radar"]) == (data, radar)]
            if [r["ticker"] for r in salvate] != [r["ticker"] for r in nuove]:
                raise RuntimeError("righe non trovate su GitHub dopo l'invio")
            return f"REGISTRO OK {data} {radar}: " + ", ".join(r["ticker"] for r in salvate)
        except RuntimeError as e:
            errore = e
    raise RuntimeError(f"dopo {tentativi} tentativi: {errore}")


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--radar", required=True, choices=["mattina", "sera"])
    a.add_argument("--prova", action="store_true")
    a.add_argument("allerte", nargs="*")
    x = a.parse_args(argv)
    repo = Path(__file__).resolve().parent.parent
    try:
        if x.prova:
            git(repo, "push", "--dry-run", "origin", "HEAD:main")
            print("REGISTRO OK prova: accesso in scrittura disponibile, nessuna riga scritta")
        else:
            oggi = dt.datetime.now(ZoneInfo("Europe/Rome")).date().isoformat()
            print(registra(repo, x.radar, x.allerte, oggi))
        return 0
    except Exception as e:  # il radar deve poter riportare il motivo esatto
        print(f"REGISTRO ERRORE {' '.join(str(e).split())}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

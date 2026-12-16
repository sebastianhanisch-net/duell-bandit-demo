"""Rechnet die vorgerechnete Tabelle dub_tabelle.json (lange Horizonte, viele Läufe).

Aufruf aus dem Demo-Ordner: python tools/dub_tabellen.py [Zahl der Prozesse]
Die Zellen und ihre Parameter stehen in dub_evaluation.tabellen_auftraege(); die Tests rechnen Stichproben davon nach."""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dub_evaluation as ev  # noqa: E402


def main():
    prozesse = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    auftraege = ev.tabellen_auftraege()
    ergebnis = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=prozesse) as ex:
        futures = {ex.submit(ev.rechne_auftrag, a): name for name, a in auftraege.items()}
        for f in as_completed(futures):
            ergebnis[futures[f]] = f.result()
            print(f"{len(ergebnis)}/{len(auftraege)} {futures[f]} [{time.perf_counter() - start:.0f} s]", flush=True)
    geordnet = {name: ergebnis[name] for name in auftraege}
    ev.TABELLE.write_text(json.dumps(geordnet, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print("geschrieben:", ev.TABELLE)


if __name__ == "__main__":
    main()

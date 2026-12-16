"""Kennzahlen, Messzellen und Verdikte.

Regret (Yue et al., Gl. 1): jeder Duellplatz mit Station j kostet eps(b*, j) = P(b* schlägt j) - 1/2; b* ist der Condorcet-Gewinner. Ohne Gewinner gibt es diesen Regret nicht;
dann wird R_max gezeigt (eigene Größe): max_i Summe eps(i, j) über alle gespielten Plätze."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import dub_algorithms as A
import dub_constants as C
import dub_vehicle as V

TABELLE = Path(__file__).resolve().parent / "dub_tabelle.json"


# --- Kennzahlen ------------------------------------------------------------------------------------------------------------------------------

def regret_stark(zaehler, p, bstar):
    """Starker Regret zu den Platzzählern (letzte Achse: Stationen)."""
    return np.asarray(zaehler) @ (p[bstar] - 0.5)


def regret_max(zaehler, p):
    """Regret gegen die beste feste Wahl (eigene Größe)."""
    return (np.asarray(zaehler) @ (p - 0.5).T).max(axis=-1)


def zufall_exakt(p):
    """Erwarteter Regret je Runde bei zwei gleichverteilt gezogenen Stationen: (stark oder None, R_max)."""
    mittel = 2.0 * (p - 0.5).mean(axis=1)
    b = V.condorcet(p)
    return (None if b is None else float(mittel[b])), float(mittel.max())


def mittel_se(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


# --- Messzellen (dieselben Funktionen für die App, die vorgerechnete Tabelle und die Tests) -----------------------------------------------------

def _regret_an_punkten(zaehler, p):
    """(stark oder None, R_max) je Lauf und Prüfpunkt; zaehler hat die Form (Läufe, Prüfpunkte, K)."""
    b = V.condorcet(p)
    stark = None if b is None else regret_stark(zaehler, p, b)
    return stark, regret_max(zaehler, p)


def _zusammen(zaehler, p, punkte, laeufe):
    stark, rmax = _regret_an_punkten(zaehler, p)
    aus = {"laeufe": laeufe, "punkte": [int(x) for x in punkte]}
    for name, werte in (("stark", stark), ("rmax", rmax)):
        if werte is None:
            aus[name], aus[name + "_se"] = None, None
            continue
        aus[name] = [float(x) for x in werte.mean(axis=0)]
        aus[name + "_se"] = [float(x) for x in werte.std(axis=0, ddof=1) / math.sqrt(laeufe)] if laeufe > 1 else [0.0] * len(punkte)
    # Anteil der Duellplätze des Gewinners in den letzten 10 % der Runden
    b = V.condorcet(p)
    ende = list(punkte).index(punkte[-1])
    vor = list(punkte).index(max(1, (9 * int(punkte[-1])) // 10))
    fenster = zaehler[:, ende] - zaehler[:, vor]
    aus["am_ende_bester"] = None if b is None else float(fenster[:, b].sum() / fenster.sum())
    aus["am_ende_hauptstation"] = float((fenster.max(axis=1) / fenster.sum(axis=1)).mean())
    return aus


def zelle_if(p, version, t, laeufe, seed=C.SWEEP_SEED, punkte=None, mischen=True):
    punkte = A.pruefpunkte(t) if punkte is None else np.asarray(punkte)
    punkte = np.array(sorted(set(punkte.tolist()) | {max(1, (9 * t) // 10), t}), dtype=np.int64)
    res = [A.interleaved_filter(p, version, t, seed, r, punkte, mischen) for r in range(laeufe)]
    aus = _zusammen(np.stack([x["zaehler"] for x in res]), p, punkte, laeufe)
    b = V.condorcet(p)
    fertig = [x["fertig"] for x in res]
    aus["fertig"] = float(np.mean(fertig))
    aus["richtig_fertig"] = None if b is None else float(np.mean([x["fertig"] and x["kandidat"] == b for x in res]))
    aus["falsch_fertig"] = None if b is None else int(sum(x["fertig"] and x["kandidat"] != b for x in res))
    aus["erkundung_mittel"] = float(np.mean([x["t_erkundung"] for x in res]))
    aus["erkundung_fertige"] = float(np.mean([x["t_erkundung"] for x in res if x["fertig"]])) if any(fertig) else None
    ende = [x["kandidat"] for x in res if x["fertig"]]
    aus["kandidat_am_ende"] = [ende.count(i) for i in range(len(p))]
    return aus


def zelle_ucb(p, t, laeufe, seed=C.SWEEP_SEED, punkte=None, selbstduell=True, gleichstand="zufall", mischen=True):
    punkte = A.pruefpunkte(t) if punkte is None else np.asarray(punkte)
    punkte = np.array(sorted(set(punkte.tolist()) | {max(1, (9 * t) // 10), t}), dtype=np.int64)
    res = A.duell_ucb(p, t, seed, np.arange(laeufe), punkte, selbstduell, gleichstand, mischen)
    return _zusammen(res["zaehler"], p, punkte, laeufe)


def zelle_zufall(p, t, laeufe, seed=C.SWEEP_SEED, punkte=None):
    punkte = A.pruefpunkte(t) if punkte is None else np.asarray(punkte)
    punkte = np.array(sorted(set(punkte.tolist()) | {max(1, (9 * t) // 10), t}), dtype=np.int64)
    z = np.stack([A.zufallspaare(p, t, seed, r, punkte)["zaehler"] for r in range(laeufe)])
    return _zusammen(z, p, punkte, laeufe)


def wert(zelle, t, name="stark"):
    """Wert der Zelle am Prüfpunkt t."""
    return zelle[name][zelle["punkte"].index(t)]


def sweep(instanz, k, abstand, t, laeufe=C.SWEEP_LAEUFE):
    """Alle vier Verfahren über die festen Läufe: {verfahren: Zelle}."""
    p = V.matrix(instanz, k, abstand)
    return {
        A.IF1: zelle_if(p, 1, t, laeufe),
        A.IF2: zelle_if(p, 2, t, laeufe),
        A.DUELL_UCB: zelle_ucb(p, t, laeufe),
        A.ZUFALL: zelle_zufall(p, t, laeufe),
    }


# --- Vorgerechnete Tabelle -------------------------------------------------------------------------------------------------------------------

def _p_von(spec):
    inst, k, abstand = spec
    return V.matrix(inst, k, abstand)


def tabellen_auftraege():
    """Alle Zellen der vorgerechneten Tabelle: {Schlüssel: (Art, Parameter)}."""
    auftraege = {}
    instanzen = {f"bt_{k}_0.5": (V.BT, k, 0.5) for k in C.ARMZAHLEN}
    instanzen.update({"bt_6_0.2": (V.BT, 6, 0.2), "bt_6_0.1": (V.BT, 6, 0.1), "cw": (V.CW_ZYKLUS, 5, 0.5), "ssp": (V.SSP, 3, 0.5), "zyk5": (V.ZYKLUS5, 5, 0.5)})
    for k in C.ARMZAHLEN:                                           # Gegenprobe zur Armzahl-Aussage bei anderem Abstand (nur Filter)
        for v in (1, 2):
            auftraege[f"bt_{k}_1.0/IF{v}"] = ("if", (V.BT, k, 1.0), v, True)
    for name, spec in instanzen.items():
        auftraege[f"{name}/IF1"] = ("if", spec, 1, True)
        auftraege[f"{name}/IF2"] = ("if", spec, 2, True)
        auftraege[f"{name}/UCB"] = ("ucb", spec, True, "zufall", True, False, C.LAEUFE_UCB)
    for k in (4, 6):
        auftraege[f"ohne_selbstduell/{k}"] = ("ucb", (V.BT, k, 0.5), False, "zufall", True, False, C.LAEUFE_UCB)
    for k in C.ARMZAHLEN:
        for lage in ("vorn", "hinten"):
            auftraege[f"lage/{lage}/{k}/IF1"] = ("if_lage", (V.BT, k, 0.5), 1, lage)
            auftraege[f"lage/{lage}/{k}/IF2"] = ("if_lage", (V.BT, k, 0.5), 2, lage)
            auftraege[f"lage/{lage}/{k}/UCB_index"] = ("ucb", (V.BT, k, 0.5), True, "index", False, lage == "hinten", C.LAEUFE_IF)
            auftraege[f"lage/{lage}/{k}/UCB"] = ("ucb", (V.BT, k, 0.5), True, "zufall", False, lage == "hinten", C.LAEUFE_IF)
    for t in C.HORIZONTE:
        for v in (1, 2):
            auftraege[f"horizont/{t}/IF{v}"] = ("horizont", v, t, C.LAEUFE_IF)
    for v in (1, 2):
        auftraege[f"horizont_viele/1000/IF{v}"] = ("horizont", v, 1000, 3000)
    return auftraege


def rechne_auftrag(auftrag):
    art = auftrag[0]
    if art == "if":
        _, spec, version, mischen = auftrag
        return zelle_if(_p_von(spec), version, C.TABELLE_T, C.LAEUFE_IF, punkte=C.TABELLE_PRUEFPUNKTE, mischen=mischen)
    if art == "ucb":
        _, spec, selbstduell, gleichstand, mischen, umgekehrt, laeufe = auftrag
        p = _p_von(spec)
        if umgekehrt:
            p = p[::-1, ::-1]                                        # Gewinner steht an letzter Stelle
        return zelle_ucb(p, C.TABELLE_T, laeufe, punkte=C.TABELLE_PRUEFPUNKTE, selbstduell=selbstduell, gleichstand=gleichstand, mischen=mischen)
    if art == "if_lage":
        _, spec, version, lage = auftrag
        p = _p_von(spec)
        if lage == "hinten":
            p = p[::-1, ::-1]
        return zelle_if(p, version, C.TABELLE_T, C.LAEUFE_IF, punkte=C.TABELLE_PRUEFPUNKTE, mischen=False)
    if art == "horizont":
        _, version, t, laeufe = auftrag
        return zelle_if(V.bradley_terry(6, 0.5), version, t, laeufe, punkte=(t,))
    raise ValueError(art)


def lade_tabelle():
    return json.loads(TABELLE.read_text(encoding="utf-8"))


def loglog_steigung(xs, ys):
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def steigung_k(tabelle, verfahren, abstand=0.5):
    """Steigung log Regret (bei T = 50000) gegen log K; verfahren: IF1, IF2 oder UCB (UCB nur bei Abstand 0,5 gerechnet)."""
    werte = [wert(tabelle[f"bt_{k}_{abstand}/{verfahren}"], C.TABELLE_T) for k in C.ARMZAHLEN]
    return loglog_steigung(C.ARMZAHLEN, werte)


def stufe_v10a(steigung):
    lo, hi = C.V10A_PROPORTIONAL
    return "etwa proportional zu K" if lo <= steigung <= hi else ("stärker als proportional" if steigung > hi else "schwächer als proportional")


# --- Ein Lauf --------------------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    instanz: int = C.DEFAULT_INSTANZ
    k: int = C.DEFAULT_K
    abstand: float = C.DEFAULT_ABSTAND
    verfahren: int = C.DEFAULT_VERFAHREN
    t: int = C.DEFAULT_T
    seed: int = C.DEFAULT_SEED


@dataclass
class Lauf:
    s: Settings
    p: np.ndarray
    bstar: int | None
    punkte: np.ndarray
    zaehler: np.ndarray            # (Prüfpunkte, K)
    paare: np.ndarray              # (K, K), oberes Dreieck
    stark: np.ndarray | None
    rmax: np.ndarray
    kandidat: int | None = None    # nur Interleaved Filter
    t_erkundung: int | None = None
    fertig: bool | None = None
    verlauf: list | None = None

    @property
    def k(self):
        return len(self.p)

    def anteil_am_ende(self, station=None):
        """Anteil der Duellplätze der Station (oder der meistgespielten) in den letzten 10 % der Runden."""
        vor = int(np.searchsorted(self.punkte, max(1, (9 * self.s.t) // 10)))
        fenster = self.zaehler[-1] - self.zaehler[vor]
        return float((fenster[station] if station is not None else fenster.max()) / fenster.sum())


def laufe(s):
    p = V.matrix(s.instanz, s.k, s.abstand)
    punkte = A.pruefpunkte(s.t)
    extra = {}
    if s.verfahren in (A.IF1, A.IF2):
        o = A.interleaved_filter(p, 1 if s.verfahren == A.IF1 else 2, s.t, s.seed, 0, punkte)
        zaehler, paare = o["zaehler"], o["paare"]
        extra = {"kandidat": o["kandidat"], "t_erkundung": o["t_erkundung"], "fertig": o["fertig"], "verlauf": o["verlauf"]}
    elif s.verfahren == A.DUELL_UCB:
        o = A.duell_ucb(p, s.t, s.seed, (0,), punkte, paare=True)
        zaehler, paare = o["zaehler"][0], o["paare"][0]
    else:
        o = A.zufallspaare(p, s.t, s.seed, 0, punkte)
        zaehler, paare = o["zaehler"], o["paare"]
    b = V.condorcet(p)
    return Lauf(s, p, b, punkte, zaehler, paare, None if b is None else regret_stark(zaehler, p, b), regret_max(zaehler, p), **extra)


def zeitfaecher(lauf, n=30):
    """Anteil der Duellplätze je Station in Zeitfächern (ungefähr logarithmisch): (Grenzen, Anteile der Form (K, Fächer))."""
    kanten = sorted({int(round(x)) for x in np.geomspace(1, lauf.s.t, n + 1)} | {lauf.s.t})
    idx = [int(np.searchsorted(lauf.punkte, c, side="right")) - 1 for c in kanten]
    idx = sorted(set(i for i in idx if i >= 0))
    grenzen = [0] + [int(lauf.punkte[i]) for i in idx]
    stand = np.vstack([np.zeros(lauf.k, dtype=np.int64), lauf.zaehler[idx]])
    anzahl = np.diff(stand, axis=0).astype(float)
    return grenzen, (anzahl / anzahl.sum(axis=1, keepdims=True)).T


# --- Verdikte (reine Funktionen) -------------------------------------------------------------------------------------------------------------

def zahl(x, stellen=2):
    s = f"{x:,.{stellen}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")


def ganz(x):
    return zahl(x, 0)


def prozent(x, stellen=0):
    return f"{zahl(100 * x, stellen)} %"


def verdict_lauf(lauf):
    """Verdikt zum einen Lauf der Ansicht; ohne Condorcet-Gewinner kein Urteil über den Regret."""
    s = lauf.s
    name = A.NAMEN[s.verfahren]
    if lauf.bstar is None:
        if s.verfahren in (A.IF1, A.IF2):
            if lauf.fertig:
                return "warning", (f"Hier gibt es keine Station, die jede andere schlägt. {name} legt sich trotzdem nach {ganz(lauf.t_erkundung)} Duellen auf **{V.name(lauf.kandidat)}** fest und spielt sie dann gegen sich selbst. "
                                   "Das ist keine richtige Antwort, denn es gibt keine; die Regret-Größe der Quelle ist nicht definiert.")
            return "info", (f"Hier gibt es keine Station, die jede andere schlägt. {name} ist nach {ganz(s.t)} Duellen noch nicht fertig. Die Regret-Größe der Quelle ist nicht definiert.")
        if s.verfahren == A.DUELL_UCB:
            return "info", (f"Hier gibt es keine Station, die jede andere schlägt. In den letzten 10 % der Runden hat die meistgespielte Station "
                            f"{prozent(lauf.anteil_am_ende())} der Duellplätze des Duell-UCB. Die Regret-Größe der Quelle ist nicht definiert.")
        return "info", "Hier gibt es keine Station, die jede andere schlägt. Zufallspaare legen sich auf nichts fest; die Regret-Größe der Quelle ist nicht definiert."
    bester = V.name(lauf.bstar)
    r = float(lauf.stark[-1])
    if s.verfahren in (A.IF1, A.IF2):
        if lauf.fertig and lauf.kandidat == lauf.bstar:
            return "success", f"{name} hat sich nach {ganz(lauf.t_erkundung)} Duellen auf **{bester}** (den Gewinner) festgelegt und spielt sie danach gegen sich selbst. Regret nach {ganz(s.t)} Duellen: **{zahl(r, 1)}**."
        if lauf.fertig:
            return "error", (f"{name} hat sich nach {ganz(lauf.t_erkundung)} Duellen auf **{V.name(lauf.kandidat)}** festgelegt, der Gewinner ist aber **{bester}**. "
                             f"Danach wächst der Regret mit jedem Duell weiter, bis {ganz(s.t)}: **{zahl(r, 1)}**.")
        return "warning", f"{name} ist nach {ganz(s.t)} Duellen noch nicht fertig: Die Erkundung läuft, der Kandidat ist {V.name(lauf.kandidat)} (Gewinner: {bester}). Regret bisher: **{zahl(r, 1)}**."
    if s.verfahren == A.DUELL_UCB:
        return "info", (f"In diesem Lauf stehen in den letzten 10 % der Runden {prozent(lauf.anteil_am_ende(lauf.bstar), 1)} der Duellplätze bei **{bester}** (Gewinner). "
                        f"Regret nach {ganz(s.t)} Duellen: **{zahl(r, 1)}**.")
    return "info", f"Zufallspaare lernen nichts. Regret nach {ganz(s.t)} Duellen: **{zahl(r, 1)}** (erwartet {zahl(zufall_exakt(lauf.p)[0] * s.t, 1)})."


def verdict_filter(zelle, version, t, laeufe, abseits_der_annahmen=False):
    """V10b: trägt der Interleaved Filter (mindestens 95 % der Läufe fertig und richtig)?"""
    anteil = zelle["richtig_fertig"]
    name = f"Interleaved Filter {version}"
    n_richtig = int(round(anteil * laeufe))
    n_unfertig = int(round((1 - zelle["fertig"]) * laeufe))
    zusatz = " Die Instanz liegt außerhalb der Annahmen der Quelle; das ist nur gemessen." if abseits_der_annahmen else ""
    detail = f"{n_richtig} von {laeufe} Läufen sind nach {ganz(t)} Duellen fertig und richtig, {zelle['falsch_fertig']} fertig und falsch, {n_unfertig} unfertig."
    if anteil >= C.V10B_TRAEGT:
        return "success", f"**{name} trägt hier** (Regel: mindestens {prozent(C.V10B_TRAEGT)} der Läufe fertig und richtig): {detail}{zusatz}"
    return "warning", f"**{name} trägt in diesem Horizont nicht** (Regel: mindestens {prozent(C.V10B_TRAEGT)} der Läufe fertig und richtig): {detail}{zusatz}"


def verdict_vergleich(sw, t):
    """Regret der Verfahren gegeneinander: Faktor gegen Zufall und Interleaved Filter 2 gegen Duell-UCB (gleichauf, wenn der Abstand höchstens das Zweifache seines Standardfehlers ist)."""
    if sw[A.ZUFALL]["stark"] is None:
        return "info", "Ohne Station, die jede andere schlägt, gibt es keinen Regret der Quelle, den man vergleichen könnte."
    zufall, if2, ucb = (wert(sw[v], t) for v in (A.ZUFALL, A.IF2, A.DUELL_UCB))
    if if2 <= 0 or ucb <= 0:
        return "info", "Ein Verfahren hat Regret 0; ein Faktor ist dann nicht sinnvoll."
    se = math.hypot(wert(sw[A.IF2], t, "stark_se"), wert(sw[A.DUELL_UCB], t, "stark_se"))
    if abs(if2 - ucb) <= 2 * se:
        wie = f"Interleaved Filter 2 ({ganz(if2)}) und Duell-UCB ({ganz(ucb)}) sind hier gleichauf (Abstand höchstens das Zweifache des Standardfehlers)."
    elif if2 < ucb:
        wie = f"Interleaved Filter 2 liegt vor dem Duell-UCB: {ganz(if2)} gegen {ganz(ucb)}."
    else:
        wie = f"Das Duell-UCB liegt vor dem Interleaved Filter 2: {ganz(ucb)} gegen {ganz(if2)}."
    kleiner = zufall / min(if2, ucb)
    return "info", f"Zufallspaare kosten {ganz(zufall)} Regret, das bessere von Interleaved Filter 2 und Duell-UCB {ganz(min(if2, ucb))} (Faktor {zahl(kleiner, 1)}). {wie}"


def verdict_v10a(tabelle, verfahren):
    s = steigung_k(tabelle, verfahren)
    return stufe_v10a(s), s

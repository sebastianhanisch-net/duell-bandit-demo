"""Verdikte (reine Funktionen): jeder Zweig mit handgesetzten Werten, damit Schwellen und jede Zahl im Text stimmen."""

import numpy as np
import pytest

import dub_algorithms as A
import dub_constants as C
import dub_evaluation as ev
import dub_vehicle as V


def _lauf(instanz=V.BT, verfahren=A.IF2, t=1000, stark=100.0, kandidat=0, t_erkundung=400, fertig=True):
    s = ev.Settings(instanz, 4, 0.5, verfahren, t, 1)
    p = V.matrix(instanz, 4, 0.5)
    b = V.condorcet(p)
    k = len(p)
    zaehler = np.zeros((2, k), dtype=np.int64)
    zaehler[1, 0] = 2 * t
    punkte = np.array([(9 * t) // 10, t])
    extra = {"kandidat": kandidat, "t_erkundung": t_erkundung, "fertig": fertig, "verlauf": [(1, kandidat)]} if verfahren in (A.IF1, A.IF2) else {}
    return ev.Lauf(s, p, b, punkte, zaehler, np.zeros((k, k), dtype=np.int64), None if b is None else np.array([0.0, stark]), np.array([0.0, 5.0]), **extra)


def test_filter_richtig_falsch_unfertig():
    art, text = ev.verdict_lauf(_lauf(stark=123.45, kandidat=0, t_erkundung=1600, t=2000))
    assert art == "success" and "1 600 Duellen" in text and "Station A" in text and "123,5" in text
    art, text = ev.verdict_lauf(_lauf(stark=250.0, kandidat=2))
    assert art == "error" and "Station C" in text and "Station A" in text and "250,0" in text
    art, text = ev.verdict_lauf(_lauf(stark=30.0, kandidat=1, fertig=False))
    assert art == "warning" and "noch nicht fertig" in text and "Station B" in text and "30,0" in text


def test_ohne_gewinner_nie_ein_erfolg_und_kein_regret():
    for verfahren in A.VERFAHREN:
        for fertig in (True, False):
            art, text = ev.verdict_lauf(_lauf(V.SSP, verfahren, fertig=fertig))
            assert art in ("info", "warning") and "Regret" in text and "nicht definiert" in text, (verfahren, fertig)
    art, text = ev.verdict_lauf(_lauf(V.ZYKLUS5, A.IF2, kandidat=3, t_erkundung=2500))
    assert art == "warning" and "Station D" in text and "2 500" in text and "keine richtige Antwort" in text


def test_duell_ucb_und_zufall_als_information():
    art, text = ev.verdict_lauf(_lauf(verfahren=A.DUELL_UCB, stark=77.0))
    assert art == "info" and "100,0 %" in text and "77,0" in text
    art, text = ev.verdict_lauf(_lauf(verfahren=A.ZUFALL, stark=88.0, t=1000))
    assert art == "info" and "88,0" in text and ev.zahl(ev.zufall_exakt(V.bradley_terry(4, 0.5))[0] * 1000, 1) in text


def _zelle(anteil, fertig=1.0, falsch=0):
    return {"richtig_fertig": anteil, "fertig": fertig, "falsch_fertig": falsch}


def test_v10b_schwelle_bei_95_prozent():
    art, text = ev.verdict_filter(_zelle(0.95), 2, 10000, 100)
    assert art == "success" and "95 von 100" in text and "10 000" in text and "außerhalb" not in text
    art, text = ev.verdict_filter(_zelle(0.94, 0.94), 1, 10000, 100)
    assert art == "warning" and "94 von 100" in text and "6 unfertig" in text and "Interleaved Filter 1" in text
    assert "außerhalb der Annahmen" in ev.verdict_filter(_zelle(1.0), 2, 10000, 30, True)[1]


def _sweep(if2, ucb, se=1.0, zufall=1000.0):
    def z(w):
        return {"punkte": [10], "stark": [w], "stark_se": [se]}
    return {A.IF1: z(if2), A.IF2: z(if2), A.DUELL_UCB: z(ucb), A.ZUFALL: z(zufall)}


def test_vergleich_gleichauf_und_vorn():
    art, text = ev.verdict_vergleich(_sweep(100.0, 102.0, se=1.0), 10)
    assert art == "info" and "gleichauf" in text and "10,0" in text
    art, text = ev.verdict_vergleich(_sweep(100.0, 200.0), 10)
    assert "Interleaved Filter 2 liegt vor" in text and "100 gegen 200" in text
    art, text = ev.verdict_vergleich(_sweep(300.0, 200.0), 10)
    assert "Das Duell-UCB liegt vor" in text and "200 gegen 300" in text


def test_vergleich_bei_regret_null_und_ohne_gewinner():
    art, text = ev.verdict_vergleich(_sweep(0.0, 5.0), 10)
    assert art == "info" and "Regret 0" in text and "nicht sinnvoll" in text
    sw = _sweep(1.0, 2.0)
    sw[A.ZUFALL]["stark"] = None
    art, text = ev.verdict_vergleich(sw, 10)
    assert art == "info" and "keinen Regret" in text


def test_v10a_stufen_und_grenzen():
    lo, hi = C.V10A_PROPORTIONAL
    assert ev.stufe_v10a(lo) == ev.stufe_v10a(1.0) == ev.stufe_v10a(hi) == "etwa proportional zu K"
    assert ev.stufe_v10a(hi + 0.01) == "stärker als proportional"
    assert ev.stufe_v10a(lo - 0.01) == "schwächer als proportional"


def test_gemessene_steigungen_liegen_nicht_auf_der_schneide():
    """Die Verdikte zur Armzahl sollen nicht an der letzten Stelle hängen: Abstand mindestens 0,1 zu jeder Grenze."""
    tab = ev.lade_tabelle()
    for verfahren in ("IF1", "IF2", "UCB"):
        s = ev.steigung_k(tab, verfahren)
        assert min(abs(s - g) for g in C.V10A_PROPORTIONAL) > 0.1, (verfahren, s)


def test_zahlenformat():
    assert ev.zahl(1234.5678) == "1 234,57" and ev.zahl(-3.0, 1) == "−3,0" and ev.ganz(50000) == "50 000" and ev.prozent(0.956, 1) == "95,6 %"

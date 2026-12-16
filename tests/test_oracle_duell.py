"""Orakel (DEMO-PLAYBOOK §12): die schnellen Kerne gegen geradeaus geschriebene Referenzen mit denselben Zufallszahlen, und die Zufallspaare gegen die exakte Formel.

Die Referenzen folgen den Formeln Zeile für Zeile (volle Matrix der Obergrenzen je Schritt, Bedingungen mit Gleitkomma-Breiten wie im Text der Quelle) und
müssen dieselben Zähler liefern, Ganzzahl für Ganzzahl."""

import math

import numpy as np
import pytest

import dub_algorithms as A
import dub_rng as R
import dub_vehicle as V

SEED = 4711


def _u(seed, strom, lauf, t):
    return float(R.uniform(seed, R.key(strom, lauf) + t))


def _referenz_ducb(p, t_max, seed, lauf, selbstduell, mischen):
    k = len(p)
    ordnung = R.permutation(seed, lauf, k) if mischen else np.arange(k)
    pl = p[np.ix_(ordnung, ordnung)]
    siege = [[0] * k for _ in range(k)]
    n = [[0] * k for _ in range(k)]
    zaehler = [0] * k
    for t in range(1, t_max + 1):
        u = [[0.5 if i == j else 1.0 if n[i][j] == 0 else min(1.0, siege[i][j] / n[i][j] + math.sqrt(math.log(t) / n[i][j])) for j in range(k)] for i in range(k)]
        kand = [i for i in range(k) if all(u[i][j] >= 0.5 for j in range(k))] or list(range(k))
        c = kand[int(_u(seed, R.KANDIDAT, lauf, t - 1) * len(kand))]
        hoechst = max(u[j][c] for j in range(k) if j != c)
        gleich = [j for j in range(k) if j != c and u[j][c] >= hoechst - A.TOLERANZ]
        d = gleich[int(_u(seed, R.HERAUSFORDERER, lauf, t - 1) * len(gleich))]
        if selbstduell and u[d][c] < 0.5:
            d = c
        sieg = _u(seed, R.SIEG, lauf, t - 1) < pl[c][d]
        zaehler[c] += 1
        zaehler[d] += 1
        if c != d:
            siege[c][d] += int(sieg)
            siege[d][c] += int(not sieg)
            n[c][d] += 1
            n[d][c] += 1
    orig = np.zeros(k, dtype=np.int64)
    orig[ordnung] = zaehler
    return orig


@pytest.mark.parametrize("selbstduell", [True, False])
@pytest.mark.parametrize("instanz,k", [(V.BT, 5), (V.BT, 8), (V.CW_ZYKLUS, 5), (V.SSP, 3), (V.ZYKLUS5, 5)])
def test_duell_ucb_gegen_die_geradeaus_geschriebene_fassung(instanz, k, selbstduell):
    p = V.matrix(instanz, k, 0.5)
    t = 600
    schnell = A.duell_ucb(p, t, SEED, np.arange(3), selbstduell=selbstduell)
    for lauf in range(3):
        assert np.array_equal(schnell["zaehler"][lauf, -1], _referenz_ducb(p, t, SEED, lauf, selbstduell, True)), lauf


def _referenz_if(p, version, t_max, seed, lauf):
    """Zeile für Zeile nach Algorithmus 2 und 3 der COLT-Fassung, Intervalle als Gleitkommazahlen."""
    k = len(p)
    ordnung = R.permutation(seed, lauf, k)
    pl = p[np.ix_(ordnung, ordnung)]
    delta = 1.0 / (t_max * k * k)
    breite = lambda n: math.sqrt(math.log(1.0 / delta) / n)
    bhat = int(_u(seed, R.START, lauf, 0) * k)
    w = [j for j in range(k) if j != bhat]
    wins = {j: 0 for j in w}
    cnt = {j: 0 for j in w}
    zaehler = [0] * k
    t = 0
    while w and t < t_max:
        for b in w:
            if t >= t_max:
                break
            wins[b] += _u(seed, R.SIEG, lauf, t) < pl[bhat][b]
            cnt[b] += 1
            zaehler[bhat] += 1
            zaehler[b] += 1
            t += 1
        if t >= t_max:
            break
        w = [b for b in w if not (wins[b] / cnt[b] > 0.5 and wins[b] / cnt[b] - breite(cnt[b]) > 0.5)]
        nb = next((b for b in w if wins[b] / cnt[b] < 0.5 and wins[b] / cnt[b] + breite(cnt[b]) < 0.5), None)
        if nb is not None:
            if version == 2:
                w = [b for b in w if not wins[b] / cnt[b] > 0.5]
            bhat = nb
            w = [b for b in w if b != nb]
            wins = {j: 0 for j in w}
            cnt = {j: 0 for j in w}
    fertig = not w
    zaehler[bhat] += 2 * (t_max - t)
    orig = np.zeros(k, dtype=np.int64)
    orig[ordnung] = zaehler
    return orig, int(ordnung[bhat]), t, fertig


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("instanz,k,abstand", [(V.BT, 6, 0.5), (V.BT, 8, 0.2), (V.CW_ZYKLUS, 5, 0.5), (V.ZYKLUS5, 5, 0.5)])
def test_interleaved_filter_gegen_die_geradeaus_geschriebene_fassung(version, instanz, k, abstand):
    p = V.matrix(instanz, k, abstand)
    for lauf in range(4):
        o = A.interleaved_filter(p, version, 3000, SEED, lauf)
        z, bhat, that, fertig = _referenz_if(p, version, 3000, SEED, lauf)
        assert np.array_equal(o["zaehler"][-1], z) and (o["kandidat"], o["t_erkundung"], o["fertig"]) == (bhat, that, fertig), lauf


def test_zufallspaare_regret_je_runde_gleich_der_exakten_formel():
    for k in (4, 6, 16):
        p = V.bradley_terry(k, 0.5)
        e = p[0] - 0.5
        werte = [A.zufallspaare(p, 20000, SEED, lauf)["zaehler"][-1] @ e / 20000 for lauf in range(20)]
        assert np.mean(werte) == pytest.approx(2 * e.mean(), abs=4 * np.std(werte, ddof=1) / math.sqrt(20))


def test_der_erste_pruefpunkt_der_zufallspaare_hat_zwei_plaetze():
    o = A.zufallspaare(V.bradley_terry(4, 0.5), 100, SEED)
    assert o["punkte"][0] == 1 and o["zaehler"][0].sum() == 2 and o["zaehler"][-1].sum() == 200 and o["paare"].sum() == 100


@pytest.mark.parametrize("instanz,k,abstand", [(V.BT, 6, 0.5), (V.BT, 16, 0.1), (V.SSP, 3, 0.5), (V.ZYKLUS5, 5, 0.5)])
@pytest.mark.parametrize("selbstduell,gleichstand,mischen", [(True, "zufall", True), (False, "zufall", True), (True, "index", False)])
def test_der_schlanke_kern_fuer_einen_lauf_zaehlt_wie_der_vektorisierte(instanz, k, abstand, selbstduell, gleichstand, mischen):
    p = V.matrix(instanz, k, abstand)
    punkte = np.array([1, 10, 500, 2500])
    viele = A.duell_ucb(p, 2500, 7, (4, 9), punkte, selbstduell, gleichstand, mischen, paare=True)
    for spur, lauf in enumerate((4, 9)):
        einzeln = A.duell_ucb(p, 2500, 7, (lauf,), punkte, selbstduell, gleichstand, mischen, paare=True)
        assert np.array_equal(einzeln["zaehler"][0], viele["zaehler"][spur])
        assert np.array_equal(einzeln["paare"][0], viele["paare"][spur])

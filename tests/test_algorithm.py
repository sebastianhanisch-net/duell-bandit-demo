"""Die Kerne gegen Handrechnungen (Brüche) und die Zufallsquelle gegen die Skalar-Fassung von SplitMix64."""

import math
from fractions import Fraction

import numpy as np
import pytest

import dub_algorithms as A
import dub_rng as R
import dub_vehicle as V


def _skalar(state):
    """SplitMix64 nach dem Standard, ohne numpy."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


@pytest.mark.parametrize("seed", [0, 12345, 20261217, 2**63 + 5])
def test_vektorisierte_splitmix_gleich_der_skalaren(seed):
    state, ref = seed, []
    for _ in range(6):
        state, o = _skalar(state)
        ref.append(o)
    assert [int(x) for x in R.splitmix_u64(seed, np.arange(6))] == ref
    assert [float(x) for x in R.uniform(seed, np.arange(6))] == [((x >> 11) + 0.5) / 2**53 for x in ref]


def test_schluessel_trennt_stroeme_laeufe_und_arme():
    keys = {int(R.key(s, l, a)) for s in range(7) for l in (0, 1, 999) for a in (0, 1, 255)}
    assert len(keys) == 7 * 3 * 3
    assert int(R.key(1, 0)) - int(R.key(0, 0)) == 1 << 60                     # Platz für 2^32 Nummern je Arm, Lauf und Strom


def test_permutation_enthaelt_jeden_arm_einmal_und_haengt_am_lauf():
    a, b = R.permutation(7, 0, 8), R.permutation(7, 1, 8)
    assert sorted(a) == list(range(8)) == sorted(b) and list(a) != list(b)
    assert list(a) == list(R.permutation(7, 0, 8))


# --- Mini-Instanz: K = 2, Station 0 gewinnt jedes Duell, T = 100 --------------------------------------------------------------------------------

def test_handrechnung_breite_und_schwelle():
    l = math.log(100 * 2 * 2)                                                # delta = 1 / (T K^2) = 1/400
    assert l == pytest.approx(math.log(400))
    c = lambda n: math.sqrt(l / n)
    assert round(c(23), 4) == 0.5104 and round(c(24), 4) == 0.4996           # c_t < 1/2 erst bei t = 24
    assert Fraction(24) > 4 * Fraction(l) > Fraction(23)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("seed", range(8))
def test_mini_instanz_24_duelle_regret_12_bei_beiden_startkandidaten(mini, version, seed):
    o = A.interleaved_filter(mini, version, 100, seed)
    assert (o["t_erkundung"], o["fertig"], o["kandidat"]) == (24, True, 0)
    assert o["zaehler"][-1].tolist() == [24 + 2 * 76, 24]                     # 24 Duelle {0, 1}, danach 76-mal (0, 0)
    assert Fraction(int(o["zaehler"][-1][1]), 2) == Fraction(12)              # Regret 12 (eps = 1/2 je Platz von Station 1)
    assert o["paare"].tolist() == [[76, 24], [0, 0]]


def test_mini_instanz_beide_startkandidaten_kommen_vor(mini):
    starts = {A.interleaved_filter(mini, 1, 100, seed)["verlauf"][0][1] for seed in range(20)}
    assert starts == {0, 1}


def test_mini_instanz_der_kandidat_wechselt_bei_falschem_start(mini):
    for seed in range(20):
        o = A.interleaved_filter(mini, 1, 100, seed)
        if o["verlauf"][0][1] == 1:
            assert o["verlauf"] == [(1, 1), (25, 0)]                          # Station 0 schlägt den Kandidaten sicher nach 24 Duellen
            break
    else:
        pytest.fail("kein Start bei Station 1")


def test_regret_zaehlung_stimmt_mit_einer_summe_ueber_die_paare(mini):
    p = V.bradley_terry(5, 0.5)
    o = A.interleaved_filter(p, 2, 4000, 3)
    paare = o["paare"]
    e = p[0] - 0.5
    summe = sum(paare[i, j] * (e[i] + e[j]) for i in range(5) for j in range(i, 5))
    assert float(o["zaehler"][-1] @ e) == pytest.approx(summe)
    assert paare.sum() == 4000 and o["zaehler"][-1].sum() == 8000


def test_pruefpunkte_enthalten_ende_und_neunzig_prozent():
    for t in (1000, 7000, 50000):
        p = A.pruefpunkte(t)
        assert p[0] == 1 and p[-1] == t and (9 * t) // 10 in p and list(p) == sorted(set(p))


def test_zaehler_an_pruefpunkten_sind_praefixe_eines_laufs():
    """Das Duell-UCB hängt nicht vom Horizont ab: ein kürzerer Lauf ist das Anfangsstück des längeren."""
    p = V.bradley_terry(6, 0.5)
    lang = A.duell_ucb(p, 3000, 5, (0, 1), np.array([500, 1000, 3000]))
    kurz = A.duell_ucb(p, 1000, 5, (0, 1), np.array([500, 1000]))
    assert np.array_equal(lang["zaehler"][:, :2], kurz["zaehler"])


def test_duell_ucb_zaehlt_zwei_plaetze_je_runde_und_die_paare():
    p = V.bradley_terry(4, 0.5)
    o = A.duell_ucb(p, 800, 9, (0, 1, 2), paare=True)
    assert np.array_equal(o["zaehler"][:, -1].sum(axis=1), np.full(3, 1600))
    assert np.array_equal(o["paare"].sum(axis=(1, 2)), np.full(3, 800))
    assert not np.tril(o["paare"].sum(axis=0), -1).any()                      # ungeordnete Paare im oberen Dreieck


def test_gleichstand_index_nimmt_in_der_ersten_runde_station_0_und_1():
    p = V.bradley_terry(5, 0.5)
    o = A.duell_ucb(p, 1, 1, (0,), np.array([1]), gleichstand="index", mischen=False)
    assert o["zaehler"][0, 0].tolist() == [1, 1, 0, 0, 0]

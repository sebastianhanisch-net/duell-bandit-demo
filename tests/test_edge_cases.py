"""Randfälle (DEMO-PLAYBOOK §1d): die Ecken des Reglerraums und kleine, degenerierte Eingaben."""

import itertools

import numpy as np
import pytest

import dub_algorithms as A
import dub_constants as C
import dub_evaluation as ev
import dub_vehicle as V


@pytest.mark.parametrize("k,abstand", list(itertools.product((C.K_MIN, C.K_MAX), (C.ABSTAND_MIN, C.ABSTAND_MAX))))
@pytest.mark.parametrize("verfahren", A.VERFAHREN)
def test_jede_ecke_bei_kurzem_horizont(k, abstand, verfahren):
    lauf = ev.laufe(ev.Settings(V.BT, k, abstand, verfahren, C.T_MIN, 0))
    assert lauf.zaehler[-1].sum() == 2 * C.T_MIN and lauf.paare.sum() == C.T_MIN and np.isfinite(lauf.stark[-1]) and lauf.stark[-1] >= 0


def test_zwei_stationen_und_ein_duell():
    p = V.bradley_terry(2, 0.5)
    for version in (1, 2):
        o = A.interleaved_filter(p, version, 1, 3)
        assert o["t_erkundung"] == 1 and not o["fertig"] and o["zaehler"][-1].sum() == 2
    assert A.duell_ucb(p, 1, 3)["zaehler"][0, -1].sum() == 2
    assert A.zufallspaare(p, 1, 3)["zaehler"][-1].sum() == 2


def test_horizont_so_klein_dass_die_erkundung_nicht_fertig_wird():
    o = A.interleaved_filter(V.bradley_terry(16, 0.1), 2, C.T_MIN, 1)
    assert not o["fertig"] and o["t_erkundung"] == C.T_MIN


def test_ein_lauf_in_der_messzelle_hat_standardfehler_null():
    z = ev.zelle_if(V.bradley_terry(4, 0.5), 2, 2000, 1)
    assert z["stark_se"][-1] == 0.0 and z["fertig"] in (0.0, 1.0)


def test_mittel_se_und_zufall_exakt():
    assert ev.mittel_se([1.0]) == (1.0, 0.0)
    m, se = ev.mittel_se([1.0, 3.0])
    assert m == 2.0 and se == pytest.approx(1.0)
    stark, rmax = ev.zufall_exakt(V.bradley_terry(2, 0.5))
    assert stark == pytest.approx(rmax) == pytest.approx(V.bradley_terry(2, 0.5)[0, 1] - 0.5)


def test_grosse_seeds_und_sehr_kleine_instanzen_laufen_durch():
    for seed in (0, C.SEED_MAX, C.SWEEP_SEED):
        for inst in V.INSTANZEN:
            for verfahren in A.VERFAHREN:
                lauf = ev.laufe(ev.Settings(inst, 4, 0.5, verfahren, C.T_MIN, seed))
                assert np.isfinite(lauf.rmax[-1])
                grenzen, anteile = ev.zeitfaecher(lauf)
                assert np.allclose(anteile.sum(axis=0), 1.0)

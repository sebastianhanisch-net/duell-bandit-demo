"""Eigenschaften, die unabhängig von Zahlen gelten müssen: Annahmen der Quelle, Zyklen, Zählungen, Verhalten ohne Gewinner."""

import numpy as np
import pytest

import dub_algorithms as A
import dub_evaluation as ev
import dub_vehicle as V


@pytest.mark.parametrize("k,abstand", [(4, 0.5), (6, 0.1), (8, 1.0), (16, 0.5)])
def test_bradley_terry_erfuellt_die_annahmen_ueber_alle_tripel(k, abstand):
    p = V.bradley_terry(k, abstand)
    assert np.allclose(p + p.T, 1.0) and np.allclose(np.diag(p), 0.5)
    assert V.condorcet(p) == 0 and V.annahmen_erfuellt(p) == (True, True)


def test_bradley_terry_gegen_die_quotientenform_der_quelle():
    """P(b_i > b_j) = mu_i / (mu_i + mu_j) mit mu = exp(s)."""
    p = V.bradley_terry(6, 0.3)
    mu = np.exp(-0.3 * np.arange(6))
    assert np.allclose(p, mu[:, None] / (mu[:, None] + mu[None, :]))


def test_zyklen_haben_keine_rangfolge():
    assert V.condorcet(V.schere_stein_papier()) is None and V.condorcet(V.zyklus_fuenf()) is None
    assert V.condorcet(V.gewinner_mit_viererzyklus()) == 0
    for p in (V.schere_stein_papier(), V.zyklus_fuenf(), V.gewinner_mit_viererzyklus()):
        assert V.annahmen_erfuellt(p) == (False, False)


def test_jede_welt_ist_eine_praeferenzmatrix():
    for i in V.INSTANZEN:
        p = V.matrix(i, 6, 0.5)
        assert np.allclose(p + p.T, 1.0) and np.all((p > 0) & (p < 1))


def test_bei_regulaeren_zyklen_haben_zufallspaare_r_max_null():
    for p in (V.schere_stein_papier(), V.zyklus_fuenf()):
        stark, rmax = ev.zufall_exakt(p)
        assert stark is None and abs(rmax) < 1e-15


def test_r_max_ist_bei_bradley_terry_der_starke_regret():
    p = V.bradley_terry(7, 0.4)
    z = A.zufallspaare(p, 5000, 3)["zaehler"]
    assert np.allclose(ev.regret_max(z, p), ev.regret_stark(z, p, 0))


@pytest.mark.parametrize("version", [1, 2])
def test_nach_dem_ende_nur_der_kandidat_gegen_sich_selbst(version):
    p = V.bradley_terry(6, 0.5)
    o = A.interleaved_filter(p, version, 20000, 11, 2, np.arange(1, 20001))
    assert o["fertig"]
    nach = o["zaehler"][o["t_erkundung"]:] - o["zaehler"][o["t_erkundung"] - 1:-1]
    k = o["kandidat"]
    assert np.all(nach[:, k] == 2) and np.all(nach.sum(axis=1) == 2)


@pytest.mark.parametrize("instanz", [V.BT, V.SSP, V.ZYKLUS5])
def test_der_filter_hat_am_ende_einen_einzigen_kandidaten(instanz):
    """Auch ohne Gewinner endet er bei einer Station (das ist der Befund, keine richtige Antwort)."""
    p = V.matrix(instanz, 5, 0.5)
    for r in range(10):
        o = A.interleaved_filter(p, 2, 50000, 5, r)
        assert o["fertig"]


def test_wenn_der_filter_fertig_ist_waechst_der_regret_des_gewinners_nicht_mehr():
    p = V.bradley_terry(6, 0.5)
    z = ev.zelle_if(p, 2, 20000, 20)
    assert z["fertig"] == 1 and z["falsch_fertig"] == 0
    assert ev.wert(z, 18000) == ev.wert(z, 20000)


def test_duell_ucb_ohne_selbstduell_spielt_nie_eine_station_gegen_sich_selbst():
    p = V.bradley_terry(4, 0.5)
    o = A.duell_ucb(p, 3000, 2, (0, 1), selbstduell=False, paare=True)
    assert not np.trace(o["paare"], axis1=1, axis2=2).any()


def test_duell_ucb_ohne_selbstduell_hat_linearen_regret():
    """Gegenbeispiel zur Lehre: mindestens eps_12 je Runde, weil immer eine zweite Station dabei ist."""
    p = V.bradley_terry(4, 0.5)
    z = ev.zelle_ucb(p, 20000, 20, selbstduell=False, punkte=(10000, 20000))
    zuwachs = ev.wert(z, 20000) - ev.wert(z, 10000)
    assert zuwachs >= 10000 * (p[0, 1] - 0.5) - 1e-6
    mit = ev.zelle_ucb(p, 20000, 20, punkte=(10000, 20000))
    assert ev.wert(mit, 20000) - ev.wert(mit, 10000) < 0.2 * zuwachs


def test_zufallspaare_haben_in_jeder_welt_mehr_regret_als_der_filter():
    for k in (4, 8):
        sw = ev.sweep(V.BT, k, 0.5, 10000, 10)
        assert ev.wert(sw[A.ZUFALL], 10000) > 3 * max(ev.wert(sw[A.IF1], 10000), ev.wert(sw[A.IF2], 10000))


def test_zeitfaecher_anteile_je_fach_summieren_zu_eins():
    s = ev.Settings(0, 6, 0.5, A.DUELL_UCB, 3000, 4)
    lauf = ev.laufe(s)
    grenzen, anteile = ev.zeitfaecher(lauf)
    assert grenzen[0] == 0 and grenzen[-1] == 3000 and anteile.shape == (6, len(grenzen) - 1)
    assert np.allclose(anteile.sum(axis=0), 1.0)

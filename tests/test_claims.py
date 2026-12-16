"""Jede Zahl der README und der App-Texte (DEMO-PLAYBOOK §4).

Die Zahlen stehen in der vorgerechneten Tabelle dub_tabelle.json (Skript tools/dub_tabellen.py, lange Horizonte, 100 bzw. 200 Läufe). Die Tests lesen sie von dort und rechnen Stichproben
über dieselben Funktionen nach: ganze Zellen des Interleaved Filters (billig) exakt, das Duell-UCB am Prüfpunkt T = 10 000 (ein kürzerer Lauf ist das Anfangsstück des längeren)."""

import math

import numpy as np
import pytest

import dub_constants as C
import dub_evaluation as ev
import dub_vehicle as V

T = C.TABELLE_T


@pytest.fixture(scope="module")
def tab():
    return ev.lade_tabelle()


def w(tab, name, t=T, masse="stark"):
    return round(ev.wert(tab[name], t, masse))


# --- Die Tabelle passt zum Code (Stichproben) -------------------------------------------------------------------------------------------------

def test_die_tabelle_enthaelt_genau_die_auftraege(tab):
    assert set(tab) == set(ev.tabellen_auftraege())


@pytest.mark.parametrize("name", ["bt_4_0.5/IF1", "bt_4_0.5/IF2", "bt_6_0.5/IF2", "bt_6_0.2/IF2", "cw/IF2", "ssp/IF2", "lage/vorn/16/IF2", "lage/hinten/16/IF2", "horizont/100000/IF2",
                                  "horizont/1000000/IF1", "bt_16_1.0/IF2", "bt_4_1.0/IF1"])
def test_stichprobe_interleaved_filter_nachgerechnet(tab, name):
    neu = ev.rechne_auftrag(ev.tabellen_auftraege()[name])
    alt = tab[name]
    for feld in ("punkte", "kandidat_am_ende", "fertig", "richtig_fertig"):
        assert neu[feld] == alt[feld], feld
    for masse in ("stark", "rmax", "stark_se", "rmax_se"):
        if alt[masse] is None:
            assert neu[masse] is None
        else:
            assert neu[masse] == pytest.approx(alt[masse], rel=1e-9), masse
    assert neu["erkundung_mittel"] == pytest.approx(alt["erkundung_mittel"])


@pytest.mark.parametrize("name", ["bt_4_0.5/UCB", "ssp/UCB", "ohne_selbstduell/4", "lage/hinten/16/UCB_index"])
def test_stichprobe_duell_ucb_am_pruefpunkt_10000_nachgerechnet(tab, name):
    art, spec, selbstduell, gleichstand, mischen, umgekehrt, laeufe = ev.tabellen_auftraege()[name]
    p = V.matrix(*spec)
    if umgekehrt:
        p = p[::-1, ::-1]
    neu = ev.zelle_ucb(p, 10000, laeufe, punkte=(1000, 10000), selbstduell=selbstduell, gleichstand=gleichstand, mischen=mischen)
    for t in (1000, 10000):
        for masse in ("stark", "rmax"):
            if tab[name][masse] is not None:
                assert ev.wert(neu, t, masse) == pytest.approx(ev.wert(tab[name], t, masse), rel=1e-9), (t, masse)


# --- Kernbefund: der Filter findet den Besten -------------------------------------------------------------------------------------------------

def test_interleaved_filter_findet_in_allen_laeufen_den_besten_bei_abstand_05(tab):
    for k in C.ARMZAHLEN:
        for v in ("IF1", "IF2"):
            z = tab[f"bt_{k}_0.5/{v}"]
            assert z["richtig_fertig"] == 1.0 and z["falsch_fertig"] == 0
    assert [round(tab[f"bt_{k}_0.5/IF2"]["erkundung_mittel"]) for k in C.ARMZAHLEN] == [1626, 1911, 2296, 3227]
    assert [w(tab, f"bt_{k}_0.5/IF2") for k in C.ARMZAHLEN] == [368, 537, 735, 1476]
    assert [w(tab, f"bt_{k}_0.5/IF1") for k in C.ARMZAHLEN] == [388, 575, 789, 1630]


def test_zufallspaare_kosten_das_27_bis_46_fache(tab):
    zufall = [ev.zufall_exakt(V.bradley_terry(k, 0.5))[0] * T for k in C.ARMZAHLEN]
    assert [round(z) for z in zufall] == [16777, 24601, 29991, 39713]
    faktor = [z / ev.wert(tab[f"bt_{k}_0.5/IF2"], T) for z, k in zip(zufall, C.ARMZAHLEN)]
    assert [round(f) for f in faktor] == [46, 46, 41, 27]


def test_armzahl_steigungen_und_stufen(tab):
    assert [round(ev.steigung_k(tab, v), 2) for v in ("IF1", "IF2", "UCB")] == [1.04, 1.01, 1.84]
    assert [ev.verdict_v10a(tab, v)[0] for v in ("IF1", "IF2", "UCB")] == ["etwa proportional zu K", "etwa proportional zu K", "stärker als proportional"]
    assert [w(tab, f"bt_{k}_0.5/UCB") for k in C.ARMZAHLEN] == [266, 507, 853, 3337]
    assert w(tab, "bt_16_0.5/UCB", 10000) == 3112                              # wächst auch nach 10 000 Duellen noch


def test_duell_ucb_gegen_filter_je_armzahl(tab):
    assert [w(tab, f"bt_{k}_0.5/UCB") < w(tab, f"bt_{k}_0.5/IF2") for k in C.ARMZAHLEN] == [True, True, False, False]
    # bei K = 6 liegen die beiden innerhalb von zwei Standardfehlern (Verdikt „gleichauf“ bei dieser Zahl von Läufen)
    a, b = tab["bt_6_0.5/IF2"], tab["bt_6_0.5/UCB"]
    assert abs(ev.wert(a, T) - ev.wert(b, T)) <= 2 * math.hypot(ev.wert(a, T, "stark_se"), ev.wert(b, T, "stark_se"))


def test_abstand_reihe(tab):
    assert [w(tab, f"bt_6_{a}/IF2") for a in (0.5, 0.2, 0.1)] == [537, 1205, 2339]
    assert [w(tab, f"bt_6_{a}/IF1") for a in (0.5, 0.2, 0.1)] == [575, 1280, 2473]
    assert [w(tab, f"bt_6_{a}/UCB") for a in (0.5, 0.2, 0.1)] == [507, 986, 1955]
    assert [tab[f"bt_6_{a}/IF2"]["fertig"] for a in (0.5, 0.2, 0.1)] == [1.0, 1.0, 0.86] and tab["bt_6_0.1/IF1"]["fertig"] == 0.78
    assert tab["bt_6_0.1/IF2"]["falsch_fertig"] == 0
    eps = [V.bradley_terry(6, a)[0, 1] - 0.5 for a in (0.5, 0.2, 0.1)]
    assert [round(float(e), 4) for e in eps] == [0.1225, 0.0498, 0.025]
    steigung = ev.loglog_steigung([1 / e for e in eps], [ev.wert(tab[f"bt_6_{a}/IF2"], T) for a in (0.5, 0.2, 0.1)])
    assert round(steigung, 2) == 0.92                                         # Größenordnung: die dritte Zelle ist abgeschnitten
    assert [round(ev.zufall_exakt(V.bradley_terry(6, a))[0] * T) for a in (0.2, 0.1)] == [11920, 6173]


def test_viererzyklus_gemessen_ausserhalb_der_annahmen(tab):
    assert [w(tab, f"cw/{v}") for v in ("IF1", "IF2", "UCB")] == [559, 442, 668]
    assert all(tab[f"cw/{v}"]["richtig_fertig"] == 1.0 for v in ("IF1", "IF2"))
    assert round(ev.zufall_exakt(V.gewinner_mit_viererzyklus())[0] * T) == 8000


# --- Horizont ---------------------------------------------------------------------------------------------------------------------------------

def test_horizont_reihe_und_normierung(tab):
    for v, erwartet in (("IF1", [341, 507, 604, 692]), ("IF2", [329, 469, 566, 647])):
        assert [w(tab, f"horizont/{th}/{v}", th) for th in C.HORIZONTE] == erwartet
        eps = V.bradley_terry(6, 0.5)[0, 1] - 0.5
        norm = [ev.wert(tab[f"horizont/{th}/{v}"], th) / ((6 / eps) * math.log(th)) for th in C.HORIZONTE[1:]]
        assert 0.9 < min(norm) and max(norm) < 1.15
        for th in C.HORIZONTE[1:]:
            assert tab[f"horizont/{th}/{v}"]["richtig_fertig"] == 1.0


def test_bei_horizont_1000_ist_die_erkundung_meist_nicht_fertig(tab):
    for v in (1, 2):
        z = tab[f"horizont_viele/1000/IF{v}"]
        assert z["laeufe"] == 3000 and z["fertig"] < 0.15 and z["falsch_fertig"] == 0      # gemessen 6 % (IF1) und 8 % (IF2), kein exakter Anspruch


# --- Ohne Gewinner -----------------------------------------------------------------------------------------------------------------------------

def test_ohne_gewinner_legt_sich_der_filter_auf_eine_beliebige_station_fest(tab):
    for name, k in (("ssp", 3), ("zyk5", 5)):
        for v in ("IF1", "IF2"):
            z = tab[f"{name}/{v}"]
            assert z["fertig"] == 1.0 and z["am_ende_hauptstation"] == 1.0
            assert len(z["kandidat_am_ende"]) == k and min(z["kandidat_am_ende"]) > 0 and max(z["kandidat_am_ende"]) < 50       # jede Station kommt vor, keine dominiert
    assert [round(ev.wert(tab[f"{n}/IF2"], T, "rmax") / T, 2) for n in ("ssp", "zyk5")] == [0.19, 0.18]
    assert [round(ev.wert(tab[f"{n}/IF1"], T, "rmax") / T, 2) for n in ("ssp", "zyk5")] == [0.19, 0.17]
    assert [round(ev.wert(tab[f"{n}/UCB"], T, "rmax") / T, 4) for n in ("ssp", "zyk5")] == [0.0009, 0.0069]
    assert [round(tab[f"{n}/UCB"]["am_ende_hauptstation"], 2) for n in ("ssp", "zyk5")] == [0.34, 0.25]


def test_zufallspaare_liegen_im_erwartungswert_gegen_jede_station_bei_null():
    for inst in (V.SSP, V.ZYKLUS5):
        assert abs(ev.zufall_exakt(V.matrix(inst))[1]) < 1e-15


# --- Die zwei Lehren ---------------------------------------------------------------------------------------------------------------------------

def test_ohne_selbstduell_ist_der_regret_linear(tab):
    assert [w(tab, f"ohne_selbstduell/{k}", 10000) for k in (4, 6)] == [1365, 1551]
    assert [w(tab, f"ohne_selbstduell/{k}") for k in (4, 6)] == [6303, 6505]
    for k in (4, 6):
        eps12 = V.bradley_terry(k, 0.5)[0, 1] - 0.5
        zuwachs = ev.wert(tab[f"ohne_selbstduell/{k}"], T) - ev.wert(tab[f"ohne_selbstduell/{k}"], 10000)
        assert zuwachs / 40000 >= eps12 - 1e-9                                # je Runde mindestens eps_12


def test_kleinster_index_haengt_stark_an_der_stelle_des_gewinners(tab):
    vorn = [w(tab, f"lage/vorn/{k}/UCB_index") for k in C.ARMZAHLEN]
    hinten = [w(tab, f"lage/hinten/{k}/UCB_index") for k in C.ARMZAHLEN]
    assert vorn == [166, 217, 268, 449] and hinten == [308, 768, 1381, 4513]
    assert [round(ev.loglog_steigung(C.ARMZAHLEN, x), 2) for x in (vorn, hinten)] == [0.72, 1.92]
    z_vorn = [w(tab, f"lage/vorn/{k}/UCB") for k in C.ARMZAHLEN]
    z_hinten = [w(tab, f"lage/hinten/{k}/UCB") for k in C.ARMZAHLEN]
    assert z_vorn == [260, 504, 846, 3343] and z_hinten == [265, 514, 850, 3327]
    for k in C.ARMZAHLEN:                                                     # mit Zufallsbruch ist die Stelle ohne Belang (Abstand im Rauschen)
        a, b = tab[f"lage/vorn/{k}/UCB"], tab[f"lage/hinten/{k}/UCB"]
        assert abs(ev.wert(a, T) - ev.wert(b, T)) <= 3 * math.hypot(ev.wert(a, T, "stark_se"), ev.wert(b, T, "stark_se"))


def test_der_filter_haengt_leicht_an_der_reihenfolge(tab):
    assert (w(tab, "lage/vorn/16/IF2"), w(tab, "lage/hinten/16/IF2")) == (1332, 1627)
    for v, vorn, hinten in (("IF1", 1.00, 1.12), ("IF2", 0.97, 1.07)):
        for lage, erwartet in (("vorn", vorn), ("hinten", hinten)):
            s = ev.loglog_steigung(C.ARMZAHLEN, [ev.wert(tab[f"lage/{lage}/{k}/{v}"], T) for k in C.ARMZAHLEN])
            assert round(s, 2) == erwartet, (v, lage)
        for k in C.ARMZAHLEN:
            for lage in ("vorn", "hinten"):
                assert tab[f"lage/{lage}/{k}/{v}"]["richtig_fertig"] == 1.0


# --- App-Texte und Handrechnung ----------------------------------------------------------------------------------------------------------------

def test_siegwahrscheinlichkeiten_der_nachbarn_im_hilfetext():
    assert round(float(V.bradley_terry(2, 0.5)[0, 1]), 2) == 0.62 and round(float(V.bradley_terry(2, 0.1)[0, 1]), 3) == 0.525


def test_handrechnung_24_duelle_regret_12():
    assert math.ceil(4 * math.log(400)) == 24 and 24 * 0.5 == 12
    assert round(math.sqrt(math.log(400) / 23), 4) == 0.5104 and round(math.sqrt(math.log(400) / 24), 4) == 0.4996


def test_standardfall_der_app():
    lauf = ev.laufe(ev.Settings())
    assert lauf.fertig and lauf.kandidat == lauf.bstar == 0


def test_readme_nennt_die_zentralen_zahlen():
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    for zahl in ("368", "537", "1476", "1626", "3227", "3337", "2339", "6303", "6505", "1332", "1627", "4513", "449", "0,0009", "0,0069", "647", "469"):
        assert zahl in text.replace(" ", "").replace(" ", ""), zahl


def test_kein_fertiger_filterlauf_mit_gewinner_war_falsch(tab):
    for name, z in tab.items():
        if name.split("/")[-1] in ("IF1", "IF2") and not name.startswith(("ssp", "zyk5")):
            assert z["falsch_fertig"] == 0, name


def test_bei_horizont_1000_sind_etwa_6_bis_8_prozent_der_laeufe_fertig(tab):
    assert [round(100 * tab[f"horizont_viele/1000/IF{v}"]["fertig"]) for v in (1, 2)] == [6, 8]


# --- Nachträge aus der unabhängigen Aussagenprüfung ----------------------------------------------------------------------------------------------

def test_armzahl_urteil_gilt_nur_fuer_abstand_05_bei_10_waechst_der_filter_staerker(tab):
    assert [round(ev.steigung_k(tab, v, 1.0), 2) for v in ("IF1", "IF2")] == [1.37, 1.34]
    assert [ev.stufe_v10a(ev.steigung_k(tab, v, 1.0)) for v in ("IF1", "IF2")] == ["stärker als proportional"] * 2
    for k in C.ARMZAHLEN:
        for v in ("IF1", "IF2"):
            assert tab[f"bt_{k}_1.0/{v}"]["richtig_fertig"] == 1.0


def test_duell_ucb_waechst_nach_10000_duellen_bei_allen_k(tab):
    frueh = [w(tab, f"bt_{k}_0.5/UCB", 10000) for k in C.ARMZAHLEN]
    assert frueh == [230, 455, 783, 3112]
    assert all(w(tab, f"bt_{k}_0.5/UCB") > f for k, f in zip(C.ARMZAHLEN, frueh))


def test_kleinster_index_vorn_billiger_und_hinten_teurer_als_zufall(tab):
    for k in C.ARMZAHLEN:
        assert w(tab, f"lage/vorn/{k}/UCB_index") < w(tab, f"lage/vorn/{k}/UCB")
        assert w(tab, f"lage/hinten/{k}/UCB_index") > w(tab, f"lage/hinten/{k}/UCB")


def test_im_viererzyklus_stehen_die_gegenueberliegenden_paare_50_zu_50():
    p = V.gewinner_mit_viererzyklus()
    assert p[1, 3] == p[2, 4] == 0.5

"""Aussagen der Quelle, die an Messungen geprüft werden können: Yue, Broder, Kleinberg, Joachims, „The K-armed Dueling Bandits Problem“, COLT 2009 (Grundlage ist diese Fassung).

Die O-Schranken (Sätze 1, 2, 4) haben unbekannte Konstanten und werden nicht geprüft."""

import math

import numpy as np
import pytest

import dub_algorithms as A
import dub_vehicle as V


@pytest.mark.parametrize("k,abstand", [(4, 0.5), (8, 0.3), (16, 0.5)])
def test_abschnitt_3_1_bradley_terry_erfuellt_beide_annahmen(k, abstand):
    assert V.annahmen_erfuellt(V.bradley_terry(k, abstand)) == (True, True)


@pytest.mark.parametrize("version", [1, 2])
def test_lemma_3_und_6_falsche_entscheidung_hoechstens_selten(version):
    """Lemma 3 (IF1) und Lemma 6 (IF2): mit delta <= 1/(T K^2) macht der Filter mit Wahrscheinlichkeit höchstens 1/T einen Fehler. Bei T = 10 000 also höchstens
    etwa 0,01 % der Läufe; in 200 Läufen darf keiner fertig und falsch sein (Stichprobe, kein Beweis)."""
    p = V.bradley_terry(6, 0.5)
    falsch = 0
    for r in range(200):
        o = A.interleaved_filter(p, version, 10000, 31, r)
        falsch += o["fertig"] and o["kandidat"] != 0
    assert falsch == 0


def test_lemma_1_duelle_eines_vergleichs_hoechstens_4_log_tk2_durch_eps_quadrat():
    """Aus dem Beweis von Lemma 1: nach t = m log(T K^2) / eps^2 Duellen (m >= 4) ist c_t <= eps/2 und das Duell mit hoher Wahrscheinlichkeit entschieden.
    Bei zwei Stationen ist die ganze Erkundung ein einziger Vergleich; wir prüfen, dass er in 200 Läufen nie länger dauert."""
    p = V.bradley_terry(2, 0.5)
    eps = p[0, 1] - 0.5
    t_max = 10000
    schranke = math.ceil(4 * math.log(t_max * 4) / eps**2)
    assert schranke < t_max
    laengen = [A.interleaved_filter(p, 1, t_max, 17, r)["t_erkundung"] for r in range(200)]
    assert max(laengen) <= schranke
    assert np.mean(laengen) < schranke / 2

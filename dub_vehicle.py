"""Das Vehikel: K Ladestationen, ein Fahrer sagt nur, welche von zweien ihm besser gefällt.

Eine Präferenzmatrix P gibt an, mit welcher Wahrscheinlichkeit die erste Station eines Duells gewinnt: P[i, j] + P[j, i] = 1, P[i, i] = 1/2.
Der Vorteil ist eps[i, j] = P[i, j] - 1/2. Condorcet-Gewinner ist eine Station, die jede andere mit mehr als 1/2 schlägt."""

import numpy as np

BT, CW_ZYKLUS, SSP, ZYKLUS5 = 0, 1, 2, 3
INSTANZEN = (BT, CW_ZYKLUS, SSP, ZYKLUS5)
NAMEN = ("Bradley-Terry: klare Rangfolge", "Gewinner und Viererzyklus (5 Stationen)", "Schere-Stein-Papier (3 Stationen)", "Zyklus ohne Gewinner (5 Stationen)")
BUCHSTABEN = "ABCDEFGHIJKLMNOP"


def bradley_terry(k, abstand):
    """Bradley-Terry-Stärken s_i = -abstand * i: Station 0 ist die stärkste, Sieg mit 1 / (1 + exp(-(s_i - s_j)))."""
    s = -abstand * np.arange(k)
    return 1.0 / (1.0 + np.exp(-(s[:, None] - s[None, :])))


def gewinner_mit_viererzyklus():
    """Station 0 schlägt jede andere mit 0,6; die übrigen vier bilden einen Kreis (1 schlägt 2, 2 schlägt 3, 3 schlägt 4, 4 schlägt 1) mit 0,7."""
    p = np.full((5, 5), 0.5)
    for j in range(1, 5):
        p[0, j], p[j, 0] = 0.6, 0.4
    for i, j in ((1, 2), (2, 3), (3, 4), (4, 1)):
        p[i, j], p[j, i] = 0.7, 0.3
    return p


def schere_stein_papier():
    p = np.full((3, 3), 0.5)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p[i, j], p[j, i] = 0.6, 0.4
    return p


def zyklus_fuenf():
    """Regulärer Kreis: jede Station schlägt die beiden nächsten mit 0,6 und verliert gegen die beiden vorigen."""
    p = np.full((5, 5), 0.5)
    for i in range(5):
        for d in (1, 2):
            j = (i + d) % 5
            p[i, j], p[j, i] = 0.6, 0.4
    return p


def matrix(instanz, k=6, abstand=0.5):
    if instanz == BT:
        return bradley_terry(int(k), float(abstand))
    if instanz == CW_ZYKLUS:
        return gewinner_mit_viererzyklus()
    if instanz == SSP:
        return schere_stein_papier()
    if instanz == ZYKLUS5:
        return zyklus_fuenf()
    raise ValueError(f"unbekannte Instanz: {instanz}")


def condorcet(p):
    """Index des Condorcet-Gewinners oder None."""
    k = len(p)
    for i in range(k):
        if all(p[i, j] > 0.5 for j in range(k) if j != i):
            return i
    return None


def name(i):
    return f"Station {BUCHSTABEN[i]}"


def annahmen_erfuellt(p, toleranz=1e-12):
    """Starke stochastische Transitivität und stochastische Dreiecksungleichung (Yue et al., Abschn. 3.1) für die Rangfolge, in der jede Station die späteren schlägt.

    Liefert (transitiv, dreieck). Gibt es keine solche Totalordnung, sind beide False."""
    k = len(p)
    rang = sorted(range(k), key=lambda i: -sum(p[i, j] > 0.5 for j in range(k)))
    if any(p[rang[a], rang[b]] <= 0.5 for a in range(k) for b in range(a + 1, k)):
        return False, False
    eps = p - 0.5
    transitiv = dreieck = True
    for a in range(k):
        for b in range(a + 1, k):
            for c in range(b + 1, k):
                i, j, m = rang[a], rang[b], rang[c]
                transitiv &= bool(eps[i, m] >= max(eps[i, j], eps[j, m]) - toleranz)
                dreieck &= bool(eps[i, m] <= eps[i, j] + eps[j, m] + toleranz)
    return transitiv, dreieck

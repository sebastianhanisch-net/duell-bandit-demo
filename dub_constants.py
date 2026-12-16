"""Konstanten: Regler-Grenzen, feste Annahmen, Schwellen der Verdikte, Farben und Presets."""

# Instanz und Verfahren als Index (damit der Permalink eine Zahl ist); Namen in dub_vehicle.NAMEN und dub_algorithms.NAMEN
INSTANZ_MIN, INSTANZ_MAX, DEFAULT_INSTANZ = 0, 3, 0
K_MIN, K_MAX, DEFAULT_K = 4, 16, 6
ABSTAND_MIN, ABSTAND_MAX, ABSTAND_STEP, DEFAULT_ABSTAND = 0.1, 1.0, 0.1, 0.5
VERFAHREN_MIN, VERFAHREN_MAX, DEFAULT_VERFAHREN = 0, 3, 1                # 1 = Interleaved Filter 2
T_MIN, T_MAX, T_STEP, DEFAULT_T = 1000, 50000, 1000, 10000
SEED_MAX, DEFAULT_SEED = 999999, 1

SWEEP_SEED = 20261217                     # fester Zufalls-Seed aller Messreihen (30, 100 oder 200 feste Läufe)
SWEEP_LAEUFE = 30                         # Läufe im Abschnitt „30 feste Läufe“
LAEUFE_IF, LAEUFE_UCB = 100, 200          # Läufe der vorgerechneten Tabelle
ARMZAHLEN = (4, 6, 8, 16)                 # Reihe für V10a
HORIZONTE = (1000, 10000, 100000, 1000000)  # Horizonte des Interleaved Filters (nur er bekommt den Horizont als Eingabe)
TABELLE_T = 50000                         # Horizont der übrigen vorgerechneten Zellen
TABELLE_PRUEFPUNKTE = (1000, 10000, 50000)

# Verdikt-Schwellen, vor der ersten Messung festgelegt (Plan, Messreihe 05c)
V10A_PROPORTIONAL = (0.7, 1.3)            # Steigung log Regret gegen log K: darin „etwa proportional zu K“, darüber „stärker“, darunter „schwächer“
V10B_TRAEGT = 0.95                        # Anteil fertiger und richtiger Läufe, ab dem der Interleaved Filter „trägt“

LETZTER_ANTEIL = 0.1                      # „am Ende“: die letzten 10 % der Runden

COLOR_IF1 = "#4c78a8"
COLOR_IF2 = "#2F6B65"
COLOR_UCB = "#E67E22"
COLOR_ZUFALL = "#8a8a8a"
VERFAHREN_FARBEN = (COLOR_IF1, COLOR_IF2, COLOR_UCB, COLOR_ZUFALL)
KURZ = ("IF1", "IF2", "Duell-UCB", "Zufall")

PRESETS = {
    "Der Filter findet den Besten": {"instanz": 0, "k": 6, "abstand": 0.5, "verfahren": 1, "t": DEFAULT_T, "seed": DEFAULT_SEED},
    "Enger Abstand: nicht immer fertig": {"instanz": 0, "k": 6, "abstand": 0.1, "verfahren": 1, "t": 50000, "seed": 8},
    "Viele Stationen, Duell-UCB": {"instanz": 0, "k": 16, "abstand": 0.5, "verfahren": 2, "t": 50000, "seed": DEFAULT_SEED},
    "Gewinner mit Viererzyklus": {"instanz": 1, "verfahren": 1, "t": DEFAULT_T, "seed": DEFAULT_SEED},
    "Kein Bester: Schere-Stein-Papier": {"instanz": 2, "verfahren": 1, "t": DEFAULT_T, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Der Filter findet den Besten": "Sechs Stationen mit klarer Rangfolge, Interleaved Filter 2: Er legt sich nach einer Erkundung auf eine Station fest und spielt sie dann gegen sich selbst.",
    "Enger Abstand: nicht immer fertig": "Die Stationen liegen dicht beieinander (Abstand 0,1): In einem Teil der Läufe ist die Erkundung auch nach 50 000 Duellen nicht fertig; der gezeigte Lauf (Zufalls-Seed 8) ist einer davon.",
    "Viele Stationen, Duell-UCB": "Sechzehn Stationen und das eigene Duell-UCB: Es kostet hier mehr Regret als der Interleaved Filter.",
    "Gewinner mit Viererzyklus": "Eine Station schlägt jede andere, die übrigen vier bilden einen Kreis. Außerhalb der Annahmen der Quelle, nur gemessen.",
    "Kein Bester: Schere-Stein-Papier": "Keine Station schlägt alle anderen. Der Regret der Quelle ist nicht definiert, und der Filter legt sich im gezeigten Lauf trotzdem auf eine Station fest.",
}

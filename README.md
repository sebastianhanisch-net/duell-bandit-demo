# Duell statt Zahl: den Besten aus Paarvergleichen finden – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-duell-bandit-demo.streamlit.app/)**

Neuntes Stück der Reihe „Bandits: Entscheiden, während man lernt“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Das Vehikel sind **Ladestationen**: Statt einer Zahl (kurze oder lange Ladezeit) erfährt man nur, **welche von zwei Stationen einem Fahrer besser gefällt** (ein Duell).
Verglichen werden der **Interleaved Filter** (Yue, Broder, Kleinberg, Joachims, COLT 2009), ein **eigenes Duell-UCB** und **Zufallspaare**, in Welten mit und ohne einen Besten.

## Warum dieses Problem

Viele Rückmeldungen sind Vergleiche, keine Noten: Welches Suchergebnis wird eher angeklickt, welche Variante gefällt besser. Wer den Besten finden will, muss Paare wählen und zahlt für jedes Paar mit einer
schwächeren Station. Die Kernbotschaft: **Bei Bradley-Terry-Stärken mit Abstand 0,5 findet der Interleaved Filter 2 den Besten nach im Mittel 1626 bis 3227 Duellen (4 bis 16 Stationen), in allen 100 Läufen je Armzahl richtig, und zahlt dafür 368 bis 1476 Regret, etwa proportional zur Armzahl; Zufallspaare zahlen bei 50 000 Duellen das 27- bis 46-fache.
Gibt es keinen Besten, ist der Regret der Quelle nicht definiert, und der Filter legt sich bei genügend langem Horizont trotzdem auf eine Station fest (gemessen: 50 000 Duelle, alle 100 Läufe).**

**Nicht verwechseln mit [Aktives Ranking](https://sebastianhanisch-aktives-ranking-demo.streamlit.app/):** Dort gibt es ein festes Budget von Partien, Ziel ist die ganze Rangfolge, und es gibt keinen Regret (Zyklen sind dort ausgeschlossen). Hier kostet jedes Duell sofort, das Ziel ist, den Besten zu spielen, und Zyklen werden gemessen.

## Modell

* **Welt:** eine Präferenzmatrix *P* mit *P(i schlägt j)* + *P(j schlägt i)* = 1. Vier Welten: **Bradley-Terry** (Stärke der Station *i* ist −Abstand · *i*, Sieg mit 1/(1 + e^(−Stärkedifferenz)); 4 bis 16 Stationen, Abstand 0,1 bis 1,0),
  **Gewinner und Viererzyklus** (5 Stationen: A schlägt jede mit 0,6, B→C→D→E→B mit 0,7, B gegen D und C gegen E je 0,5), **Schere-Stein-Papier** (3) und **Zyklus ohne Gewinner** (5: jede Station schlägt die beiden nächsten mit 0,6).
* **Regret (Quelle, Gl. 1):** jeder Platz eines Duells mit Station *j* kostet ε(b*, j) = P(b* schlägt j) − 1/2; *b\** ist der Condorcet-Gewinner (schlägt jede andere mit mehr als 1/2). Ohne Gewinner nicht definiert.
  Dann zeigt die Demo **R_max** (eigene Größe): den Abstand zur besten festen Station.
* **Interleaved Filter 1 und 2:** nach Algorithmus 2 und 3 der Quelle mit δ = 1/(*TK*²) und Breite √(ln(1/δ)/*n*); danach spielt der Kandidat gegen sich selbst. Der Horizont *T* ist eine Eingabe des Verfahrens.
* **Duell-UCB (eigene Fassung im Aufbau von RUCB, siehe Quellen):** obere Grenzen *U* = min(1, Quote + √(ln *t*/*n*)); Kandidat gleichverteilt aus den Stationen, deren Grenzen gegen alle anderen mindestens 1/2 sind (gibt es keine, aus allen);
  Herausforderer mit der höchsten Grenze gegen ihn (Gleichstand zufällig); liegt diese unter 1/2, spielt der Kandidat gegen sich selbst.
* **Zufallspaare:** zwei unabhängig gleichverteilte Stationen je Duell (lernt nichts).

## Methodik

* **Zufall:** SplitMix64, zählerbasiert und vektorisiert (`dub_rng.py`), eigene Ströme für Siege, Kandidatenwahl, Herausforderer, Startkandidat und Zufallspaare. Die Reihenfolge der Stationen wird je Lauf gemischt.
* **Zählungen:** Der Regret hängt nur daran, wie oft jede Station in einem Duell stand; diese Zähler sind Ganzzahlen. Die Schwellen des Filters sind ohne Wurzel und Division geschrieben.
* **App:** Ein Lauf (Zufalls-Seed einstellbar) und 30 feste Läufe aller vier Verfahren auf der gewählten Welt. Alles Weitere (Armzahl, Abstand, Horizont, Zyklen, Lehren) steht in der vorgerechneten Tabelle `dub_tabelle.json` (`tools/dub_tabellen.py`).
* **Verdikte (vor der ersten Messung festgelegt):** *V10a* Steigung von log(Regret) gegen log(*K*): 0,7 bis 1,3 „etwa proportional“, darüber „stärker“. *V10b* Der Filter „trägt“, wenn mindestens 95 % der Läufe fertig und richtig sind.
  Ohne Gewinner gibt es bewusst **kein** Urteil über den Regret.

## Befunde (gemessen, keine Behauptungen)

Messbasis, wenn nichts anderes steht: Bradley-Terry mit Abstand 0,5, *T* = 50 000 Duelle, 100 Läufe (Duell-UCB 200), Reihenfolge der Stationen je Lauf gemischt; angegeben sind Mittelwerte, die Standardfehler stehen in der App.
Die Zahlen stammen aus `tests/test_claims.py` (liest die Tabelle und rechnet Stichproben nach).

| Frage | Befund |
|---|---|
| Findet der Interleaved Filter den Besten? | IF1 und IF2 waren bei *K* = 4, 6, 8 und 16 in allen 100 Läufen fertig und richtig. Erkundung von IF2 im Mittel 1626, 1911, 2296, 3227 Duelle. |
| Was kostet das (Regret, *K* = 4 / 6 / 8 / 16)? | Zufallspaare 16 777 / 24 601 / 29 991 / 39 713 (erwartet, exakt), IF1 388 / 575 / 789 / 1630, IF2 368 / 537 / 735 / 1476, Duell-UCB 266 / 507 / 853 / 3337. Zufall ist das 46-, 46-, 41- und 27-fache von IF2. |
| Wie wächst der Preis mit *K*? | Steigung log Regret gegen log *K*: IF1 1,04, IF2 1,01 („etwa proportional“), Duell-UCB 1,84 („stärker“; dessen Regret wächst bei allen *K* auch nach 10 000 Duellen noch: von 230 / 455 / 783 / 3112 auf 266 / 507 / 853 / 3337). Vier Werte von *K*, also eine Größenordnung. **Gilt für Abstand 0,5:** bei Abstand 1,0 liegt die Steigung des Filters bei 1,37 (IF1) und 1,34 (IF2), also „stärker als proportional“, knapp über der Schwelle 1,3. |
| Duell-UCB gegen Interleaved Filter 2? | Bei *K* = 4 vorn (266 gegen 368), bei *K* = 6 innerhalb von zwei Standardfehlern (507 gegen 537), bei *K* = 8 und 16 hinter IF2. Das Duell-UCB ist ein nicht abgestimmter eigener Entwurf. |
| Enger Abstand (*K* = 6, Abstand 0,5 / 0,2 / 0,1; Vorteil des Besten vor dem Zweiten 0,1225 / 0,0498 / 0,025) | IF2 537 / 1205 / 2339, IF1 575 / 1280 / 2473, Duell-UCB 507 / 986 / 1955; Zufall 24 601 / 11 920 / 6173. **Bei Abstand 0,1 sind nur 86 % (IF2) bzw. 78 % (IF1) der Läufe nach 50 000 Duellen fertig**, ihr Regret ist abgeschnitten. Die Steigung von IF2 gegen 1/Vorteil ist 0,92 (nur eine Größenordnung). Die Anteile gelten für die 100 Läufe des festen Zufalls-Seeds. Fertig und falsch war kein Lauf. |
| Gewinner mit Viererzyklus (5 Stationen; **außerhalb der Annahmen der Quelle, nur gemessen**) | IF1 559, IF2 442, Duell-UCB 668, Zufall 8000 (erwartet). IF1 und IF2 in allen 100 Läufen richtig. |
| Wie wächst der Regret mit dem Horizont *T*? (Filter bekommt *T* als Eingabe; *K* = 6) | IF2: 329 (*T* = 1000), 469 (10⁴), 566 (10⁵), 647 (10⁶); IF1: 341, 507, 604, 692. Geteilt durch (*K*/ε) ln *T* liegen IF2 und IF1 bei *T* ab 10⁴ zwischen 0,9 und 1,15 (eigene Normierung; die Konstante der Quelle ist nicht bekannt). Bei *T* = 1000 ist die Erkundung **meist nicht fertig** (etwa 6 bis 8 % der Läufe fertig, 3000 Läufe). |
| Und ohne Gewinner (Schere-Stein-Papier, Zyklus fünf)? | Bei 50 000 Duellen legten sich IF1 und IF2 in jedem der 100 Läufe auf eine Station fest; welche, wechselt von Lauf zu Lauf (jede kommt vor); R_max je Duell 0,19 (Schere-Stein-Papier) und 0,17 bis 0,18 (fünf). Duell-UCB: R_max je Duell 0,0009 und 0,0069, die meistgespielte Station hat in den letzten 10 % im Mittel 34 % und 25 % der Duellplätze. **Zufallspaare liegen auf diesen regulären Zyklen im Erwartungswert gegen jede feste Station bei Rückstand 0**, ohne etwas zu lernen (ihr gemessenes R_max ist nur die größte Zufallsschwankung): R_max trennt Lernen nicht vom Zufall. |
| Lehre 1: Duell-UCB ohne Selbstduell? | Linearer Regret: 1365 (*K* = 4) und 1551 (*K* = 6) nach 10 000 Duellen, 6303 und 6505 nach 50 000 (200 Läufe). Mit Selbstduell 266 und 507. |
| Lehre 2: Kandidat und Herausforderer nach kleinstem Index statt Zufall? | Dann hängt das Ergebnis stark an der Stelle des Gewinners (vorn billiger als mit Zufall, hinten teurer): *K* = 4 / 6 / 8 / 16 mit Gewinner vorn 166 / 217 / 268 / 449, hinten 308 / 768 / 1381 / 4513 (Steigung in *K*: 0,72 bzw. 1,92). Mit Zufallsbruch: vorn 260 / 504 / 846 / 3343, hinten 265 / 514 / 850 / 3327 (100 Läufe, nicht gemischt). |
| Hängt der Filter an der Reihenfolge der Stationen? | Leicht: IF2 bei *K* = 16 kostet 1332 mit dem Gewinner vorn und 1627 mit dem Gewinner hinten (ohne Mischen, 100 Läufe); die Steigung bleibt „etwa proportional“ (IF2 0,97 und 1,07, IF1 1,00 und 1,12), richtig sind alle Läufe. |
| Von Hand (2 Stationen, A gewinnt immer, *T* = 100) | ln(1/δ) = ln 400, Entscheidung bei Breite unter 1/2, also nach 24 Duellen: **Regret 12**, danach 0; bei beiden Startkandidaten und beiden Filtern. |

## Quellen

Yue, Broder, Kleinberg, Joachims, [„The K-armed Dueling Bandits Problem“](https://www.cs.cornell.edu/people/tj/publications/yue_etal_09a.pdf), Konferenzfassung COLT 2009 (Grundlage hier: Abschnitte 3 bis 5). Mit „der Quelle“ ist in dieser README diese Arbeit gemeint. Annahmen: Totalordnung, starke stochastische Transitivität, stochastische Dreiecksungleichung; Bradley-Terry erfüllt sie.
Satz 1: E[R_T] = O((K log K/ε₁₂) log T) für IF1; Satz 2: E[R_T] = O((K/ε₁₂) log T) für IF2; Satz 4: untere Schranke Ω((K/ε) log T) im schlechtesten Fall über eine Familie von Instanzen (die Schreibweise von ε ist im Text uneinheitlich). Die Konstanten dieser Sätze sind unbekannt, die Beweise wurden hier nicht nachgeprüft.

Zoghi, Whiteson, Munos, de Rijke, „Relative Upper Confidence Bound for the K-Armed Dueling Bandit Problem“ (RUCB), [ICML 2014](https://proceedings.mlr.press/v32/zoghi14.html) und [arXiv 1312.3393v2](https://arxiv.org/abs/1312.3393v2). Das Duell-UCB dieser Demo folgt im Aufbau Algorithmus 1 der arXiv-Fassung: ein Kandidat, dessen obere Grenzen gegen alle mindestens 1/2 sind, dann der Herausforderer mit der größten oberen Grenze gegen ihn. Es ist aber eine eigene Fassung: die Grenzen sind bei 1 abgeschnitten (in der Arbeit nicht), der Kandidat wird gleichverteilt aus den zulässigen gezogen (arXiv: beliebig), Gleichstände entscheidet der Zufall, α ist fest 1.
Die Arbeit beweist ihre Schranke mit hoher Wahrscheinlichkeit für α > 1/2 (arXiv Theorem 2) und die für den Erwartungswert für α > 1 (Theorem 3); für die hier abgewandelte Fassung ist keine Schranke geprüft. Die ICML-Fassung zieht zusätzlich den zuletzt einzigen zulässigen Arm mit Wahrscheinlichkeit 1/2 als Kandidaten; das macht die Demo nicht.

## Ehrliche Grenzen

* **Wenige Instanzen:** Bradley-Terry mit gleichem Abstand, ein Viererzyklus, zwei Zyklen ohne Gewinner; *K* bis 16, *T* bis 50 000 (nur die Horizontreihe des Filters bis 1 000 000).
* **Stationär und unabhängig:** Ändern sich die Vorlieben, ist nichts gemessen. Ein Gaußmodell, Kontext und Copeland-Regret sind nicht untersucht.
* **„Trägt“ ist eine feste Regel** (95 % fertig und richtig), kein Test. In allen Läufen mit Gewinner war kein fertiger Filterlauf falsch; das ist eine Stichprobe, kein Beweis.
* **Duell-UCB ist nicht abgestimmt** (Breitenfaktor 1); ein anderes Verfahren derselben Idee kann anders abschneiden. Seine Zahlen sind **kein** Vergleich mit RUCB.
* **Regret des Filters ist „Erkunden, dann Ausnutzen“:** nach dem Ende wächst er nicht mehr; der ln-*T*-Anteil steckt in δ.
* **Zufallsquelle SplitMix64** (eigene Implementierung): Ein Zufalls-Seed soll auf Windows und Linux dieselben Läufe liefern.

## Verifikation

Die Suite hat 197 Tests (`pytest --collect-only -q tests`).

* **Orakel** (`tests/test_oracle_duell.py`): das vektorisierte Duell-UCB und der Filter gegen geradeaus geschriebene Fassungen mit denselben Zufallszahlen (Zähler Ganzzahl für Ganzzahl), der Einzellauf-Kern gegen den vektorisierten, Zufallspaare gegen die exakte Formel.
* **Handrechnung** (`tests/test_algorithm.py`): die Mini-Instanz mit 24 Duellen und Regret 12, SplitMix64 gegen die Skalar-Fassung.
* **Literatur** (`tests/test_literatur_duell.py`): die Annahmen bei Bradley-Terry, Lemma 1 (Duellzahl eines Vergleichs) und Lemma 3 und 6 (Fehlerwahrscheinlichkeit) an Stichproben.
* **Eigenschaften, Randfälle, Verdikte, Zahlen der README, Presets, Layout, AppTest-Rauchtest, Footer, Laufzeit-Importe.**

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `dub_algorithms.py` | Interleaved Filter 1 und 2, Duell-UCB (vektorisiert über Läufe, ein schlanker Kern für den Einzellauf), Zufallspaare |
| `dub_vehicle.py` | Präferenzmatrizen, Condorcet-Gewinner, Annahmen der Quelle |
| `dub_evaluation.py` | Regret, Messzellen, vorgerechnete Tabelle, Verdikte |
| `dub_rng.py` | Zufallsquelle SplitMix64 |
| `dub_constants.py`, `dub_presets.py`, `dub_layout.py`, `dub_visualization.py` | Regler, Presets und Permalink, fester Kopf, Abbildungen |
| `dub_tabelle.json` | vorgerechnete Zahlen (`tools/dub_tabellen.py`, einige Minuten auf mehreren Kernen) |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

* **RUCB in der Form der Arbeit** (ohne Abschneiden, mit wählbarem α > 1/2, in der ICML-Fassung mit gemerktem Favoriten) und **Verfahren für Copeland-Sieger** (wenn es keinen Condorcet-Gewinner gibt).
* **Kontextabhängige Duelle** (andere Stücke der Reihe behandeln Kontext ohne Duelle).
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).

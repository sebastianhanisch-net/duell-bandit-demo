"""Duell statt Zahl: Den Besten aus Paarvergleichen finden - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Neuntes Stück der Reihe „Bandits: Entscheiden, während man lernt“. Statt eine Zahl (Ladezeit kurz oder lang) zu beobachten, erfährt man nur, welche von zwei Ladestationen einem Fahrer besser gefällt.
Die Demo lässt den Interleaved Filter (Yue, Broder, Kleinberg, Joachims 2009), ein eigenes Duell-UCB und Zufallspaare darauf los, auch dort, wo es keinen Besten gibt.

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import streamlit as st

import dub_algorithms as A
import dub_constants as C
import dub_evaluation as ev
import dub_vehicle as V
from dub_layout import dunkles_design, kopf_css
from dub_presets import (
    KEPT,
    behalten,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    seed_widget,
    sidebar_presets,
    sync_query_params,
    wert,
)
from dub_visualization import build_armzahl, build_horizont, build_paare, build_praeferenz, build_regret, build_zeitfaecher

st.set_page_config(page_title="Duell statt Zahl – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False, max_entries=24)
def _lauf(settings):
    return ev.laufe(settings)


@st.cache_data(show_spinner=False, max_entries=12)
def _sweep(instanz, k, abstand, t):
    return ev.sweep(instanz, k, abstand, t)


@st.cache_data(show_spinner=False)
def _tabelle():
    return ev.lade_tabelle()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in dub_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🥊 Duell statt Zahl: den Besten aus Paarvergleichen finden")
st.markdown(
    """
Bisher gab jede Wahl eine **Zahl** zurück (kurze oder lange Ladezeit). Hier gibt es das nicht: Ein Fahrer probiert **zwei Ladestationen** und sagt nur, **welche ihm besser gefällt** (ein **Duell**).
Trotzdem will man möglichst oft die beste Station anbieten, denn jedes Duell mit einer schwächeren kostet. Die Kernfrage: **Findet man den Besten aus Vergleichen, ohne für das Suchen zu viel zu zahlen, und was passiert, wenn es keinen Besten gibt?**
Dies ist das neunte Stück der Reihe **„Bandits: Entscheiden, während man lernt“**.

Weiter unten: **ein Lauf** (wer wurde gegen wen gespielt), **30 feste Läufe** aller Verfahren, **Armzahl und Abstand**, der **Horizont**, **wenn es keinen Besten gibt**, zwei **Lehren aus dem eigenen Entwurf**,
ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/besten-per-duell-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Welche Ladestation gefällt den Fahrern am besten? Eine Note gibt hier niemand. Ein Fahrer probiert zwei Stationen und sagt nur, welche ihm besser gefallen hat. So ein Vergleich heißt **Duell**. Jede schwächere Station in einem Duell kostet etwas. Ein bekanntes Verfahren lässt deshalb eine Station als Titelverteidiger reihum gegen die übrigen antreten: Wer klar verliert, scheidet aus, wer klar gewinnt, übernimmt den Titel.

Die Demo vergleicht dieses Verfahren mit einem selbst entworfenen und mit zufälligen Paaren. Sie zeigt auch, was geschieht, wenn sich die Vorlieben im Kreis drehen und es gar keine beste Station gibt: In den Messungen mit vielen Duellen legte sich das Verfahren trotzdem auf eine fest.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/besten-per-duell-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Welt:** eine Matrix von Siegwahrscheinlichkeiten. Bei **Bradley-Terry** hat jede Station eine Stärke, die stärkere gewinnt häufiger (Abstand einstellbar). Dazu drei Welten mit **Zyklen** (im Kreis schlägt jede die nächste); in der ersten liegt der Kreis nur unter den übrigen, A schlägt dort alle.
2. **Regret:** Der beste Arm ist der **Condorcet-Gewinner**, der jeden anderen mit mehr als 50 % schlägt. Jeder Platz in einem Duell kostet seinen Nachteil gegen diesen Gewinner; ein Duell hat zwei Plätze, auch „Gewinner gegen sich selbst“ (kostet nichts).
3. **Verfahren:** **Interleaved Filter 1 und 2** (Yue et al.), ein **Duell-UCB** (eigene Fassung im Aufbau von RUCB, nicht RUCB selbst) und **Zufallspaare** als Maßstab, der nichts lernt.

*Nicht verwechseln mit* [Aktives Ranking](https://sebastianhanisch-aktives-ranking-demo.streamlit.app/): dort gibt es ein festes Budget an Partien, Ziel ist die **ganze Rangfolge**, und kein Regret. Hier kostet **jedes Duell** sofort, das Ziel ist, den Besten zu spielen, nicht die Ordnung zu kennen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🚉 Welt")
    instanz = st.selectbox("Instanz", options=list(V.INSTANZEN), format_func=lambda i: V.NAMEN[i], key="instanz_select",
                           help="Bradley-Terry erfüllt die Annahmen der Quelle. Die drei anderen Welten haben Zyklen: bei der ersten gibt es noch einen Gewinner, bei den beiden anderen nicht.")
    if instanz == V.BT:
        seed_widget("k_slider")
        st.slider("Stationen K", *bounds("k_slider"), key="k_slider", help="So viele Ladestationen stehen zur Wahl.")
        behalten("k_slider")
        seed_widget("abstand_slider")
        st.slider("Abstand der Stärken", *bounds("abstand_slider"), step=C.ABSTAND_STEP, format="%.1f", key="abstand_slider",
                  help="Abstand zweier benachbarter Bradley-Terry-Stärken. Bei 0,5 gewinnt die bessere Nachbarstation etwa 62 % der Duelle, bei 0,1 nur gut 52 %.")
        behalten("abstand_slider")
    k = int(wert("k_slider"))
    abstand = round(float(wert("abstand_slider")), 1)
    st.header("🧠 Verfahren und Horizont")
    verfahren = st.selectbox("Verfahren für den einen Lauf", options=list(A.VERFAHREN), format_func=lambda i: A.NAMEN[i], key="verfahren_select",
                             help="Nur der Abschnitt „Ein Lauf“ folgt dieser Wahl; die 30 festen Läufe zeigen immer alle vier.")
    t = st.slider("Horizont T (Duelle)", *bounds("t_slider"), step=C.T_STEP, key="t_slider",
                  help="So viele Duelle gibt es insgesamt. Der Interleaved Filter rechnet damit seine Sicherheitsschwelle (delta = 1/(T K²)).")
    seed = st.number_input("Zufalls-Seed des einen Laufs", *bounds("seed_input"), key="seed_input", step=1, help="Nur der Abschnitt „Ein Lauf“ hängt daran; die festen Läufe haben feste Zufalls-Seeds.")
    st.button("🎲 Neuer Lauf", width="stretch", on_click=randomize_seed)

sync_query_params({"instanz_select": int(instanz), "k_slider": k, "abstand_slider": abstand, "verfahren_select": int(verfahren), "t_slider": int(t), "seed_input": int(seed)})

settings = ev.Settings(int(instanz), k, abstand, int(verfahren), int(t), int(seed))
p = V.matrix(settings.instanz, settings.k, settings.abstand)
K_ = len(p)
bstar = V.condorcet(p)
transitiv, dreieck = V.annahmen_erfuellt(p)

# --- 1. Ein Lauf -------------------------------------------------------------------------------------------------------------------------------

with st.spinner("Rechne den Lauf …"):
    lauf = _lauf(settings)

st.markdown(f"## 1️⃣ Ein Lauf: {A.NAMEN[settings.verfahren]}")
c1, c2 = st.columns([1, 1])
with c1:
    st.markdown("**Wer gewinnt wie oft gegen wen (die unbekannte Welt)**")
    st.plotly_chart(build_praeferenz(p), width="stretch", key="praeferenz")
    if bstar is None:
        st.caption("Keine Station schlägt jede andere: Es gibt **keinen** Condorcet-Gewinner.")
    elif transitiv and dreieck:
        st.caption(f"Gewinner: **{V.name(bstar)}**. Die beiden Annahmen der Quelle (starke Transitivität, Dreiecksungleichung) sind erfüllt.")
    else:
        st.caption(f"Gewinner: **{V.name(bstar)}**. Die Annahmen der Quelle sind **nicht** erfüllt (ein Kreis unter den übrigen); ihre Zusagen gelten hier nicht.")
with c2:
    st.markdown("**Wie oft welches Paar gespielt wurde** (Diagonale: eine Station gegen sich selbst)")
    st.plotly_chart(build_paare(lauf.paare), width="stretch", key="paare")
    st.caption(f"{ev.ganz(settings.t)} Duelle; Farbe auf logarithmischer Skala.")

st.markdown("**Wann welche Station gespielt wurde**")
grenzen, anteile = ev.zeitfaecher(lauf)
st.plotly_chart(build_zeitfaecher(grenzen, anteile, lauf.verlauf, settings.t), width="stretch", key="zeitfaecher")
if lauf.verlauf is not None:
    st.caption("Die Linie ist der **Kandidat** des Filters. Er wird gegen alle noch verbliebenen Stationen gespielt, bis eine ihn laut Konfidenzintervall schlägt (dann wechselt er) oder alle ausgeschieden sind.")
else:
    st.caption("Die Farbe zeigt, wie groß der Anteil der Station an den Duellplätzen im jeweiligen Zeitfenster ist.")

m1, m2, m3, m4 = st.columns(4)
if bstar is None:
    m1.metric("R_max", ev.zahl(float(lauf.rmax[-1]), 1), delta="eigene Größe, siehe unten", delta_color="off")
    m2.metric("Größter Anteil am Ende", ev.prozent(lauf.anteil_am_ende(), 1), delta="meistgespielte Station, letzte 10 %", delta_color="off")
else:
    m1.metric("Regret", ev.zahl(float(lauf.stark[-1]), 1), delta=f"nach {ev.ganz(settings.t)} Duellen", delta_color="off")
    m2.metric("Anteil des Gewinners am Ende", ev.prozent(lauf.anteil_am_ende(bstar), 1), delta="Duellplätze, letzte 10 %", delta_color="off")
if lauf.verlauf is not None:
    m3.metric("Ende der Erkundung", ev.ganz(lauf.t_erkundung) if lauf.fertig else "nicht fertig", delta=f"{len(lauf.verlauf) - 1} Wechsel des Kandidaten", delta_color="off")
    m4.metric("Kandidat am Ende", V.name(lauf.kandidat), delta="der Gewinner" if lauf.kandidat == bstar else ("" if bstar is None else "nicht der Gewinner"), delta_color="off")
else:
    gespielt = int((lauf.paare > 0).sum())
    m3.metric("Gespielte Paare", f"{gespielt}", delta=f"von {K_ * (K_ + 1) // 2} möglichen", delta_color="off")
    selbst = float(np.trace(lauf.paare) / lauf.paare.sum())
    m4.metric("Duelle gegen sich selbst", ev.prozent(selbst, 1), delta="Anteil aller Duelle", delta_color="off")

kind, text = ev.verdict_lauf(lauf)
getattr(st, kind)(text)

groesse = lauf.rmax if bstar is None else lauf.stark
st.plotly_chart(build_regret(lauf.punkte, [(A.NAMEN[settings.verfahren], C.VERFAHREN_FARBEN[settings.verfahren], groesse, None)], "R_max" if bstar is None else "Regret"), width="stretch", key="regret_lauf")

st.markdown("---")

# --- Experiment: feste Läufe ---------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment: Wie teuer ist das Lernen aus Vergleichen?")
st.caption(
    f"Alle vier Verfahren auf der Welt aus der Seitenleiste, je {C.SWEEP_LAEUFE} feste Läufe (fester Zufalls-Seed {C.SWEEP_SEED}, die Reihenfolge der Stationen wird je Lauf gemischt), "
    f"Horizont {ev.ganz(settings.t)}. Mittel ± Standardfehler."
)
with st.spinner(f"Rechne {C.SWEEP_LAEUFE} Läufe je Verfahren …"):
    sw = _sweep(settings.instanz, settings.k, settings.abstand, settings.t)

masse = "rmax" if bstar is None else "stark"
reihen = [(A.NAMEN[v], C.VERFAHREN_FARBEN[v], sw[v][masse], sw[v][masse + "_se"]) for v in A.VERFAHREN]
st.plotly_chart(build_regret(sw[A.IF1]["punkte"], reihen, "R_max (Mittel)" if bstar is None else "Regret (Mittel)"), width="stretch", key="regret_sweep")

tabelle = []
for v in A.VERFAHREN:
    z = sw[v]
    zeile = {"Verfahren": A.NAMEN[v], ("R_max" if bstar is None else "Regret") + " (Mittel ± SE)": f"{ev.ganz(ev.wert(z, settings.t, masse))} ± {ev.ganz(ev.wert(z, settings.t, masse + '_se'))}"}
    ist_if = v in (A.IF1, A.IF2)
    zeile["Erkundung fertig"] = ev.prozent(z["fertig"]) if ist_if else "–"
    zeile["fertig und richtig"] = ev.prozent(z["richtig_fertig"]) if ist_if and bstar is not None else "–"
    zeile["Ende der Erkundung (Mittel der fertigen Läufe)"] = (ev.ganz(z["erkundung_fertige"]) if z["erkundung_fertige"] is not None else "keine fertig") if ist_if else "–"
    zeile["Gewinner in den letzten 10 %"] = "–" if bstar is None else ev.prozent(z["am_ende_bester"], 1)
    tabelle.append(zeile)
st.dataframe(tabelle, hide_index=True, width="stretch")
if bstar is None:
    st.warning(
        "Hier gibt es keinen Gewinner, also keinen Regret der Quelle und **kein Urteil**, welches Verfahren besser ist. R_max misst, wie weit man hinter der besten festen Station zurückbleibt. "
        "**Zufallspaare liegen hier im Erwartungswert gegen jede feste Station bei Rückstand 0**, ohne etwas zu lernen (ihr gemessenes R_max ist nur die größte Zufallsschwankung): Die Größe trennt Lernen nicht vom Zufall."
    )
else:
    kind, text = ev.verdict_vergleich(sw, settings.t)
    getattr(st, kind)(text)
    version = 1 if settings.verfahren == A.IF1 else 2
    kind, text = ev.verdict_filter(sw[A.IF1 if version == 1 else A.IF2], version, settings.t, C.SWEEP_LAEUFE, not (transitiv and dreieck))
    getattr(st, kind)(text)

st.markdown("---")

# --- Armzahl und Abstand -------------------------------------------------------------------------------------------------------------------------

tab = _tabelle()
st.subheader("📈 Armzahl und Abstand: Wie wächst der Preis?")
st.caption(
    f"Fest vorgerechnet (Skript tools/dub_tabellen.py, unabhängig von der Seitenleiste): Bradley-Terry mit Abstand 0,5, Horizont {ev.ganz(C.TABELLE_T)}, {C.LAEUFE_IF} Läufe (Duell-UCB {C.LAEUFE_UCB}). "
    "Die Konstante der Quelle ist nicht bekannt; verglichen wird nur, wie der Regret mit K wächst."
)
reihen = [(A.NAMEN[v], C.VERFAHREN_FARBEN[v], [ev.wert(tab[f"bt_{k_}_0.5/{n}"], C.TABELLE_T) for k_ in C.ARMZAHLEN]) for v, n in ((A.IF1, "IF1"), (A.IF2, "IF2"), (A.DUELL_UCB, "UCB"))]
st.plotly_chart(build_armzahl(C.ARMZAHLEN, reihen), width="stretch", key="armzahl")
tabelle = []
for k_ in C.ARMZAHLEN:
    pk = V.bradley_terry(k_, 0.5)
    zufall = ev.zufall_exakt(pk)[0] * C.TABELLE_T
    z1, z2, zu = (tab[f"bt_{k_}_0.5/{n}"] for n in ("IF1", "IF2", "UCB"))
    tabelle.append({"Stationen K": k_, "Zufall (erwartet)": ev.ganz(zufall), "IF1": ev.ganz(ev.wert(z1, C.TABELLE_T)), "IF2": ev.ganz(ev.wert(z2, C.TABELLE_T)), "Duell-UCB": ev.ganz(ev.wert(zu, C.TABELLE_T)),
                    "Erkundung IF2 (Duelle)": ev.ganz(z2["erkundung_mittel"]), "IF1, IF2 fertig und richtig": f"{ev.prozent(z1['richtig_fertig'])}, {ev.prozent(z2['richtig_fertig'])}",
                    "Zufall / IF2": ev.zahl(zufall / ev.wert(z2, C.TABELLE_T), 0) + "-fach"})
st.dataframe(tabelle, hide_index=True, width="stretch")
for n, v in (("IF1", A.IF1), ("IF2", A.IF2), ("UCB", A.DUELL_UCB)):
    stufe, s = ev.verdict_v10a(tab, n)
    st.markdown(f"* **{A.NAMEN[v]}:** Steigung log Regret gegen log K = {ev.zahl(s)}, **{stufe}**.")
st.markdown(
    f"**Diese Urteile gelten für Abstand 0,5.** Bei Abstand 1,0 wächst der Regret des Filters stärker als K: Steigung {ev.zahl(ev.steigung_k(tab, 'IF1', 1.0))} (IF1) "
    f"und {ev.zahl(ev.steigung_k(tab, 'IF2', 1.0))} (IF2), knapp über der Schwelle 1,3."
)
st.caption("Regel: Steigung 0,7 bis 1,3 heißt „etwa proportional“, darüber „stärker“, darunter „schwächer“. Vier Werte von K, also eine Größenordnung, kein Gesetz.")

st.markdown("**Enger Abstand (K = 6):** Je dichter die Stationen, desto länger dauert die Erkundung.")
tabelle = []
for a_, name in ((0.5, "bt_6_0.5"), (0.2, "bt_6_0.2"), (0.1, "bt_6_0.1")):
    pk = V.bradley_terry(6, a_)
    eps = float(pk[0, 1] - 0.5)
    z1, z2, zu = (tab[f"{name}/{n}"] for n in ("IF1", "IF2", "UCB"))
    tabelle.append({"Abstand": ev.zahl(a_, 1), "Vorteil des Besten vor dem Zweiten": ev.zahl(eps, 4), "IF1": ev.ganz(ev.wert(z1, C.TABELLE_T)), "IF2": ev.ganz(ev.wert(z2, C.TABELLE_T)),
                    "Duell-UCB": ev.ganz(ev.wert(zu, C.TABELLE_T)), "IF2 fertig": ev.prozent(z2["fertig"]), "Erkundung IF2 (Duelle, Mittel aller Läufe)": ev.ganz(z2["erkundung_mittel"])})
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption("Beim Abstand 0,1 ist ein Teil der Läufe nach 50 000 Duellen noch nicht fertig: Ihr Regret ist abgeschnitten, die Werte sind nur eine Untergrenze für den Preis der ganzen Erkundung.")

st.markdown("---")

# --- Horizont ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("⏳ Der Horizont: Was kostet Sicherheit?")
st.caption(
    f"Der Interleaved Filter braucht T vorab: Er setzt delta = 1/(T K²). Vorgerechnet: Bradley-Terry, K = 6, Abstand 0,5, {C.LAEUFE_IF} Läufe je Horizont; der Regret zählt bis T."
)
reihen = []
for n, v in (("IF1", A.IF1), ("IF2", A.IF2)):
    z = [tab[f"horizont/{th}/{n}"] for th in C.HORIZONTE]
    reihen.append((A.NAMEN[v], C.VERFAHREN_FARBEN[v], [ev.wert(x, th) for x, th in zip(z, C.HORIZONTE)], [ev.wert(x, th, "stark_se") for x, th in zip(z, C.HORIZONTE)]))
st.plotly_chart(build_horizont(C.HORIZONTE, reihen), width="stretch", key="horizont")
tabelle = []
for th in C.HORIZONTE:
    z1, z2 = tab[f"horizont/{th}/IF1"], tab[f"horizont/{th}/IF2"]
    fertig = (f"{ev.prozent(z1['fertig'])}, {ev.prozent(z2['fertig'])}" if th > 1000 else "meist nicht")
    tabelle.append({"Horizont T": ev.ganz(th), "IF1": f"{ev.ganz(ev.wert(z1, th))} ± {ev.ganz(ev.wert(z1, th, 'stark_se'))}", "IF2": f"{ev.ganz(ev.wert(z2, th))} ± {ev.ganz(ev.wert(z2, th, 'stark_se'))}",
                    "IF1, IF2 fertig": fertig})
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption(
    "Der Regret wächst von T = 10⁴ bis 10⁶ langsam (in der Größenordnung von ln T), weil der Filter am Ende nur eine Station gegen sich selbst spielt und der Horizont nur in die Breite der Intervalle eingeht. "
    "Bei T = 1000 ist die Erkundung meist nicht fertig; diese Werte sind abgeschnitten."
)

st.markdown("---")

# --- Zyklen ------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔁 Wenn es keinen Besten gibt")
st.caption(
    f"Vorgerechnet, {ev.ganz(C.TABELLE_T)} Duelle; Interleaved Filter {C.LAEUFE_IF} Läufe, Duell-UCB {C.LAEUFE_UCB}. Eigene Größe R_max (Abstand zur besten festen Station), da der Regret der Quelle ohne Gewinner nicht definiert ist."
)
tabelle = []
for name, inst in (("ssp", V.SSP), ("zyk5", V.ZYKLUS5)):
    for n, v in (("IF1", A.IF1), ("IF2", A.IF2), ("UCB", A.DUELL_UCB)):
        z = tab[f"{name}/{n}"]
        ist_if = v != A.DUELL_UCB
        tabelle.append({"Welt": V.NAMEN[inst], "Verfahren": A.NAMEN[v], "R_max je Duell (Zufall: im Erwartungswert)": ev.zahl(ev.wert(z, C.TABELLE_T, "rmax") / C.TABELLE_T, 4),
                        "Läufe mit Festlegung auf eine Station": ev.prozent(z["fertig"]) if ist_if else "–",
                        "größter Anteil einer Station in den letzten 10 %": ev.prozent(z["am_ende_hauptstation"], 1),
                        "Station, auf die er sich festlegt": ", ".join(f"{V.BUCHSTABEN[i]} {c}" for i, c in enumerate(z["kandidat_am_ende"]) if c) if ist_if else "–"})
    tabelle.append({"Welt": V.NAMEN[inst], "Verfahren": A.NAMEN[A.ZUFALL], "R_max je Duell (Zufall: im Erwartungswert)": ev.zahl(ev.zufall_exakt(V.matrix(inst))[1], 4),
                    "Läufe mit Festlegung auf eine Station": "–", "größter Anteil einer Station in den letzten 10 %": "–", "Station, auf die er sich festlegt": "–"})
st.dataframe(tabelle, hide_index=True, width="stretch")
ssp_u, zyk_u = tab["ssp/UCB"], tab["zyk5/UCB"]
st.markdown(
    f"""
**Der Interleaved Filter legt sich trotzdem fest**, wenn der Horizont lang genug ist: Bei 50 000 Duellen endet er in jedem der {C.LAEUFE_IF} Läufe je Welt und Variante bei einer einzigen Station und spielt sie gegen sich selbst; welche, ist von Lauf zu Lauf verschieden (jede Station kommt vor).
Beim Duell-UCB hat die meistgespielte Station in den letzten 10 % im Mittel nur {ev.prozent(ssp_u['am_ende_hauptstation'])} (Schere-Stein-Papier) bzw. {ev.prozent(zyk_u['am_ende_hauptstation'])} (fünf Stationen) der Duellplätze.
Zufallspaare liegen bei diesen Zyklen im Erwartungswert gegen jede feste Station bei Rückstand 0, weil jede Station gleich viele andere schlägt: **R_max ist kein Maß für Lernen.**
Daraus folgt kein Urteil, welches Verfahren „besser“ ist, weil es keinen Besten gibt.
"""
)

st.markdown("---")

# --- Lehren aus dem eigenen Entwurf -------------------------------------------------------------------------------------------------------------

st.subheader("🔧 Zwei Lehren aus dem eigenen Duell-UCB")
st.markdown(
    """
Das Duell-UCB ist eine **eigene Fassung** im Aufbau von [RUCB](https://arxiv.org/abs/1312.3393v2) (Zoghi, Whiteson, Munos, de Rijke; Algorithmus 1), aber mit eigenen Details: Grenzen bei 1 abgeschnitten, α = 1, Kandidat gleichverteilt, Gleichstände zufällig. Es wählt zufällig einen **Kandidaten** (eine Station, die nach ihren oberen Grenzen gegen jede
noch gewinnen könnte), dazu den Herausforderer mit der höchsten oberen Grenze gegen ihn. Zwei Kleinigkeiten ändern sein Verhalten stark.
"""
)
st.markdown("**1. Ohne Selbstduell ist der Regret linear.** Spielt der Kandidat immer gegen eine andere Station, zahlt man für jedes Duell, auch wenn man den Besten längst kennt.")
tabelle = []
for k_ in (4, 6):
    a_, b_ = tab[f"ohne_selbstduell/{k_}"], tab[f"bt_{k_}_0.5/UCB"]
    tabelle.append({"Stationen K": k_, "Ohne Selbstduell: T = 10 000": ev.ganz(ev.wert(a_, 10000)), "Ohne: T = 50 000": ev.ganz(ev.wert(a_, 50000)),
                    "Mit Selbstduell: T = 10 000": ev.ganz(ev.wert(b_, 10000)), "Mit: T = 50 000": ev.ganz(ev.wert(b_, 50000))})
st.dataframe(tabelle, hide_index=True, width="stretch")
st.markdown("**2. Die Auswahl braucht Zufall.** Wählt man Kandidat und Herausforderer stets nach dem kleinsten Index, hängt das Ergebnis davon ab, an welcher Stelle der Gewinner zufällig steht: mit dem Gewinner vorn kostet das weniger als die Zufallswahl, mit dem Gewinner hinten mehr.")
tabelle = []
for k_ in C.ARMZAHLEN:
    tabelle.append({"Stationen K": k_,
                    "Kleinster Index, Gewinner vorn": ev.ganz(ev.wert(tab[f"lage/vorn/{k_}/UCB_index"], C.TABELLE_T)), "Kleinster Index, Gewinner hinten": ev.ganz(ev.wert(tab[f"lage/hinten/{k_}/UCB_index"], C.TABELLE_T)),
                    "Zufall, Gewinner vorn": ev.ganz(ev.wert(tab[f"lage/vorn/{k_}/UCB"], C.TABELLE_T)), "Zufall, Gewinner hinten": ev.ganz(ev.wert(tab[f"lage/hinten/{k_}/UCB"], C.TABELLE_T))})
st.dataframe(tabelle, hide_index=True, width="stretch")
st.caption(f"Regret nach 50 000 Duellen, Bradley-Terry, Abstand 0,5, je {C.LAEUFE_IF} Läufe, Reihenfolge nicht gemischt. Die Demo nimmt Zufall aus einem eigenen Strom.")

st.markdown("---")

# --- Von Hand ----------------------------------------------------------------------------------------------------------------------------------

with st.expander("🧮 Beispiel von Hand: zwei Stationen, eine gewinnt immer"):
    st.markdown(
        r"""
Zwei Stationen A und B, A gewinnt **jedes** Duell (Vorteil 1/2). Horizont $T = 100$, also $\delta = 1/(T K^2) = 1/400$ und $\ln(1/\delta) = \ln 400 \approx 5{,}99$.

Der Interleaved Filter vergleicht den Kandidaten mit der anderen Station und berechnet nach $n$ Duellen die Breite $c_n = \sqrt{\ln(1/\delta)/n}$. Weil immer dieselbe Station gewinnt, ist die Siegquote 1 (oder 0),
die Entscheidung fällt, sobald $c_n < 1/2$, also $n > 4 \ln 400 \approx 23{,}97$: bei **$n = 24$** ($c_{23} = 0{,}5104$, $c_{24} = 0{,}4996$).

Jedes dieser 24 Duelle ist das Paar (A, B): Es kostet $0 + 1/2$. **Regret $24 \cdot 1/2 = 12$.** Danach spielt A gegen A, das kostet nichts, egal mit welcher Station man begonnen hat.
Der Test `tests/test_algorithm.py` rechnet das nach.
        """
    )

# --- Verwandte Demos ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🧭 Verwandte Demos")
st.markdown(
    """
* [Aktives Ranking](https://sebastianhanisch-aktives-ranking-demo.streamlit.app/): festes Budget, die ganze Rangfolge, kein Regret.
* [Nicht-Transitivität](https://sebastianhanisch-nicht-transitiv-demo.streamlit.app/): was Zyklen mit einer Rangliste machen.
* [Bradley-Terry](https://sebastianhanisch-bradley-terry-demo.streamlit.app/): das Stärkemodell, das hier die Siegwahrscheinlichkeiten liefert.
* In der Reihe davor: [Bandits mit Budget](https://sebastianhanisch-bandit-budget-demo.streamlit.app/), danach [Welches Verfahren?](https://sebastianhanisch-bandit-verfahrenswahl-demo.streamlit.app/).
"""
)

# --- Grenzen ----------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
v1 = tab["lage/vorn/16/IF2"]
h1 = tab["lage/hinten/16/IF2"]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Es gibt eine Rangfolge** (Totalordnung, starke Transitivität, Dreiecksungleichung) | Mit Gewinner, aber Kreis unter den übrigen: Der Filter fand in unserem Beispiel in allen {C.LAEUFE_IF} Läufen je Variante den Gewinner, ohne Zusage der Quelle. Ohne Gewinner: Bei genügend langem Horizont (50 000 Duelle: alle Läufe) legt er sich auf irgendeine Station fest. |
| **Die Vergleiche sind stationär und unabhängig** | Ändern sich die Vorlieben, ist nichts gemessen (siehe die Stücke der Reihe zum Wandel). |
| **Die Reihenfolge der Stationen ist egal** | Der Filter hängt leicht an ihr: bei 16 Stationen kostet IF2 {ev.ganz(ev.wert(v1, C.TABELLE_T))} mit dem Gewinner vorn und {ev.ganz(ev.wert(h1, C.TABELLE_T))} mit dem Gewinner hinten (Mittel aus {C.LAEUFE_IF} Läufen). Die Demo mischt die Reihenfolge je Lauf. |
| **Wenige Instanzen** | Gemessen sind Bradley-Terry mit gleichem Abstand, ein Viererzyklus und zwei Zyklen ohne Gewinner, K bis 16, Horizont bis 50 000 (nur die Horizontreihe des Filters bis 1 000 000). Gauß-Modell, Kontext und Copeland-Regret sind nicht untersucht. |
| **Duell-UCB** | Eigener, nicht abgestimmter Entwurf (Breitenfaktor 1); ein anderes Verfahren derselben Idee kann anders abschneiden. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/besten-per-duell-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $K$ Stationen und unbekannte Siegwahrscheinlichkeiten im Vergleich zu zweit. In jeder von $T$ Runden wählt man ein Paar und sieht nur, welche Station gewinnt. Gesucht ist eine Wahlregel, die möglichst wenig Regret sammelt, also möglichst selten schwächere Stationen antreten lässt.

| Symbol | Bedeutung |
|---|---|
| $K$, $T$ | Zahl der Stationen bzw. der Duelle |
| $P(b > b')$, $\epsilon(b, b')$ | Wahrscheinlichkeit, dass $b$ gegen $b'$ gewinnt, und ihr Vorsprung über einem Halb |
| $b^*$ | beste Station: schlägt jede andere öfter als sie verliert (Condorcet-Gewinner) |
| $b_1^{(t)}$, $b_2^{(t)}$ | die beiden Stationen des Duells in Runde $t$ |
| $R_T$ | Regret: Summe der Nachteile beider Plätze gegenüber der besten Station über $T$ Duelle |
| $\epsilon_{1,2}$ | Vorsprung der besten vor der zweitbesten Station |
| $c_n$, $\delta$ | halbe Breite des Konfidenzintervalls nach $n$ Duellen eines Paars und zugelassene Fehlerwahrscheinlichkeit |
| $U_{ij}$, $n_{ij}$ | obere Grenze des Duell-UCB für „$i$ schlägt $j$“ und Zahl der Duelle dieses Paars |
| $R_{\max}$ | Abstand zur besten festen Station, wenn es keine beste nach Condorcet gibt |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/besten-per-duell-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** $K$ Arme (Stationen) und unbekannte Siegwahrscheinlichkeiten $P(b > b') = \tfrac12 + \epsilon(b, b')$, stationär. In jeder Runde wählt man ein Paar (auch zweimal dieselbe Station). Gesucht ist eine Wahlregel mit kleinem
**starkem Regret**
$$R_T = \sum_{t=1}^{T} \big[\epsilon(b^*, b_1^{(t)}) + \epsilon(b^*, b_2^{(t)})\big],$$
wobei $b^*$ der beste Arm ist (hier: der Condorcet-Gewinner).

**Annahmen der Quelle** ([Yue, Broder, Kleinberg, Joachims, COLT 2009](https://www.cs.cornell.edu/people/tj/publications/yue_etal_09a.pdf)): eine Totalordnung $\succ$ und für $b_i \succ b_j \succ b_k$
$$\text{(3)}\ \ \epsilon_{i,k} \ge \max\{\epsilon_{i,j}, \epsilon_{j,k}\}, \qquad \text{(4)}\ \ \epsilon_{i,k} \le \epsilon_{i,j} + \epsilon_{j,k}.$$
Bradley-Terry erfüllt beide. **Algorithmus 2 und 3 (IF1, IF2):** Kandidat $\hat b$ gegen alle verbliebenen Arme im Wechsel; Intervall $\hat P \pm c_n$, $c_n = \sqrt{\ln(1/\delta)/n}$, $\delta = 1/(TK^2)$. Arme, die laut Intervall unterlegen sind, scheiden aus;
ein Arm, der $\hat b$ laut Intervall schlägt, wird neuer Kandidat (IF2 wirft dabei auch die empirisch unterlegenen hinaus). Bleibt keiner, spielt man $(\hat b, \hat b)$.
**Satz 1:** $E[R_T] = O\big(\tfrac{K \log K}{\epsilon_{1,2}} \log T\big)$ für IF1, **Satz 2:** $E[R_T] = O\big(\tfrac{K}{\epsilon_{1,2}} \log T\big)$ für IF2, **Satz 4:** untere Schranke $\Omega\big(\tfrac{K}{\epsilon}\log T\big)$: Für jedes Verfahren gibt es eine Instanz aus der dort gebauten Familie, auf der es so viel zahlt (die Schreibweise von $\epsilon$ ist im Text uneinheitlich). Diese Sätze gelten nur unter (3) und (4) und wurden hier nicht nachbewiesen.

**Duell-UCB (eigene Fassung im Aufbau von RUCB).** $U_{ij} = \min\big(1, \hat p_{ij} + \sqrt{\ln t / n_{ij}}\big)$ (ohne Duelle 1), $U_{ii} = \tfrac12$. Kandidaten: Arme mit $U_{ij} \ge \tfrac12$ gegen alle $j$ (gibt es keinen, alle); Kandidat $c$ gleichverteilt daraus, Herausforderer $d = \arg\max_{j \ne c} U_{jc}$
(Gleichstand zufällig); ist $U_{dc} < \tfrac12$, spielt $c$ gegen sich selbst.
Anders als in [RUCB](https://proceedings.mlr.press/v32/zoghi14.html) (Zoghi u. a., ICML 2014) sind die Grenzen bei 1 abgeschnitten, und es gibt keine gemerkte Menge früherer Favoriten; die Regret-Schranken der Arbeit sind für diese Fassung nicht geprüft.

**R_max (eigene Größe).** $\max_i \sum_t [\epsilon(i, b_1^{(t)}) + \epsilon(i, b_2^{(t)})]$; bei Bradley-Terry gleich dem starken Regret. Ohne Gewinner ist der Regret der Quelle nicht definiert.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

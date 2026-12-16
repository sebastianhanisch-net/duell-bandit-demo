"""End-to-end Smoke-Test via AppTest: lädt app.py, klickt jeden Button, fährt jeden Regler an seine Grenzen und jede Auswahl durch, und prüft, dass kein Python-Fehler auftritt."""

import os
from pathlib import Path

from streamlit.testing.v1 import AppTest

import dub_constants as C

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))  # unter Last (parallele Läufe) reichen 180 s nicht immer


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_and_shows_all_sections():
    at = _fresh_app()
    assert any(m.value.startswith("## 1️⃣ Ein Lauf: Interleaved Filter 2") for m in at.markdown)
    ueberschriften = [s.value for s in at.subheader]
    for teil in ("🔬", "📈", "⏳", "🔁", "🔧", "🧭", "🚧"):
        assert any(u.startswith(teil) for u in ueberschriften), teil
    assert len(at.metric) == 4 and len(at.success) >= 1 and len(at.dataframe) >= 6
    assert not at.error and not at.warning


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert set(C.PRESETS) <= set(labels) and any("Neuer Lauf" in x for x in labels)
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert len(labels) == 3
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_jede_instanz_mit_jedem_verfahren_laeuft_durch():
    at = _fresh_app()
    for instanz in range(C.INSTANZ_MIN, C.INSTANZ_MAX + 1):
        at.sidebar.selectbox(key="instanz_select").set_value(instanz).run(timeout=TIMEOUT)
        for verfahren in range(C.VERFAHREN_MIN, C.VERFAHREN_MAX + 1):
            at.sidebar.selectbox(key="verfahren_select").set_value(verfahren).run(timeout=TIMEOUT)
            assert not at.exception, (instanz, verfahren, [str(e) for e in at.exception])
            assert len(at.metric) == 4
            if instanz >= 2:                                                 # ohne Gewinner nie ein Urteil über den Regret
                assert not [s for s in at.success], (instanz, verfahren)


def test_seed_grenzen():
    for wert in (0, C.SEED_MAX):
        at = _fresh_app()
        at.sidebar.number_input(key="seed_input").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception


def test_alle_regler_zugleich_am_minimum_und_am_maximum():
    """Eckfall-Matrix (DEMO-PLAYBOOK §1d): die Kombination aller Minima und aller Maxima der Seitenleiste, je mit Bradley-Terry."""
    for kante in ("min", "max"):
        at = _fresh_app()
        for s in at.sidebar.slider:
            value = s.min if kante == "min" else s.max
            s.set_value(int(value) if isinstance(s.value, int) else value)
        at.sidebar.selectbox(key="verfahren_select").set_value(C.VERFAHREN_MIN if kante == "min" else 2)
        at.sidebar.number_input(key="seed_input").set_value(0 if kante == "min" else C.SEED_MAX)
        at.run(timeout=TIMEOUT)
        assert not at.exception, (kante, [str(e) for e in at.exception])


def test_eng_und_viele_stationen_mit_unfertiger_erkundung():
    """Der teuerste Fall: 16 Stationen, Abstand 0,1, 50 000 Duelle."""
    at = _fresh_app()
    at.sidebar.slider(key="k_slider").set_value(C.K_MAX)
    at.sidebar.slider(key="abstand_slider").set_value(C.ABSTAND_MIN)
    at.sidebar.slider(key="t_slider").set_value(C.T_MAX)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert [w.value for w in at.warning]                                      # unfertige Erkundung wird gemeldet

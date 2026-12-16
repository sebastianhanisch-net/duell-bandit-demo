"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, ausgeblendete Regler behalten ihren Wert.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Stationen und Abstand gibt es nur bei Bradley-Terry."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import dub_constants as C
import dub_presets as P
import dub_vehicle as V

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")


def _app(query=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in (query or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at.sidebar, art)(key=key)
        except KeyError:
            continue
    return None


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]


def test_jeder_regler_der_seitenleiste_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key}
    assert schluessel == set(P.SETTING_SPECS)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_ein_preset_setzt_jeden_regler_auch_den_ohne_eintrag(name):
    at = _app()
    for state_key, spec in P.SETTING_SPECS.items():
        regler = _regler(at, state_key)
        regler.set_value(spec.hi if regler.value != spec.hi else spec.lo)
    at.run()
    assert not at.exception
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    preset_key_of = {state_key: key for key, state_key in P.PRESET_KEYS.items()}
    ist_bt = C.PRESETS[name]["instanz"] == V.BT
    for state_key, spec in P.SETTING_SPECS.items():
        regler = _regler(at, state_key)
        if not ist_bt and state_key in P.KEPT:
            assert regler is None, state_key
            continue
        erwartet = C.PRESETS[name].get(preset_key_of.get(state_key), spec.default)
        assert regler.value == pytest.approx(erwartet), (name, state_key)
    assert _typen(at)[name] == "primary"


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    regler.set_value(spec.hi if regler.value != spec.hi else spec.lo).run()
    assert not at.exception
    assert "primary" not in _typen(at).values()
    name = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"


# --- Ausgeblendete Regler -----------------------------------------------------------------------------------------------------------------------

def test_stationen_und_abstand_verschwinden_und_behalten_ihren_wert():
    at = _app()
    at.sidebar.slider(key="k_slider").set_value(9)
    at.sidebar.slider(key="abstand_slider").set_value(0.3).run()
    at.sidebar.selectbox(key="instanz_select").set_value(V.SSP).run()
    assert _regler(at, "k_slider") is None and _regler(at, "abstand_slider") is None
    at.sidebar.selectbox(key="instanz_select").set_value(V.BT).run()
    assert not at.exception
    assert at.sidebar.slider(key="k_slider").value == 9 and at.sidebar.slider(key="abstand_slider").value == pytest.approx(0.3)


def test_permalink_mit_zyklus_merkt_sich_die_stationen_fuer_spaeter():
    at = _app({"instanz": "3", "k": "11", "abstand": "0.8", "t": "3000"})
    assert at.sidebar.selectbox(key="instanz_select").value == 3 and at.sidebar.slider(key="t_slider").value == 3000
    at.sidebar.selectbox(key="instanz_select").set_value(V.BT).run()
    assert at.sidebar.slider(key="k_slider").value == 11 and at.sidebar.slider(key="abstand_slider").value == pytest.approx(0.8)


def test_permalink_werte_werden_auf_die_reglergrenzen_begrenzt_und_unsinn_ignoriert():
    at = _app({"k": "99", "abstand": "nan", "t": "-5", "instanz": "abc", "seed": "7"})
    assert at.sidebar.slider(key="k_slider").value == C.K_MAX and at.sidebar.slider(key="abstand_slider").value == pytest.approx(C.DEFAULT_ABSTAND)
    assert at.sidebar.slider(key="t_slider").value == C.T_MIN and at.sidebar.number_input(key="seed_input").value == 7
    assert at.sidebar.selectbox(key="instanz_select").value == C.DEFAULT_INSTANZ


def test_die_adresszeile_spiegelt_die_einstellungen():
    at = _app()
    at.sidebar.slider(key="k_slider").set_value(8).run()
    wert = lambda x: x[0] if isinstance(x, list) else x                 # je nach Streamlit-Version Liste oder String
    assert wert(at.query_params["k"]) == "8" and wert(at.query_params["instanz"]) == "0"

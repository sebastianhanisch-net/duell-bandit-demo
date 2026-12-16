"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button.

Die Regler „Stationen“ und „Abstand“ stehen nur bei der Bradley-Terry-Instanz in der Seitenleiste. Ihre Werte liegen deshalb zusätzlich in eigenen Schlüsseln (KEPT):
Streamlit löscht den Zustand eines nicht gezeichneten Reglers, und ein Schreiben in den Regler-Schlüssel eines nicht gezeichneten Reglers führt zu auseinanderlaufender Anzeige."""

import random
from dataclasses import dataclass

import streamlit as st

import dub_constants as C
import dub_vehicle as V


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None


SETTING_SPECS = {
    "instanz_select": SettingSpec("instanz", int, C.DEFAULT_INSTANZ, C.INSTANZ_MIN, C.INSTANZ_MAX),
    "k_slider": SettingSpec("k", int, C.DEFAULT_K, C.K_MIN, C.K_MAX),
    "abstand_slider": SettingSpec("abstand", float, C.DEFAULT_ABSTAND, C.ABSTAND_MIN, C.ABSTAND_MAX),
    "verfahren_select": SettingSpec("verfahren", int, C.DEFAULT_VERFAHREN, C.VERFAHREN_MIN, C.VERFAHREN_MAX),
    "t_slider": SettingSpec("t", int, C.DEFAULT_T, C.T_MIN, C.T_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {"instanz": "instanz_select", "k": "k_slider", "abstand": "abstand_slider", "verfahren": "verfahren_select", "t": "t_slider", "seed": "seed_input"}
KEPT = {"k_slider": "k_behalten", "abstand_slider": "abstand_behalten"}      # Regler, die nur bei Bradley-Terry gezeichnet werden


def wert(state_key):
    """Aktueller Wert eines Reglers, auch wenn er gerade nicht gezeichnet ist."""
    spec = SETTING_SPECS[state_key]
    if state_key in KEPT:
        return st.session_state.get(state_key, st.session_state.get(KEPT[state_key], spec.default))
    return st.session_state.get(state_key, spec.default)


def _gerundet(x):
    """Gleitkommawerte der Regler (Abstand) auf eine Stelle, damit der Vergleich nicht an der letzten Stelle hängt."""
    return round(x, 1) if isinstance(x, float) else x


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in KEPT and state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def seed_widget(state_key):
    """Unmittelbar vor einem KEPT-Regler: seinen Zustand aus dem behaltenen Wert füllen, falls er fehlt."""
    if state_key not in st.session_state:
        st.session_state[state_key] = st.session_state.get(KEPT[state_key], SETTING_SPECS[state_key].default)


def behalten(state_key):
    """Unmittelbar nach einem KEPT-Regler: den Wert sichern."""
    st.session_state[KEPT[state_key]] = st.session_state[state_key]


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if value != value:                                        # nan
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            if state_key == "abstand_slider":
                value = round(value, 1)
            if state_key == "t_slider":
                value = int(C.T_STEP * round(value / C.T_STEP))
            st.session_state[KEPT.get(state_key, state_key)] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt JEDEN Regler: ein Preset ohne Eintrag für einen Regler meint dessen Standardwert (wie `aktives_preset`)."""
    preset = C.PRESETS[name]
    ziel_bt = preset.get("instanz", C.DEFAULT_INSTANZ) == V.BT
    for key, state_key in PRESET_KEYS.items():
        value = preset.get(key, SETTING_SPECS[state_key].default)
        if state_key in KEPT:
            st.session_state[KEPT[state_key]] = value
            if ziel_bt:
                st.session_state[state_key] = value
            else:
                st.session_state.pop(state_key, None)
        else:
            st.session_state[state_key] = value


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Stationen und Abstand zählen nur bei der Bradley-Terry-Instanz, sonst sind sie ohne Wirkung."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    ist_bt = wert("instanz_select") == V.BT
    for name, preset in C.PRESETS.items():
        if all(
            _gerundet(wert(state_key)) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
            if ist_bt or state_key not in KEPT
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)

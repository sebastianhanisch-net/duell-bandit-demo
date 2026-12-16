"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset rechnet und zeigt den beschriebenen Befund."""

import dub_algorithms as A
import dub_constants as C
import dub_evaluation as ev
import dub_presets as P
import dub_vehicle as V


def _settings(p):
    return ev.Settings(p.get("instanz", C.DEFAULT_INSTANZ), p.get("k", C.DEFAULT_K), p.get("abstand", C.DEFAULT_ABSTAND), p.get("verfahren", C.DEFAULT_VERFAHREN),
                       p.get("t", C.DEFAULT_T), p.get("seed", C.DEFAULT_SEED))


def test_every_preset_has_help_and_bradley_terry_presets_set_k_and_abstand():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert C.PRESET_HELP[name]
        kern = {"instanz", "verfahren", "t", "seed"}
        assert set(preset) == (set(P.PRESET_KEYS) if preset["instanz"] == V.BT else kern), name


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert spec.lo <= value <= spec.hi, (name, key)
        assert preset["t"] % C.T_STEP == 0, name


def test_default_preset_equals_the_default_settings():
    assert _settings(C.PRESETS[next(iter(C.PRESETS))]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert set(P.KEPT) < set(P.SETTING_SPECS)


def test_presets_sind_paarweise_verschieden():
    schluessel = [tuple(sorted((k, v) for k, v in p.items())) for p in C.PRESETS.values()]
    assert len(set(schluessel)) == len(C.PRESETS)


def test_jedes_preset_zeigt_den_beschriebenen_befund():
    namen = list(C.PRESETS)
    finden = ev.laufe(_settings(C.PRESETS[namen[0]]))
    assert finden.fertig and finden.kandidat == finden.bstar == 0 and ev.verdict_lauf(finden)[0] == "success"

    eng = C.PRESETS["Enger Abstand: nicht immer fertig"]
    z = ev.zelle_if(V.bradley_terry(eng["k"], eng["abstand"]), 2, eng["t"], C.SWEEP_LAEUFE)
    assert z["fertig"] < 1 and z["falsch_fertig"] == 0
    lauf = ev.laufe(_settings(eng))
    assert eng["seed"] == 8 and not lauf.fertig and ev.verdict_lauf(lauf)[0] == "warning"          # auch der gezeigte Lauf ist unfertig

    ucb = C.PRESETS["Viele Stationen, Duell-UCB"]
    assert ucb["verfahren"] == A.DUELL_UCB and ucb["k"] == C.K_MAX
    tab = ev.lade_tabelle()
    assert ev.wert(tab["bt_16_0.5/UCB"], 50000) > ev.wert(tab["bt_16_0.5/IF2"], 50000)

    kreis = ev.laufe(_settings(C.PRESETS["Gewinner mit Viererzyklus"]))
    assert kreis.bstar == 0 and V.annahmen_erfuellt(kreis.p) == (False, False)

    ssp = ev.laufe(_settings(C.PRESETS["Kein Bester: Schere-Stein-Papier"]))
    assert ssp.bstar is None and ssp.fertig and ev.verdict_lauf(ssp)[0] == "warning"

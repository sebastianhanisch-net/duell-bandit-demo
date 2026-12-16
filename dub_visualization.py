"""Plotly-Abbildungen (alle Achsen fest, damit das Scrollen am Telefon nicht hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go

import dub_constants as C
import dub_vehicle as V

_LAYOUT = dict(margin=dict(l=10, r=10, t=10, b=10), dragmode=False)


def _fest(fig, hoehe, **layout):
    fig.update_layout(height=hoehe, **_LAYOUT, **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _namen(k):
    return [V.BUCHSTABEN[i] for i in range(k)]


def build_praeferenz(p):
    """Präferenzmatrix: mit welcher Wahrscheinlichkeit gewinnt die Zeile gegen die Spalte."""
    k = len(p)
    text = [[("" if i == j else f"{p[i, j]:.2f}".replace(".", ",")) for j in range(k)] for i in range(k)]
    fig = go.Figure(go.Heatmap(
        z=p, x=_namen(k), y=_namen(k), zmin=0, zmax=1, colorscale="RdBu", text=text, texttemplate="%{text}" if k <= 8 else None,
        hovertemplate="%{y} gegen %{x}: %{z:.3f}<extra></extra>", colorbar=dict(title=dict(text="Sieg der Zeile", side="top"), tickvals=[0, 0.5, 1]),
    ))
    fig.update_yaxes(autorange="reversed", title="Station")
    fig.update_xaxes(title="gegen Station")
    return _fest(fig, 360)


def build_paare(paare):
    """Wie oft jedes Paar gespielt wurde (symmetrisch dargestellt), Farbe auf logarithmischer Skala."""
    k = len(paare)
    voll = paare + np.triu(paare, 1).T + np.tril(paare, -1).T
    z = np.where(voll > 0, np.log10(np.maximum(voll, 1)), np.nan)
    hoechst = max(1.0, float(np.nanmax(z)) if np.isfinite(np.nanmax(z)) else 1.0)
    ticks = list(range(0, int(np.ceil(hoechst)) + 1))
    fig = go.Figure(go.Heatmap(
        z=z, x=_namen(k), y=_namen(k), zmin=0, zmax=hoechst, colorscale="Blues", customdata=voll,
        hovertemplate="%{y} und %{x}: %{customdata} Duelle<extra></extra>",
        colorbar=dict(title=dict(text="Duelle", side="top"), tickvals=ticks, ticktext=[str(10**i) for i in ticks]),
    ))
    fig.update_yaxes(autorange="reversed", title="Station")
    fig.update_xaxes(title="Station")
    return _fest(fig, 360, plot_bgcolor="rgba(128,128,128,0.08)")


def build_zeitfaecher(grenzen, anteile, verlauf=None, t_max=None):
    """Anteil der Duellplätze je Station über die Zeit (logarithmisch), mit dem Kandidaten des Filters als Linie."""
    k = anteile.shape[0]
    x = [grenzen[i + 1] for i in range(len(grenzen) - 1)]
    fig = go.Figure(go.Heatmap(
        x=[0.8] + x, y=_namen(k), z=anteile, zmin=0, zmax=1, colorscale="Blues", customdata=np.tile(np.array(x), (k, 1)),
        hovertemplate="Station %{y}, bis Duell %{customdata}: %{z:.0%} der Duellplätze<extra></extra>",
        colorbar=dict(title=dict(text="Anteil", side="top"), tickvals=[0, 0.5, 1], ticktext=["0 %", "50 %", "100 %"]),
    ))
    if verlauf:
        tx = [max(t, 0.8) for t, _ in verlauf] + [t_max]
        ty = [V.BUCHSTABEN[a] for _, a in verlauf] + [V.BUCHSTABEN[verlauf[-1][1]]]
        fig.add_trace(go.Scatter(x=tx, y=ty, mode="lines+markers", line=dict(shape="hv", color=C.COLOR_UCB, width=3), marker=dict(size=6), name="Kandidat",
                                 hovertemplate="Kandidat ab Duell %{x}: %{y}<extra></extra>"))
    fig.update_xaxes(type="log", title="Duell (logarithmisch)")
    fig.update_yaxes(autorange="reversed", title="Station", categoryorder="array", categoryarray=_namen(k))
    return _fest(fig, 360, showlegend=bool(verlauf), legend=dict(orientation="h", y=1.08, x=0))


def build_regret(punkte, reihen, titel_y="Regret"):
    """Regretkurven über die Zeit (logarithmisch). reihen: [(Name, Farbe, Mittel, Standardfehler oder None)]."""
    fig = go.Figure()
    x = [int(v) for v in punkte]
    for name, farbe, mittel, se in reihen:
        mittel = np.asarray(mittel, dtype=float)
        if se is not None:
            se = np.asarray(se, dtype=float)
            rgb = tuple(int(farbe[i:i + 2], 16) for i in (1, 3, 5))
            fig.add_trace(go.Scatter(x=x + x[::-1], y=list(mittel + 2 * se) + list((mittel - 2 * se)[::-1]), fill="toself", fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.18)",
                                     line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=mittel, mode="lines", name=name, line=dict(color=farbe, width=2), hovertemplate="Duell %{x}: %{y:.1f}<extra>" + name + "</extra>"))
    fig.update_xaxes(type="log", title="Duell (logarithmisch)")
    fig.update_yaxes(title=titel_y, rangemode="tozero")
    return _fest(fig, 340, showlegend=True, legend=dict(orientation="h", y=1.1, x=0))


def build_armzahl(armzahlen, reihen):
    """Regret gegen K, beide Achsen logarithmisch. reihen: [(Name, Farbe, Werte)]."""
    fig = go.Figure()
    for name, farbe, werte in reihen:
        fig.add_trace(go.Scatter(x=list(armzahlen), y=list(werte), mode="lines+markers", name=name, line=dict(color=farbe, width=2), hovertemplate="K = %{x}: %{y:.0f}<extra>" + name + "</extra>"))
    fig.update_xaxes(type="log", title="Stationen K (logarithmisch)", tickvals=list(armzahlen))
    fig.update_yaxes(type="log", title="Regret nach 50 000 Duellen (logarithmisch)", tickvals=[300, 500, 1000, 2000, 4000])
    return _fest(fig, 340, showlegend=True, legend=dict(orientation="h", y=1.1, x=0))


def build_horizont(horizonte, reihen):
    """Regret des Interleaved Filters gegen den Horizont T (logarithmisch)."""
    fig = go.Figure()
    for name, farbe, mittel, se in reihen:
        fig.add_trace(go.Scatter(x=list(horizonte), y=list(mittel), mode="lines+markers", name=name, line=dict(color=farbe, width=2),
                                 error_y=dict(type="data", array=[2 * v for v in se], color=farbe), hovertemplate="T = %{x}: %{y:.0f}<extra>" + name + "</extra>"))
    fig.update_xaxes(type="log", title="Horizont T (logarithmisch)")
    fig.update_yaxes(title="Regret bis T", rangemode="tozero")
    return _fest(fig, 300, showlegend=True, legend=dict(orientation="h", y=1.1, x=0))

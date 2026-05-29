from __future__ import annotations

import plotly.graph_objects as go

from DashboardB.ui.theme import Theme


def apply_plot_theme(fig: go.Figure, theme: Theme, height: int = 480) -> go.Figure:
    t = theme.t
    fig.update_layout(
        height=height,
        margin=dict(t=54, b=44, l=54, r=28),
        plot_bgcolor=t["surface"],
        paper_bgcolor=t["surface"],
        font=dict(family="Inter, sans-serif", size=13, color=t["text"]),
        title_font=dict(size=16, color=t["text"]),
        xaxis=dict(gridcolor=t["grid"], showgrid=True, zeroline=False, color=t["muted"]),
        yaxis=dict(gridcolor=t["grid"], showgrid=True, zeroline=False, color=t["muted"]),
        legend=dict(font=dict(color=t["muted"])),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["border"], font_size=13, font_color=t["text"]),
    )
    return fig


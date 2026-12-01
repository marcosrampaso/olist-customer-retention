"""Draw the Olist portfolio cover from aggregate routes and IBGE state shapes."""

import argparse
import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Polygon


PAPER = "#edf2ef"
INK = "#122e3e"
ACCENT = "#145b5f"

# Approximate state anchors for schematic connections, in longitude/latitude.
ANCHORS = {
    "SP": ("35", (-48.5, -22.1), (-50.35, -21.9)),
    "RJ": ("33", (-42.5, -22.1), (-41.55, -23.4)),
    "MG": ("31", (-44.8, -18.2), (-43.6, -18.1)),
    "BA": ("29", (-41.7, -12.1), (-40.8, -11.75)),
    "RS": ("43", (-53.3, -30.1), (-56.2, -29.0)),
    "SC": ("42", (-50.0, -27.1), (-48.8, -27.4)),
}


def render(routes_file, boundaries_file, output):
    routes = pd.read_csv(routes_file)
    selected = routes.loc[routes["seller_state"].eq("SP") & routes["customer_state"].isin(ANCHORS.keys() - {"SP"})]
    featured = selected.loc[selected["customer_state"].eq("RJ")].iloc[0]
    shapes = json.loads(boundaries_file.read_text())["features"]

    fig = Figure(figsize=(9, 5.625), facecolor=PAPER)
    ax = fig.add_axes([0.40, 0.046, 0.57, 0.90], facecolor=PAPER)
    ax.set_xlim(-75.6, -31.8)
    ax.set_ylim(-35.0, 6.2)
    ax.set_aspect(1.08)
    ax.set_axis_off()

    for lon in range(-75, -29, 5):
        ax.axvline(lon, color="#dae4df", linewidth=.45, zorder=0)
    for lat in range(-35, 7, 5):
        ax.axhline(lat, color="#dae4df", linewidth=.45, zorder=0)

    active = {ANCHORS[state][0] for state in (*selected["customer_state"], "SP")}
    for shape in shapes:
        properties = shape["properties"]
        if properties["kind"] != "state":
            continue
        geometry = shape["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        color = "#a3c6ba" if properties["code"] in active else "#d4e1da"
        for rings in polygons:
            ax.add_patch(Polygon(rings[0], facecolor=color, edgecolor="#f0f5f1", linewidth=.65, zorder=1))

    origin = ANCHORS["SP"][1]
    for route in selected.itertuples():
        state = route.customer_state
        _, target, _ = ANCHORS[state]
        highlighted = state == "RJ"
        ax.add_patch(FancyArrowPatch(
            origin, target, connectionstyle="arc3,rad=.16", arrowstyle="-",
            color=ACCENT if highlighted else "#518387", linewidth=2.25 if highlighted else 1.2,
            alpha=1 if highlighted else .75, zorder=3 if highlighted else 2,
        ))

    for state in (*selected["customer_state"], "SP"):
        _, point, label_position = ANCHORS[state]
        ax.scatter(*point, s=33 if state == "SP" else 19, color=ACCENT, edgecolor=PAPER, linewidth=.7, zorder=4)
        ax.text(*label_position, state, fontsize=8.5, weight="bold", color=INK, zorder=5)

    fig.text(.065, .845, "OLIST  /  BRAZIL", color=ACCENT, fontsize=11, weight="bold")
    fig.text(.060, .704, "Delivery", color=INK, fontsize=39, weight="bold")
    fig.text(.060, .583, "routes", color=INK, fontsize=39, weight="bold")
    fig.add_artist(FancyArrowPatch((.065, .477), (.335, .477), transform=fig.transFigure, color="#a3bdb5", arrowstyle="-", linewidth=.9))
    fig.text(.060, .354, f"{featured['late_orders']:,}", color=ACCENT, fontsize=33, weight="bold")
    fig.text(.065, .238, "Late deliveries on the\nSão Paulo → Rio de Janeiro route", color=INK, fontsize=11.5, linespacing=1.48)
    fig.text(.065, .092, "ORDERS PLACED FEB 2017–JUN 2018", color="#415e62", fontsize=7.5, weight="bold")
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, default=Path("results/marketplace/delivery_routes.csv"))
    parser.add_argument("--boundaries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.routes, args.boundaries, args.output)

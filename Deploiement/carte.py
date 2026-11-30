"""Carte statique et hors ligne des scores par lieu."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def creer_carte(predictions: pd.DataFrame, boundary_path: Path):
    """Retourne une figure matplotlib sans fond de carte chargé sur Internet."""
    grouped = predictions.groupby(["lon_c", "lat_c"], as_index=False).agg(
        score_moyen=("score_modele", "mean"), observations=("score_modele", "size")
    )
    boundary = json.loads(boundary_path.read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(10, 7))
    all_x, all_y = [], []
    for feature in boundary["features"]:
        geometry = feature["geometry"]
        polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
        for polygon in polygons:
            if not polygon:
                continue
            ring = polygon[0]
            xs = [point[0] for point in ring]
            ys = [point[1] for point in ring]
            all_x.extend(xs)
            all_y.extend(ys)
            ax.fill(xs, ys, facecolor="#f4efe6", edgecolor="#81786b", linewidth=0.8, zorder=1)
    dots = ax.scatter(
        grouped.lon_c, grouped.lat_c, c=grouped.score_moyen, cmap="YlOrRd",
        vmin=0, vmax=1, s=18 + grouped.observations * 5, alpha=0.8,
        edgecolors="white", linewidths=0.35, zorder=2,
    )
    fig.colorbar(dots, ax=ax, label="Score moyen du modèle (0 à 1)")
    ax.set_xlim(min(all_x) - 0.5, max(all_x) + 0.5)
    ax.set_ylim(min(all_y) - 0.5, max(all_y) + 0.5)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Score moyen par lieu dans le test 2025")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    return fig

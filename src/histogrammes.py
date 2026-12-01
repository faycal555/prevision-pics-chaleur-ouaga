"""Figure 1 (tâche T4) : distribution de chaque variable.

Usage : python src/histogrammes.py
Lit data/processed/nasa_power_propre.csv (produit par src/nettoyage.py)
et écrit reports/figures/fig1_histogrammes.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
PROPRE = RACINE / "data" / "processed" / "nasa_power_propre.csv"
SORTIE = RACINE / "reports" / "figures" / "fig1_histogrammes.png"

UNITES = {"T2M": "Température moyenne (°C)", "T2M_MAX": "Température maximale (°C)",
          "T2M_MIN": "Température minimale (°C)", "RH2M": "Humidité relative (%)",
          "WS2M": "Vent à 2 m (m/s)", "PRECTOTCORR": "Précipitations (mm/jour)"}


def main():
    df = pd.read_csv(PROPRE, parse_dates=["date"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (var, libelle) in zip(axes.flat, UNITES.items()):
        ax.hist(df[var].dropna(), bins=50, color="#2C6E96")
        ax.set_title(var)
        ax.set_xlabel(libelle)
        ax.set_ylabel("Nombre de jours")
        ax.grid(alpha=0.3)
    fig.suptitle("Distribution des variables, Ouagadougou 1981-2025 (NASA POWER)")
    fig.tight_layout()
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SORTIE, dpi=110)
    plt.close(fig)
    print(f"Écrit : {SORTIE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()

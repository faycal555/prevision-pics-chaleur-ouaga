"""API de prévision (jalon J7). Lancer : uvicorn src.api:app   (depuis la racine du dépôt)
Documentation interactive : http://127.0.0.1:8000/docs
"""
import csv
import os
import sys
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prevision as pv



class Observation(BaseModel):
    date: date
    T2M: float = Field(ge=pv.PLAGES["T2M"][0], le=pv.PLAGES["T2M"][1], description="température moyenne à 2 m (°C)")
    T2M_MAX: float = Field(ge=pv.PLAGES["T2M_MAX"][0], le=pv.PLAGES["T2M_MAX"][1], description="température maximale (°C)")
    T2M_MIN: float = Field(ge=pv.PLAGES["T2M_MIN"][0], le=pv.PLAGES["T2M_MIN"][1], description="température minimale (°C)")
    RH2M: float = Field(ge=0, le=100, description="humidité relative (%)")
    WS2M: float = Field(ge=pv.PLAGES["WS2M"][0], le=pv.PLAGES["WS2M"][1], description="vent à 2 m (m/s)")
    PRECTOTCORR: float = Field(ge=0, le=pv.PLAGES["PRECTOTCORR"][1], description="précipitations (mm/jour)")

    @model_validator(mode="after")
    def max_superieur_min(self):
        if self.T2M_MAX < self.T2M_MIN:
            raise ValueError("T2M_MAX doit être supérieure ou égale à T2M_MIN")
        return self


class Requete(BaseModel):
    observations: list[Observation] = Field(min_length=8, max_length=60, description="au moins 8 jours consécutifs, jusqu'au jour t")
    horizons: list[int] | None = Field(default=None, description="horizons voulus (1 à 7) ; par défaut tous")

    @field_validator("horizons")
    @classmethod
    def horizons_valides(cls, h):
        if h is not None and (not h or any(x < 1 or x > 7 for x in h)):
            raise ValueError("les horizons doivent être des entiers de 1 à 7")
        return h

    @model_validator(mode="after")
    def dates_consecutives(self):
        d = [o.date for o in self.observations]
        if any((b - a) != timedelta(days=1) for a, b in zip(d, d[1:])):
            raise ValueError("les dates doivent être croissantes et consécutives (un jour d'écart exactement)")
        return self


@asynccontextmanager
async def lifespan(app):
    app.state.art = pv.charger_artefacts()
    yield


app = FastAPI(title="Prévision des pics de chaleur à Ouagadougou", version="1.0",
              description="Outil pédagogique (projet intégrateur M1 IA, équipe Bangré). Pas un bulletin météo officiel.", lifespan=lifespan)


def journaliser(derniere_date, previsions):
    """Garde une trace de chaque prévision pour la surveillance (src/surveillance.py). Aucune donnée personnelle."""
    logs = Path(os.environ.get("PREVISION_LOGS", pv.RACINE / "logs"))
    logs.mkdir(parents=True, exist_ok=True)
    fichier = logs / "requetes.csv"
    neuf = not fichier.exists()
    with open(fichier, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if neuf:
            w.writerow(["horodatage", "derniere_date", "horizon", "date_cible", "tmax_prevue_c", "alerte_pic"])
        for p in previsions:
            w.writerow([datetime.now().isoformat(timespec="seconds"), derniere_date, p["horizon"], p["date_cible"], p["tmax_prevue_c"], p["alerte_pic"]])


@app.get("/sante")
def sante():
    return {"statut": "ok"}


@app.get("/fiche")
def fiche():
    return app.state.art.fiche


@app.post("/prevision")
def prevision(req: Requete):
    import pandas as pd
    hist = pd.DataFrame([o.model_dump() for o in req.observations])
    hist["date"] = pd.to_datetime(hist["date"]); hist = hist.set_index("date")
    try:
        prev = pv.prevoir(hist, app.state.art, req.horizons)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))
    journaliser(str(hist.index[-1].date()), prev)
    return {"derniere_observation": str(hist.index[-1].date()), "previsions": prev,
            "avertissement": "Outil pédagogique. Erreur moyenne attendue : voir erreur_moyenne_attendue_c (mesurée sur 2021-2025)."
                             + (" Prévision invraisemblable détectée : ne pas l'utiliser." if not all(p["plausible"] for p in prev) else "")}

"""Pipelines et modèles communs (jalons J6 et J7).

Ce module est importé à l'entraînement ET au service (API, interface) : le modèle sauvegardé
fait référence à la classe ModeleAnomalie définie ici.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

GRAINE = 42


def preparation(cols):
    """Imputation par la médiane puis mise à l'échelle : apprises dans le pipeline, jamais avant."""
    return ColumnTransformer([("num", Pipeline([("trous", SimpleImputer(strategy="median")),
                                                ("echelle", StandardScaler())]), list(cols))])


class ModeleAnomalie(BaseEstimator, RegressorMixin):
    """Prédit l'écart à la climatologie du jour visé, puis le rajoute.

    La cible n'est plus « T2M_MAX(t+h) » mais « T2M_MAX(t+h) − climatologie(t+h) ».
    Le modèle n'a plus à apprendre le cycle saisonnier, déjà connu à l'avance.
    """

    def __init__(self, pipeline, col_clim="clim_cible"):
        self.pipeline = pipeline
        self.col_clim = col_clim

    def fit(self, X, y):
        self.pipeline_ = clone(self.pipeline).fit(X, np.asarray(y) - X[self.col_clim].values)
        return self

    def predict(self, X):
        return self.pipeline_.predict(X) + X[self.col_clim].values


def construire(nom, cols):
    """Fabrique un pipeline à partir de son nom. Graine fixée partout."""
    prep = preparation(cols)
    if nom == "ridge":
        return Pipeline([("prep", prep), ("modele", Ridge(alpha=1.0))])
    if nom == "boosting":
        return Pipeline([("prep", prep), ("modele", HistGradientBoostingRegressor(random_state=GRAINE))])
    if nom == "boosting_anomalie":
        return ModeleAnomalie(Pipeline([("prep", prep), ("modele", HistGradientBoostingRegressor(random_state=GRAINE))]))
    if nom == "ridge_anomalie":
        return ModeleAnomalie(Pipeline([("prep", prep), ("modele", Ridge(alpha=1.0))]))
    if nom == "mlp":
        return Pipeline([("prep", prep), ("modele", MLPRegressor(hidden_layer_sizes=(64, 32), learning_rate_init=0.01,
                                                                  max_iter=2000, random_state=GRAINE))])
    if nom == "classif_logistique":
        return Pipeline([("prep", prep), ("modele", LogisticRegression(class_weight="balanced", max_iter=3000))])
    if nom == "classif_boosting":
        return Pipeline([("prep", prep), ("modele", HistGradientBoostingClassifier(class_weight="balanced", random_state=GRAINE))])
    raise ValueError(f"Modèle inconnu : {nom}")

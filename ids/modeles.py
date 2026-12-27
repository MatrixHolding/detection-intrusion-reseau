"""Les huit modèles, derrière la même interface : `ajuster`, `score` (0 = normal), `familles`."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
import xgboost as xgb
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from ids.reglages import GRILLES, NOMS  # noqa: F401

FILS = 10         # arbres
FILS_RESEAU = 1   # réseaux : un seul fil, le calcul est alors le même à chaque passe
LOT, PAS = 4096, 2e-3


class Echelle:
    """Logarithme signé puis centrage : les variables vont de quelques unités à des millions."""

    def ajuster(self, X: np.ndarray) -> "Echelle":
        Z = self._log(X)
        self.moyenne, self.ecart = Z.mean(0, dtype=np.float64), Z.std(0, dtype=np.float64)
        self.ecart[self.ecart < 1e-6] = 1.0
        return self

    @staticmethod
    def _log(X: np.ndarray) -> np.ndarray:
        return np.sign(X) * np.log1p(np.abs(X))

    def appliquer(self, X: np.ndarray) -> np.ndarray:
        return np.clip((self._log(X) - self.moyenne) / self.ecart, -10, 10).astype(np.float32)


class Classifieur:
    """Base des modèles supervisés : ils rendent une probabilité par famille."""

    supervise = True

    def proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, X: np.ndarray) -> np.ndarray:
        """Probabilité que le flux soit une attaque, toutes familles confondues."""
        return 1.0 - self.proba(X)[:, 0]


class SkClassifieur(Classifieur):
    """Enveloppe d'un modèle scikit-learn ; les classes absentes de l'entraînement ont une probabilité nulle."""

    def __init__(self, modele, n_classes: int, echelle: bool = False):
        self.modele, self.n, self.echelle = modele, n_classes, Echelle() if echelle else None

    def ajuster(self, X, y, Xv=None, yv=None):
        self.modele.fit(self.echelle.ajuster(X).appliquer(X) if self.echelle else X, y)
        return self

    def proba(self, X):
        p = np.zeros((len(X), self.n), np.float32)
        p[:, self.modele.classes_] = self.modele.predict_proba(self.echelle.appliquer(X) if self.echelle else X)
        return p

    def enregistrer(self, dossier: Path):
        joblib.dump(self, dossier / "modele.joblib", compress=3)


class Boosting(Classifieur):
    """XGBoost, arrêté quand la validation ne progresse plus."""

    def __init__(self, n_classes: int, graine: int = 0, profondeur: int = 8, pas: float = 0.15, tours: int = 400):
        self.n, self.tours = n_classes, tours
        self.params = {"objective": "multi:softprob", "tree_method": "hist", "max_depth": profondeur, "eta": pas,
                       "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 2, "seed": graine,
                       "nthread": FILS, "eval_metric": "mlogloss"}

    def ajuster(self, X, y, Xv=None, yv=None, poids=None):
        self.presentes = np.unique(y)
        rang = np.full(self.n, -1)
        rang[self.presentes] = np.arange(len(self.presentes))
        d = xgb.QuantileDMatrix(X, rang[y], weight=poids, nthread=FILS)
        suivi = []
        if Xv is not None:
            connus = np.isin(yv, self.presentes)
            suivi = [(xgb.QuantileDMatrix(Xv[connus], rang[yv[connus]], ref=d, nthread=FILS), "validation")]
        self.arbres = xgb.train(self.params | {"num_class": len(self.presentes)}, d, self.tours, evals=suivi,
                                early_stopping_rounds=20 if suivi else None, verbose_eval=False)
        if suivi:
            self.arbres = self.arbres[: self.arbres.best_iteration + 1]
        return self

    def proba(self, X):
        p = np.zeros((len(X), self.n), np.float32)
        p[:, self.presentes] = self.arbres.inplace_predict(X)
        return p

    def raisons(self, X: np.ndarray, famille: np.ndarray) -> np.ndarray:
        """Part de chaque variable dans le choix de la famille annoncée (valeurs de Shapley exactes des arbres)."""
        c = self.arbres.predict(xgb.DMatrix(X), pred_contribs=True, strict_shape=True)
        rang = np.searchsorted(self.presentes, famille)
        return c[np.arange(len(X)), rang, :-1] - c[:, 0, :-1]

    def enregistrer(self, dossier: Path):
        self.arbres.save_model(dossier / "arbres.ubj")
        (dossier / "arbres.json").write_text(json.dumps({"n": self.n, "presentes": self.presentes.tolist()}), encoding="utf-8")

    @classmethod
    def relire(cls, dossier: Path) -> "Boosting":
        m = cls(json.loads((dossier / "arbres.json").read_text(encoding="utf-8"))["n"])
        m.presentes = np.array(json.loads((dossier / "arbres.json").read_text(encoding="utf-8"))["presentes"])
        m.arbres = xgb.Booster(model_file=dossier / "arbres.ubj")
        m.arbres.set_param({"nthread": FILS})
        return m


def _reseau(tailles: list[int], abandon: float = 0.0) -> nn.Sequential:
    couches: list[nn.Module] = []
    for a, b in zip(tailles[:-2], tailles[1:-1]):
        couches += [nn.Linear(a, b), nn.ReLU()] + ([nn.Dropout(abandon)] if abandon else [])
    return nn.Sequential(*couches, nn.Linear(tailles[-2], tailles[-1]))


def _entrainer(reseau, X, cible, perte, Xv, ciblev, graine, epoques) -> list[float]:
    """Boucle commune aux deux réseaux : Adam, lots mélangés, on garde la meilleure époque de validation."""
    alea = torch.Generator().manual_seed(graine)
    optimiseur = torch.optim.Adam(reseau.parameters(), lr=PAS)
    meilleur, etat, attente, journal = np.inf, None, 0, []
    for _ in range(epoques):
        reseau.train()
        for i in torch.randperm(len(X), generator=alea).split(LOT):
            optimiseur.zero_grad(set_to_none=True)
            perte(reseau(X[i]), cible[i]).backward()
            optimiseur.step()
        reseau.eval()
        with torch.no_grad():
            v = float(np.average([float(perte(reseau(a), b)) for a, b in zip(Xv.split(65536), ciblev.split(65536))],
                                 weights=[len(a) for a in Xv.split(65536)]))
        journal.append(v)
        if v < meilleur - 1e-5:
            meilleur, attente = v, 0
            etat = {k: t.clone() for k, t in reseau.state_dict().items()}
        elif (attente := attente + 1) >= 3:
            break
    reseau.load_state_dict(etat)
    return journal


class Neurones(Classifieur):
    """Réseau dense, de la famille du DNN de Vinayakumar et al. (2019)."""

    def __init__(self, n_classes: int, graine: int = 0, couches=(256, 128, 64), epoques: int = 25):
        self.n, self.graine, self.couches, self.epoques = n_classes, graine, tuple(couches), epoques

    def ajuster(self, X, y, Xv=None, yv=None):
        torch.manual_seed(self.graine)
        torch.set_num_threads(FILS_RESEAU)
        self.echelle = Echelle().ajuster(X)
        connus = np.isin(yv, np.unique(y))
        self.reseau = _reseau([X.shape[1], *self.couches, self.n], 0.1)
        t = lambda a: torch.from_numpy(a)
        self.journal = _entrainer(self.reseau, t(self.echelle.appliquer(X)), t(y.astype(np.int64)),
                                  nn.CrossEntropyLoss(), t(self.echelle.appliquer(Xv[connus])),
                                  t(yv[connus].astype(np.int64)), self.graine, self.epoques)
        return self

    def proba(self, X):
        self.reseau.eval()
        with torch.no_grad():
            blocs = [torch.softmax(self.reseau(torch.from_numpy(self.echelle.appliquer(X[i:i + 65536]))), 1).numpy()
                     for i in range(0, len(X), 65536)]
        return np.concatenate(blocs) if blocs else np.zeros((0, self.n), np.float32)

    def enregistrer(self, dossier: Path):
        joblib.dump(self, dossier / "modele.joblib", compress=3)


class Isolation:
    """Isolation Forest apprise sur le trafic normal seul."""

    supervise = False

    def __init__(self, graine: int = 0, echantillon: int = 4096):
        self.modele = IsolationForest(n_estimators=200, max_samples=echantillon, random_state=graine, n_jobs=FILS)

    def ajuster(self, X, y, Xv=None, yv=None):
        self.modele.fit(X[y == 0])
        return self

    def score(self, X):
        return -self.modele.score_samples(X)

    def enregistrer(self, dossier: Path):
        joblib.dump(self, dossier / "modele.joblib", compress=3)


class AutoEncodeur:
    """Réseau qui apprend à recopier le trafic normal ; ce qu'il recopie mal est inhabituel."""

    supervise = False

    def __init__(self, graine: int = 0, goulot: int = 12, epoques: int = 25):
        self.graine, self.goulot, self.epoques = graine, goulot, epoques

    def ajuster(self, X, y, Xv=None, yv=None):
        torch.manual_seed(self.graine)
        torch.set_num_threads(FILS_RESEAU)
        self.echelle = Echelle().ajuster(X[y == 0])
        a, v = (torch.from_numpy(self.echelle.appliquer(M)) for M in (X[y == 0], Xv[yv == 0]))
        self.tailles = [X.shape[1], 48, self.goulot, 48, X.shape[1]]
        self.reseau = _reseau(self.tailles)
        self.journal = _entrainer(self.reseau, a, a, nn.MSELoss(), v, v, self.graine, self.epoques)
        return self

    def score(self, X):
        """Erreur de reconstruction moyenne du flux, en logarithme."""
        self.reseau.eval()
        blocs = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                z = torch.from_numpy(self.echelle.appliquer(X[i:i + 65536]))
                blocs.append(((self.reseau(z) - z) ** 2).mean(1).numpy())
        return np.log10(np.concatenate(blocs) + 1e-6) if blocs else np.zeros(0, np.float32)

    def enregistrer(self, dossier: Path):
        torch.save({"reseau": self.reseau.state_dict(), "tailles": self.tailles,
                    "moyenne": torch.from_numpy(self.echelle.moyenne), "ecart": torch.from_numpy(self.echelle.ecart)},
                   dossier / "autoencodeur.pt")

    @classmethod
    def relire(cls, dossier: Path) -> "AutoEncodeur":
        d = torch.load(dossier / "autoencodeur.pt", weights_only=True)
        m = cls()
        m.tailles, m.echelle = d["tailles"], Echelle()
        m.echelle.moyenne, m.echelle.ecart = d["moyenne"].numpy(), d["ecart"].numpy()
        m.reseau = _reseau(m.tailles)
        m.reseau.load_state_dict(d["reseau"])
        return m


def creer(nom: str, n_classes: int, graine: int = 0, **reglage):
    if nom == "plancher":
        return SkClassifieur(DummyClassifier(strategy="prior"), n_classes)
    if nom == "logistique":
        return SkClassifieur(LogisticRegression(max_iter=150, random_state=graine, **reglage), n_classes, echelle=True)
    if nom == "arbre":
        return SkClassifieur(DecisionTreeClassifier(random_state=graine, min_samples_leaf=2, **reglage), n_classes)
    if nom == "foret":
        return SkClassifieur(RandomForestClassifier(n_estimators=150, n_jobs=FILS, random_state=graine, max_samples=0.5, **reglage), n_classes)
    if nom == "xgboost":
        return Boosting(n_classes, graine, **reglage)
    if nom == "neurones":
        return Neurones(n_classes, graine, **reglage)
    if nom == "isolation":
        return Isolation(graine, **reglage)
    if nom == "autoencodeur":
        return AutoEncodeur(graine, **reglage)
    raise KeyError(nom)

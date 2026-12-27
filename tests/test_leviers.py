"""Le réglage des leviers : ce qu'il regarde, ce qu'il choisit, et ce qu'il n'a pas le droit de voir."""

import json

import numpy as np
import pandas as pd
import pytest

from ids import decoupage, leviers, seuils
from ids.mesures import HEURE


class Notes:
    """Un faux modèle : le score de chaque flux est écrit dans la première colonne de ses variables."""

    supervise = True

    def __init__(self, colonne: int):
        self.colonne = colonne

    def score(self, X):
        return X[:, self.colonne]


@pytest.fixture
def jeu():
    """Dix heures de trafic : 5 000 normaux et 1 000 attaques, dans l'ordre du temps, sur une seule journée."""
    alea = np.random.default_rng(5)
    n, a = 5000, 1000
    y = np.r_[np.zeros(n, int), np.full(a, 1)]
    ts = np.r_[np.linspace(0, 10 * HEURE, n), np.linspace(2 * HEURE, 9 * HEURE, a)].astype("int64")
    # colonne 0 : XGBoost ; 1 : poids 5, meilleur ; 2 : poids 20, pire ; 3 : étrangeté
    normal, attaque = alea.beta(1, 12, n), alea.beta(4, 2, a)
    X = np.zeros((n + a, 4), np.float32)
    X[:, 0] = np.r_[normal, attaque]
    X[:, 1] = np.r_[normal * 0.8, attaque]
    X[:, 2] = np.r_[normal, attaque * 0.7]
    X[:, 3] = np.r_[alea.normal(0, 1, n), alea.normal(5, 1, a)]
    infos = pd.DataFrame({"ts": ts, "fin": ts, "jour": pd.Categorical(["lundi"] * (n + a)), "etiquette": pd.Categorical(np.where(y, "Portscan", "BENIGN")),
                          "src": "10.0.0.1", "dst": "10.0.0.2"})
    return X, y, infos


@pytest.fixture
def modeles(monkeypatch, tmp_path):
    colonnes = {"xgboost": 0, "xgboost-poids5": 1, "xgboost-poids20": 2, "autoencodeur": 3}
    monkeypatch.setattr(leviers, "dossier", lambda e, nom, g: nom)
    monkeypatch.setattr(leviers.Boosting, "relire", staticmethod(lambda nom: Notes(colonnes[nom])))
    monkeypatch.setattr(leviers.AutoEncodeur, "relire", staticmethod(lambda nom: Notes(colonnes[nom])))
    monkeypatch.setattr(leviers, "REGLAGES", tmp_path / "leviers_validation.json")
    return tmp_path


def test_regler_tient_le_budget_et_choisit_le_meilleur_poids(jeu, modeles):
    b = leviers.regler(jeu)["graines"][0]
    etapes = b["etapes"]
    assert etapes["reference"]["reglage"] == {"poids": 1, "seuil": 0.5}
    assert etapes["difficiles"]["reglage"]["poids"] == 5 == min((1, 5, 20), key=lambda w: b["manquees_par_poids"][str(w)])
    for nom in ("seuil", "difficiles", "avis"):
        assert etapes[nom]["validation"]["fausses_par_heure"] <= leviers.BUDGET
    assert json.loads((modeles / "leviers_validation.json").read_text(encoding="utf-8"))["graines"]["0"]["etapes"]["seuil"]["reglage"] == etapes["seuil"]["reglage"]


def test_regler_ne_lit_que_la_validation(jeu, modeles):
    """Le test et l'entraînement peuvent dire n'importe quoi : le réglage ne bouge pas."""
    X, y, infos = jeu
    avant = leviers.regler(jeu)
    X2 = X.copy()
    X2[decoupage.chronologique(infos, y) != decoupage.VALIDATION] = 0.77
    assert leviers.regler((X2, y, infos)) == avant


def test_mesurer_contre_un_compte_a_la_main():
    minute = HEURE // 60
    y = np.array([0, 0, 0, 0, 1, 1])
    infos = pd.DataFrame({"ts": np.array([0, 10, 20 * minute, 120 * minute, 30 * minute, 31 * minute]), "jour": "lundi", "src": list("aaabcc"), "dst": "z"})
    r = leviers.mesurer(np.array([0.9, 0.8, 0.1, 0.7, 0.9, 0.2]), None, y != 0, y, infos, {"seuil": 0.5})
    # trois normaux signalés en deux heures ; les deux premiers, même source à 10 µs, n'en font qu'un une fois groupés
    assert (r["heures"], r["fausses"], r["fausses_par_heure"], r["groupees"], r["groupees_par_heure"]) == (2.0, 3, 1.5, 2, 1.0)
    assert r["manquees"] == 1 and r["rappel"] == 0.5 and r["rappel_par_famille"]["Balayage"] == [1, 2]


def test_plis_chronologiques_se_suivent():
    ts = np.arange(30)[::-1].copy()
    infos = pd.DataFrame({"ts": ts, "jour": "lundi", "etiquette": ["a"] * 15 + ["b"] * 15})
    role = np.zeros(30, int)
    role[[0, 20]] = decoupage.TEST
    pli = leviers.plis_chronologiques(infos, np.zeros(30), role)
    assert pli[[0, 20]].tolist() == [-1, -1]
    for e in ("a", "b"):
        i = np.flatnonzero((infos.etiquette == e) & (role == 0))
        assert (np.diff(pli[i[np.argsort(ts[i])]]) >= 0).all() and set(pli[i]) == {0, 1, 2}


def test_un_normal_difficile_est_note_par_un_modele_qui_ne_l_a_pas_vu(monkeypatch):
    vus = []

    class Faux:
        def ajuster(self, X, y, Xv, yv, **_):
            self.connus = set(X[:, 0])
            return self

        def score(self, X):
            vus.append(self.connus & set(X[:, 0]))
            return np.where(X[:, 0] % 10 == 0, 0.9, 0.0)

    monkeypatch.setattr(leviers, "creer", lambda *a, **k: Faux())
    monkeypatch.setattr(leviers, "_reglage", dict)
    n = 90
    infos = pd.DataFrame({"ts": np.arange(n), "jour": "lundi", "etiquette": "x"})
    y, role = (np.arange(n) % 20 == 0).astype(int), np.where(np.arange(n) < 80, decoupage.ENTRAINEMENT, decoupage.VALIDATION)
    dur = leviers.normaux_difficiles(np.arange(n, dtype=float)[:, None], y, infos, role)
    assert vus == [set(), set(), set()]
    assert np.flatnonzero(dur).tolist() == [10, 30, 50, 70]  # multiples de dix, normaux, dans l'entraînement


def test_le_seuil_du_budget_ne_depasse_jamais_le_compte():
    notes = np.repeat(np.float32([0.1, 0.5, 0.9]), 40)
    for budget in (0, 1, 39, 40, 41, 80, 119):
        s = seuils.seuil_budget(notes, 1.0, budget)
        assert (notes >= s).sum() <= budget

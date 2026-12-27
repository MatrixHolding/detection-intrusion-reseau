"""Chaque modèle s'entraîne, se relit depuis le disque et rend alors exactement les mêmes scores."""

import joblib
import numpy as np
import pytest

from ids.modeles import NOMS, AutoEncodeur, Boosting, Echelle, creer
from ids.variables import CLASSES

RAPIDE = {"xgboost": {"profondeur": 3, "tours": 8}, "neurones": {"couches": (16,), "epoques": 2}, "autoencodeur": {"epoques": 2},
          "isolation": {"echantillon": 64}, "arbre": {"max_depth": 4}, "logistique": {"C": 1.0}, "foret": {"min_samples_leaf": 5}, "plancher": {}}


@pytest.fixture(scope="module")
def jeu(flux_fabriques):
    X, y = flux_fabriques
    y = y.copy()
    y[np.flatnonzero(y)[::3]] = CLASSES.index("Botnet")  # trois familles présentes sur neuf
    i = np.random.default_rng(1).permutation(len(X))
    return X[i[:600]], y[i[:600]], X[i[600:]], y[i[600:]]


def relire(nom, dossier):
    if nom == "xgboost":
        return Boosting.relire(dossier)
    return AutoEncodeur.relire(dossier) if nom == "autoencodeur" else joblib.load(dossier / "modele.joblib")


@pytest.mark.parametrize("nom", NOMS)
def test_relu_depuis_le_disque_memes_scores(nom, jeu, tmp_path):
    X, y, Xv, yv = jeu
    m = creer(nom, len(CLASSES), 0, **RAPIDE[nom]).ajuster(X, y, Xv, yv)
    m.enregistrer(tmp_path)
    s = m.score(Xv)
    assert np.array_equal(relire(nom, tmp_path).score(Xv), s)
    assert s.shape == yv.shape and np.isfinite(s).all()
    if m.supervise:
        p = m.proba(Xv)
        absentes = np.setdiff1d(np.arange(len(CLASSES)), y)
        assert p.shape == (len(Xv), len(CLASSES)) and np.allclose(p.sum(1), 1, atol=1e-5)
        if nom != "neurones":  # le réseau garde une sortie pour chaque famille, les autres ignorent les absentes
            assert not p[:, absentes].any()
    if nom not in ("plancher",):
        assert s[yv != 0].mean() > s[yv == 0].mean()


@pytest.mark.parametrize("nom", ["xgboost", "neurones", "autoencodeur", "foret"])
def test_meme_graine_memes_scores(nom, jeu):
    X, y, Xv, yv = jeu
    a, b = (creer(nom, len(CLASSES), 7, **RAPIDE[nom]).ajuster(X, y, Xv, yv).score(Xv) for _ in range(2))
    assert np.array_equal(a, b)


def test_l_echelle_ne_connait_que_l_entrainement():
    X, autre = np.random.default_rng(0).lognormal(3, 2, (500, 4)), np.full((10, 4), 1e9)
    e = Echelle().ajuster(X)
    avant = e.moyenne.copy()
    assert np.allclose(e.appliquer(X).mean(0), 0, atol=1e-2) and e.appliquer(autre).max() <= 10
    assert np.array_equal(avant, e.moyenne)


def test_les_detecteurs_d_anomalies_ignorent_les_attaques(jeu):
    """Appris sur le trafic normal seul : enlever les attaques de l'entraînement ne change rien."""
    X, y, Xv, yv = jeu
    for nom in ("isolation", "autoencodeur"):
        avec = creer(nom, len(CLASSES), 0, **RAPIDE[nom]).ajuster(X, y, Xv, yv).score(Xv)
        sans = creer(nom, len(CLASSES), 0, **RAPIDE[nom]).ajuster(X[y == 0], y[y == 0], Xv[yv == 0], yv[yv == 0]).score(Xv)
        assert np.array_equal(avec, sans)


def test_un_flux_plus_lourd_change_le_modele(jeu):
    X, y, Xv, yv = jeu
    poids = np.where(np.arange(len(X)) < 50, 20, 1).astype(np.float32)
    simple = creer("xgboost", len(CLASSES), 0, **RAPIDE["xgboost"]).ajuster(X, y, Xv, yv).score(Xv)
    pese = creer("xgboost", len(CLASSES), 0, **RAPIDE["xgboost"]).ajuster(X, y, Xv, yv, poids=poids).score(Xv)
    assert not np.array_equal(simple, pese)

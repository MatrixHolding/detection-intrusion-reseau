"""Les mesures écrites à la main donnent les mêmes valeurs que scikit-learn."""

import numpy as np
import pytest
from sklearn import metrics as sk

from ids import mesures

ALEA = np.random.default_rng(7)


@pytest.mark.parametrize("part", [0.5, 0.05, 0.003])
def test_scores_egaux_a_sklearn(part):
    a, p = ALEA.random(5000) < part, ALEA.random(5000) < 0.3
    a[0] = True
    s = mesures.scores(a, p)
    assert s["precision"] == pytest.approx(sk.precision_score(a, p))
    assert s["rappel"] == pytest.approx(sk.recall_score(a, p))
    assert s["f1"] == pytest.approx(sk.f1_score(a, p))
    assert s["mcc"] == pytest.approx(sk.matthews_corrcoef(a, p))
    assert s["exactitude"] == pytest.approx(sk.accuracy_score(a, p))
    assert [s["vn"], s["fp"], s["fn"], s["vp"]] == sk.confusion_matrix(a, p).ravel().tolist()


@pytest.mark.parametrize("arrondi", [1, 2, 6])
def test_aires_egales_a_sklearn_avec_egalites(arrondi):
    a = ALEA.random(4000) < 0.1
    s = np.round(ALEA.random(4000) + 0.3 * a, arrondi)
    assert mesures.aire_roc(a, s) == pytest.approx(sk.roc_auc_score(a, s))
    assert mesures.precision_moyenne(a, s) == pytest.approx(sk.average_precision_score(a, s))


def test_cas_limites():
    vide = mesures.scores(np.zeros(4, bool), np.zeros(4, bool))
    assert vide["precision"] == vide["rappel"] == vide["f1"] == vide["mcc"] == 0
    assert np.isnan(mesures.aire_roc(np.ones(3), np.arange(3)))


def test_wilson_valeurs_publiees():
    # 0 succès sur 10 : borne haute 0,2775 ; 10 sur 10 : borne basse 0,7225 (Wilson 1927).
    assert mesures.wilson(0, 10) == pytest.approx((0, 0.2775), abs=1e-4)
    assert mesures.wilson(10, 10) == pytest.approx((0.7225, 1), abs=1e-4)
    assert mesures.wilson(0, 0) == (0.0, 1.0)


def test_heures_observees_par_jour():
    h = mesures.HEURE
    assert mesures.heures_observees(np.array([0, h, 50 * h, 52 * h]), np.array(["l", "l", "m", "m"])) == 3


def test_une_date_abimee_arrete_le_calcul():
    h = mesures.HEURE
    with pytest.raises(ValueError, match="24 h"):
        mesures.heures_observees(np.array([400_000 * h, 0]), np.array(["l", "l"]))


def test_rapport_par_blocs():
    blocs = np.repeat(np.arange(50), 20)
    avant, apres = np.ones(1000), np.zeros(1000)
    apres[::4] = 1
    r, bas, haut = mesures.rapport_par_blocs(avant, apres, blocs)
    assert r == pytest.approx(4, abs=0.02) and bas == pytest.approx(haut, abs=0.05)
    # Une seule tranche porte tout l'écart : l'intervalle doit rester large et contenir 1.
    avant, apres = np.zeros(1000), np.zeros(1000)
    avant[:20] = 1
    r, bas, haut = mesures.rapport_par_blocs(avant, apres, blocs)
    assert bas == 1 and haut > 20

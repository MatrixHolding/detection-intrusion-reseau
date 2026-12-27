"""L'ouverture du test et les mesures qui en sortent. Aucun de ces tests ne lit les vraies données."""

import json

import numpy as np
import pytest

from ids import evaluer


@pytest.fixture
def dossier(tmp_path, monkeypatch):
    modeles = tmp_path / "modeles"
    (modeles / "B_xgboost_0").mkdir(parents=True)
    (modeles / "B_xgboost_0" / "arbres.ubj").write_bytes(b"abc")
    monkeypatch.setattr(evaluer, "MODELES", modeles)
    monkeypatch.setattr(evaluer, "RESULTATS", tmp_path)
    for nom in ("CRITERES", "OUVERTURES", "VERIFICATION"):
        monkeypatch.setattr(evaluer, nom, tmp_path / f"{nom.lower()}.json")
    monkeypatch.setattr(evaluer, "SECONDE", tmp_path / "seconde")
    return tmp_path


def test_sans_critere_le_test_reste_ferme(dossier):
    with pytest.raises(evaluer.TestFerme, match="écrire le critère"):
        evaluer.ouvrir(["B"])
    assert not (dossier / "ouvertures.json").exists()


@pytest.mark.parametrize("fichier", ["criteres.json", "modeles/B_xgboost_0/arbres.ubj"])
def test_un_changement_apres_ouverture_ferme_le_test(dossier, fichier):
    (dossier / "criteres.json").write_text('{"rapport_min": 2}', encoding="utf-8")
    evaluer.ouvrir(["B"])
    evaluer.ouvrir(["B"])
    assert len(json.loads((dossier / "ouvertures.json").read_text(encoding="utf-8"))) == 2
    (dossier / fichier).write_text('{"rapport_min": 1}', encoding="utf-8")
    with pytest.raises(evaluer.TestFerme, match="changement"):
        evaluer.ouvrir(["B"])
    assert len(json.loads((dossier / "ouvertures.json").read_text(encoding="utf-8"))) == 2


def test_courbe_contre_un_calcul_direct():
    alea = np.random.default_rng(3)
    normaux, attaques = alea.beta(1, 9, 5000).astype(np.float32), alea.beta(4, 2, 800).astype(np.float32)
    points = evaluer.courbe(normaux, attaques, heures=4.0)
    assert points[0][0] == 0
    for fausses_h, rappel in points:
        k = round(fausses_h * 4)
        # le seuil qui laisse passer k normaux est juste au-dessus du (k+1)-ième plus haut
        seuil = np.sort(normaux)[::-1][k]
        assert rappel == pytest.approx((attaques > seuil).mean(), abs=1e-12) and (normaux > seuil).sum() == k


def test_courbe_avec_des_scores_a_egalite():
    # Tous les normaux ont le même score : on ne peut en laisser passer aucun sans les laisser passer tous.
    points = evaluer.courbe(np.full(100, 0.2, np.float32), np.array([0.1, 0.2, 0.9], np.float32), heures=1.0)
    assert all(f == 0 and rappel == pytest.approx(1 / 3) for f, rappel in points)


def test_par_famille_ne_compte_que_les_familles_presentes():
    y = np.array([0, 0, 1, 1, 1, 3])
    r = evaluer.par_famille(y, np.array([1, 0, 1, 0, 1, 0], bool))
    assert {k: v[:2] for k, v in r.items()} == {"Balayage": [2, 3], "DDoS": [0, 1]}
    assert r["DDoS"][2] == 0 and 0.7 < r["DDoS"][3] < 0.8


def test_ecarts_entre_deux_passes():
    a = {"xgboost": [{"fp": 3, "auc": 0.5, "flux_par_seconde": 10, "seuil": float("nan")}]}
    assert evaluer.ecarts(a, {"xgboost": [{"fp": 3, "auc": 0.5 + 1e-9, "flux_par_seconde": 99, "seuil": float("nan")}]}) == []
    assert evaluer.ecarts(a, {"xgboost": [{"fp": 4, "auc": 0.6, "flux_par_seconde": 10, "seuil": float("nan")}]}) == [
        "/xgboost/0/auc", "/xgboost/0/fp"]
    assert evaluer.ecarts(a, {"xgboost": []}) == ["/xgboost"]
    assert evaluer.ecarts(a, {}) == ["/xgboost"]
    infini = float("inf")  # une borne de bootstrap peut être infinie
    assert evaluer.ecarts([infini, 1.0], [infini, 1.0]) == [] and evaluer.ecarts([infini], [9.0]) == ["/0"] == evaluer.ecarts([float("nan")], [0.0])


def test_comparer_garde_le_compte(dossier):
    (dossier / "test_B.json").write_text('{"fp": 3}', encoding="utf-8")
    assert evaluer.comparer("B", {"fp": 3}) == 0
    assert evaluer.comparer("B", {"fp": 5}) == 1
    evaluer.comparer("B", {"fp": 3}, "Autre machine")
    note = json.loads((dossier / "verification.json").read_text(encoding="utf-8"))
    assert note == {evaluer.MACHINE: {"B": {"valeurs": 1, "ecarts": 1, "exemples": ["/fp"]}}, "Autre machine": {"B": {"valeurs": 1, "ecarts": 0, "exemples": []}}}
    assert json.loads((dossier / "seconde" / "Autre-machine" / "test_B.json").read_text(encoding="utf-8")) == {"fp": 3}


def test_compte_les_valeurs_comparees():
    assert evaluer.compte({"a": [1, 2.0, {"b": None, "flux_par_seconde": 9}], "c": "x"}) == 4


def test_empreintes_par_blocs():
    X = np.random.default_rng(0).integers(0, 3, (257, 4)).astype(np.float32)
    par_blocs, entier = evaluer.empreintes_lignes(X, 50), evaluer.empreintes_lignes(X, 1000)
    assert (par_blocs == entier).all()
    assert len(np.unique(entier)) == len(np.unique(X, axis=0))

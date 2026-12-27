"""Importance des variables, bancs d'essai, phrases de la page et bilan du rejeu."""

import json

import numpy as np
import pandas as pd
import pytest

from ids import bancs, importance, rejeu
from ids.assembler import qualite
from ids.modeles import Boosting
from ids.variables import CLASSES, RETENUES


def test_la_variable_qui_decide_arrive_en_tete():
    """Une seule colonne sépare les classes : elle doit porter presque toute la décision."""
    alea, y = np.random.default_rng(0), np.tile([0, 2], 400)
    X = alea.random((800, len(RETENUES)), np.float32)
    X[:, 7] = y * 10
    parts = importance.importance(X, y, Boosting(len(CLASSES), profondeur=3, tours=20).ajuster(X, y))
    assert set(parts) == {CLASSES[2]}
    p = parts[CLASSES[2]]
    assert max(p, key=p.get) == RETENUES[7] and p[RETENUES[7]] > 0.9 and sum(p.values()) == pytest.approx(1, abs=1e-3)


def test_une_valeur_jamais_apprise_n_ajoute_pas_de_colonne():
    appris = pd.DataFrame({"n": [1, 2], "service": ["http", "ssh"]})
    X, Z = bancs.encoder(appris, pd.DataFrame({"n": [3, 4], "service": ["ssh", "gopher"]}))
    assert X.shape[1] == Z.shape[1] == 3
    assert Z.tolist() == [[3, 0, 1], [4, 0, 0]]


@pytest.fixture
def essais():
    familles = {"DoS": [990, 1000], "Web": [5, 10]}
    return {"0": {"reference": {"fausses_par_heure": 4.02}, "avis": {"fausses_par_heure": 0.24, "heures": 8.385, "rappel": 0.98515, "rappel_par_famille": familles}}}


def test_la_page_dit_les_mesures_du_test_et_leur_limite(essais):
    q = qualite(essais)
    assert q["phrases"][0] == "0,2 fausse alerte par heure de trafic normal, contre 4 avant réglage."
    assert "8,4 heures" in q["phrases"][1] and "98,52 % des 1\u202f010 flux" in q["phrases"][1] and "autre réseau" in q["phrases"][2]
    assert q["familles"][1] == {"nom": "Web", "trouves": 5, "total": 10}


def test_le_bilan_du_rejeu_additionne_les_journees(tmp_path, monkeypatch):
    def rejouer(_, jour):
        k = list(rejeu.JOURS).index(jour)
        return {"verite": {"manquees": k}, "alertes": [{"juste": True}] * k + [{"juste": False}]}
    monkeypatch.setattr(rejeu, "rejouer", rejouer)
    monkeypatch.setattr(rejeu, "RACINE", tmp_path)
    monkeypatch.setattr("ids.detecter.Detecteur", lambda: None)
    (tmp_path / "resultats").mkdir()
    b = rejeu.bilan()
    assert [x["alertes"] for x in b.values()] == [1, 2, 3, 4, 5] and all(x["alertes_fausses"] == 1 for x in b.values())
    assert json.loads((tmp_path / "resultats" / "rejeu.json").read_text(encoding="utf-8")) == b


@pytest.mark.skipif(not (rejeu.RACINE / "resultats" / "rejeu.json").exists(), reason="rejeu pas encore calculé")
def test_le_rejeu_et_le_test_des_leviers_comptent_les_memes_attaques():
    """Deux chemins, l'application et l'évaluation, sur la même partie de test : mêmes attaques manquées, mêmes fausses alertes."""
    lire = lambda n: json.loads((rejeu.RACINE / "resultats" / f"{n}.json").read_text(encoding="utf-8"))
    r, t = lire("rejeu").values(), lire("test_leviers")["0"]["difficiles"]
    assert sum(x["manquees"] for x in r) == t["manquees"] and sum(x["fausses"] for x in r) == t["fausses"]

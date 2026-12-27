"""Protocole : plis dans l'ordre du temps, variantes conformes, et un test qui reste fermé sans critère écrit."""

import json

import numpy as np
import pandas as pd
import pytest

from ids import decoupage, donnees, epreuves, evaluer, leviers
from ids.variables import EMPREINTE_SYSTEME, INTERDITES, RETENUES, TENTATIVE


@pytest.fixture
def jeu():
    alea, n = np.random.default_rng(0), 3000
    etiquette = np.repeat(["BENIGN", "Portscan", "DoS Hulk - Attempted"], [2000, 900, 100])
    y = np.repeat([0, 1, TENTATIVE], [2000, 900, 100]).astype(np.int8)
    ts = np.sort(alea.integers(0, 10**10, n))[alea.permutation(n)]
    infos = pd.DataFrame({"etiquette": pd.Categorical(etiquette), "jour": pd.Categorical(["lundi"] * n), "ts": ts, "fin": ts + 1000,
                          "src": "a", "dst": "b", "sport": 1, "dport": alea.integers(1, 1000, n)})
    return alea.random((n, len(RETENUES)), np.float32), y, infos


def test_les_plis_suivent_le_temps_et_couvrent_l_entrainement(jeu):
    X, y, infos = jeu
    role = decoupage.chronologique(infos, y)
    pli = leviers.plis_chronologiques(infos, y, role)
    assert np.array_equal(pli >= 0, role == decoupage.ENTRAINEMENT)
    for c in (0, 1):
        for k in (0, 1):
            assert infos.ts[(pli == k) & (y == c)].max() <= infos.ts[(pli == k + 1) & (y == c)].min()


def test_variante_avec_port_et_sans_empreinte(jeu):
    X, y, infos = jeu
    Z, _, _ = epreuves.variante("port", X, y, infos)
    assert Z.shape[1] == X.shape[1] + 1 and np.array_equal(Z[:, -1], infos.dport)
    Z, _, _ = epreuves.variante("sans-empreinte", X, y, infos)
    assert Z.shape[1] == X.shape[1] - len(EMPREINTE_SYSTEME)
    assert np.array_equal(Z[:, 0], X[:, 0])


def test_variante_tentatives_et_melange(jeu):
    X, y, infos = jeu
    _, z, role = epreuves.variante("tentatives-normales", X, y, infos)
    assert (z == TENTATIVE).sum() == 0 and (z == 0).sum() == 2100 and (role[y == TENTATIVE] != decoupage.RETIRE).any()
    _, z, role = epreuves.variante("melange", X, y, infos)
    garde = role != decoupage.RETIRE
    assert np.array_equal(np.bincount(z[garde]), np.bincount(y[garde])) and not np.array_equal(z, y)


def test_aucune_adresse_ni_port_ni_date_dans_les_variables():
    assert not set(RETENUES) & INTERDITES and len(RETENUES) == len(set(RETENUES)) == 72


def test_le_test_reste_ferme_sans_critere(monkeypatch, tmp_path):
    modeles = tmp_path / "modeles"
    modeles.mkdir()
    (modeles / "a.ubj").write_bytes(b"un")
    for nom, valeur in {"MODELES": modeles, "CRITERES": tmp_path / "criteres.json", "OUVERTURES": tmp_path / "ouvertures.json"}.items():
        monkeypatch.setattr(evaluer, nom, valeur)
    with pytest.raises(evaluer.TestFerme, match="écrire le critère"):
        evaluer.ouvrir(["B"])
    assert not (tmp_path / "ouvertures.json").exists()
    (tmp_path / "criteres.json").write_text("{}", encoding="utf-8")
    evaluer.ouvrir(["B"])
    evaluer.ouvrir(["D"])
    assert [a["parties"] for a in json.loads((tmp_path / "ouvertures.json").read_text(encoding="utf-8"))] == [["B"], ["D"]]
    (modeles / "a.ubj").write_bytes(b"deux")
    with pytest.raises(evaluer.TestFerme, match="modeles"):
        evaluer.ouvrir(["B"])
    (modeles / "a.ubj").write_bytes(b"un")
    (tmp_path / "criteres.json").write_text('{"rapport": 1}', encoding="utf-8")
    with pytest.raises(evaluer.TestFerme, match="criteres"):
        evaluer.ouvrir(["B"])


def test_un_jeu_incomplet_ou_change_est_refuse(tmp_path):
    f = tmp_path / "x.zip"
    f.write_bytes(b"autre contenu")
    with pytest.raises(donnees.DonneesInvalides, match="empreinte"):
        donnees._controler_empreinte("cic2017", f)
    with pytest.raises(donnees.DonneesInvalides, match="colonnes"):
        donnees._verifier_entete(["id", "Label"])

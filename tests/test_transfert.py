"""Analyse du passage d'un réseau à l'autre : les comptes sur lesquels le chapitre 4 s'appuie."""

import json

import numpy as np
import pandas as pd
import pytest
from fabrique import T0, connexion, pcap

from ids import transfert
from ids.variables import RETENUES


def test_les_remplacements_prennent_la_valeur_la_plus_utile_d_abord():
    poids = np.zeros(6, np.float32)
    poids[[1, 4]] = 0.2, 0.4
    suite = transfert.remplacements(lambda X: X @ poids, np.zeros(6), np.ones(6))
    assert [r["rang"] for r in suite] == [4, 1]
    assert suite[-1]["score"] == pytest.approx(0.6) and suite[0]["score"] < 0.5


def test_les_remplacements_s_arretent_meme_sans_jamais_passer_le_seuil():
    assert len(transfert.remplacements(lambda X: np.zeros(len(X)), np.zeros(20), np.ones(20), maximum=3)) == 3


def test_connexions_comptees_par_source_cible_et_minute():
    minute = 60_000_000
    d = pd.DataFrame({"src": ["a", "a", "a", "b"], "dst": ["x", "x", "x", "x"], "ts": [0, minute - 1, minute, 5]})
    assert sorted(transfert.par_minute(d)) == [1, 1, 2]


def test_un_essai_refuse_n_echange_rien_et_finit_par_rst():
    d = pd.DataFrame({"Total Length of Fwd Packet": [0, 0, 5], "Total Length of Bwd Packet": [0, 0, 0], "RST Flag Count": [1, 0, 1]})
    assert transfert.refusees(d).tolist() == [True, False, False]


def test_les_flux_du_labo_sont_separes_par_l_adresse_de_l_attaquant(tmp_path, monkeypatch):
    normales = connexion(client="10.88.0.20", serveur="10.88.0.10", port=40000, debut=T0)
    essais = connexion(client="10.88.0.66", serveur="10.88.0.10", port=40001, debut=T0 + 10_000)
    (tmp_path / "x.pcap").write_bytes(pcap(sorted(normales + essais)))
    monkeypatch.setattr(transfert, "CAPTURES", tmp_path)
    d, essai = transfert.flux_du_labo({"fichier": "x.pcap", "attaquant": "10.88.0.66"})
    assert len(d) == 2 and d.src[essai].tolist() == ["10.88.0.66"]


def test_pas_de_maximum_normal_en_2018_ou_un_flux_sur_cinq_est_garde(monkeypatch):
    """Un maximum par minute compté sur un échantillon serait trop petit : le tableau doit rester vide."""
    def jeu(fichier, _):
        attaque = "SSH-Patator" if "2017" in fichier else "SSH-BruteForce"
        return pd.DataFrame(0.0, index=range(4), columns=RETENUES).assign(etiquette=[attaque] * 2 + ["BENIGN"] * 2, ts=[0, 1, 2, 3], src="a", dst="b", dport=22)
    monkeypatch.setattr(transfert, "_lire", jeu)
    modele = type("M", (), {"score": staticmethod(lambda X: np.zeros(len(X)))})
    _, rafales = transfert.comparer_ssh(modele, jeu("2017", None)[:2], [jeu("2017", None)[2:]])
    assert "normal_max" not in rafales["2018"]
    assert rafales["2017"]["normal_max"] == rafales["labo"]["normal_max"] == 2


@pytest.mark.skipif(not transfert.SORTIE.exists(), reason="transfert pas encore calculé")
def test_le_resultat_ecrit_suit_la_meme_regle():
    r = json.loads(transfert.SORTIE.read_text(encoding="utf-8"))["rafales"]
    assert set(r) == {"2017", "2018", "labo"} and "normal_max" not in r["2018"]

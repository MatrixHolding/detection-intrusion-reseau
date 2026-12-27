"""Rejeu : seule la part de test sort, et les comptes justes / fausses se recalculent à la main."""

import numpy as np
import pandas as pd
import pytest
from fabrique import T0

from ids import decoupage, rejeu
from ids.detecter import Detecteur
from ids.variables import RETENUES, codes


@pytest.fixture
def jeu(flux_fabriques, monkeypatch, tmp_path):
    X, y = flux_fabriques
    d = pd.DataFrame(X, columns=RETENUES)
    d["etiquette"] = np.where(y == 0, "BENIGN", "Portscan")
    d["ts"], d["jour"] = T0 + np.arange(len(d)) * 200_000, "vendredi"
    d["src"], d["dst"], d["sport"], d["dport"] = "10.0.0.1", "10.0.0.2", 1, 80
    monkeypatch.setattr(rejeu, "DOSSIER", tmp_path)
    monkeypatch.setattr(rejeu, "charger_cic2017", lambda colonnes: d[colonnes].copy())
    return d


def test_le_rejeu_ne_sort_que_la_part_de_test(jeu, petit_modele):
    ecrits = rejeu.preparer()
    jeu["fin"] = jeu.ts + jeu["Flow Duration"].astype("int64")
    test = jeu[decoupage.chronologique(jeu, codes(jeu.etiquette)) == decoupage.TEST]
    assert ecrits["vendredi"] == len(test) and ecrits["lundi"] == 0
    assert set(pd.read_parquet(rejeu.fichier("vendredi")).ts) == set(test.ts)

    d = Detecteur(petit_modele)
    r = rejeu.rejouer(d, "vendredi")
    alerte, attaque = d.juger(test[RETENUES].to_numpy(np.float32))["alerte"], (test.etiquette != "BENIGN").to_numpy()
    v = r["verite"]
    assert (v["attaques"], v["trouvees"], v["manquees"]) == (attaque.sum(), (attaque & alerte).sum(), (attaque & ~alerte).sum())
    assert (v["normaux"], v["fausses"]) == ((~attaque).sum(), (~attaque & alerte).sum())
    assert v["familles"] == {"Balayage": [v["trouvees"], v["attaques"]]}
    assert all(isinstance(a["juste"], bool) for a in r["alertes"])

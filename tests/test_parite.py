"""Parité avec le jeu publié : nos flux contre ceux du CICFlowMeter, sur une vraie tranche de capture."""

import pytest

from ids import parite
from ids.donnees import DOSSIER

pytestmark = pytest.mark.skipif(not (parite.TRANCHE.exists() and (DOSSIER / "cic2017.parquet").exists()),
                                reason="tranche de capture absente : lancer « make donnees »")


def test_nos_flux_sont_ceux_du_jeu_publie():
    r = parite.comparer()
    assert r["attendus"] > 2000 and r["part_retrouves"] >= parite.SEUIL
    assert r["variables_sous_le_seuil"] == [] and r["doublons_de_cle"] == 0

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fabrique import ACK, RST, SYN, T0, connexion, tcp  # noqa: E402

from ids.assembler import plage_normale  # noqa: E402
from ids.flux import extraire  # noqa: E402
from ids.modeles import AutoEncodeur, Boosting  # noqa: E402
from ids.variables import CLASSES, RETENUES, matrice  # noqa: E402

BALAYAGE = CLASSES.index("Balayage")


def salve(n: int, debut: int = T0, source: str = "10.9.9.9", ecart: int = 50) -> list[tuple[int, bytes]]:
    """Un balayage : à chaque port, une demande et un refus."""
    return [t for k in range(n) for t in ((debut + k * 2000, tcp(source, 50000 + k, "10.0.0.2", 1 + k, SYN)),
                                          (debut + k * 2000 + ecart, tcp("10.0.0.2", 1 + k, source, 50000 + k, RST | ACK)))]


@pytest.fixture(scope="session")
def flux_fabriques() -> tuple[np.ndarray, np.ndarray]:
    """400 connexions normales variées et 400 essais de ports : (variables, familles)."""
    alea, trames = np.random.default_rng(0), []
    for k in range(400):
        trames += connexion(port=20000 + k, debut=T0 + k * 100_000, demande=b"d" * int(alea.integers(20, 900)),
                            reponse=b"r" * int(alea.integers(50, 1400)), pas=int(alea.integers(300, 40_000)))
    for k in range(400):
        trames += [(ts, t) for ts, t in salve(1, T0 + 60_000_000 + k * 3000, f"10.9.{k // 200}.{k % 200 + 1}", int(alea.integers(20, 400)))]
    flux = list(extraire((ts, 1, t) for ts, t in sorted(trames)))
    X = matrice(pd.DataFrame([f.variables() for f in flux]))
    return X, np.array([BALAYAGE if f.dport < 80 else 0 for f in flux])


@pytest.fixture(scope="session")
def petit_modele(tmp_path_factory, flux_fabriques) -> Path:
    """Un vrai dossier `modele/`, appris en une seconde sur les flux fabriqués."""
    d, (X, y) = tmp_path_factory.mktemp("modele"), flux_fabriques
    Boosting(len(CLASSES), profondeur=3, tours=30).ajuster(X, y).enregistrer(d)
    AutoEncodeur(epoques=3).ajuster(X, y, X, y).enregistrer(d)
    (d / "reglage.json").write_text(json.dumps({"seuil": 0.5, "seuil_sur": 0.5, "etrangete_min": None,
                                                "variables": RETENUES, "plage_normale": plage_normale(X[y == 0])}), encoding="utf-8")
    return d


@pytest.fixture
def balayage() -> list[tuple[int, bytes]]:
    """40 ports essayés au milieu de 20 connexions normales."""
    normales = [t for k in range(20) for t in connexion(port=41000 + k, debut=T0 + k * 100_000)]
    return sorted(normales + salve(40, T0 + 500_000))

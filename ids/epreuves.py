"""Entraînements des épreuves de contrôle. Comme `entrainer`, ce module ne calcule aucun score de test.

    python -m ids.epreuves jamais-vue xgboost foret     une famille retirée à la fois (épreuve C)
    python -m ids.epreuves variantes                    port ajouté, empreinte du système retirée, etc.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from ids import decoupage
from ids.entrainer import ESSAIS, charger_jeu, dossier, roles
from ids.modeles import creer
from ids.variables import CLASSES, EMPREINTE_SYSTEME, RETENUES, TENTATIVE

GRAINE_MELANGE = 8


def colonnes_sans_empreinte() -> list[int]:
    return [i for i, v in enumerate(RETENUES) if v not in EMPREINTE_SYSTEME]


def etiquettes_melangees(y: np.ndarray, role: np.ndarray) -> np.ndarray:
    """Les familles redistribuées au hasard : plus rien à apprendre. Un score au-dessus du hasard trahirait une fuite."""
    y, i = y.copy(), np.flatnonzero(role != decoupage.RETIRE)
    y[i] = np.random.default_rng(GRAINE_MELANGE).permutation(y[i])
    return y


def variante(nom: str, X, y, infos):
    """Rend (variables, familles, rôles) de la variante. L'évaluation relit exactement la même fonction."""
    role = roles("B", y, infos)
    if nom == "port":
        return np.column_stack([X, infos.dport.to_numpy(np.float32)]), y, role
    if nom == "sans-empreinte":
        return X[:, colonnes_sans_empreinte()], y, role
    if nom == "tentatives-normales":  # choix d'Engelen et al. (2021) : une attaque sans effet compte comme normale
        y2 = np.where(y == TENTATIVE, 0, y).astype(y.dtype)
        return X, y2, decoupage.chronologique(infos, y2)
    if nom == "marge-120s":
        return X, y, decoupage.chronologique(infos, y, marge_us=120_000_000)
    if nom == "melange":
        return X, etiquettes_melangees(y, role), role
    raise KeyError(nom)


VARIANTES = ("port", "sans-empreinte", "tentatives-normales", "marge-120s", "melange")


def _apprendre(epreuve: str, nom: str, cle: str, X, y, role) -> None:
    reglage = json.loads((ESSAIS / f"B_{nom}_0.json").read_text(encoding="utf-8"))["reglage"]
    a, v = role == decoupage.ENTRAINEMENT, role == decoupage.VALIDATION
    depart = time.time()
    creer(nom, len(CLASSES), 0, **reglage).ajuster(X[a], y[a], X[v], y[v]).enregistrer(dossier(epreuve, f"{nom}-{cle}", 0))
    print(f"{epreuve} {nom} {cle} : {int(a.sum())} flux appris en {time.time() - depart:.0f} s", flush=True)


def main(argv: list[str]) -> None:
    X, y, infos = charger_jeu()
    if argv[0] == "jamais-vue":
        role = roles("B", y, infos)
        for nom in argv[1:]:
            for c in range(1, len(CLASSES)):
                _apprendre("C", nom, f"sans{c}", X, y, decoupage.sans_famille(role, y, c))
    else:
        for v in argv[1:] or VARIANTES:
            _apprendre("V", "xgboost", v, *variante(v, X, y, infos))


if __name__ == "__main__":
    main(sys.argv[1:])

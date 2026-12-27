"""Qui sert à apprendre, à régler et à juger."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ids.variables import TENTATIVE

ENTRAINEMENT, VALIDATION, TEST, RETIRE = 0, 1, 2, 3
PARTS = (0.6, 0.8)


def aleatoire(y: np.ndarray, graine: int = 0) -> np.ndarray:
    """Épreuve A : tirage au sort 60 / 20 / 20 dans chaque classe, comme dans la plupart des articles."""
    role, alea = np.full(len(y), RETIRE, np.int8), np.random.default_rng(graine)
    for c in np.unique(y[y != TENTATIVE]):
        i = alea.permutation(np.flatnonzero(y == c))
        a, b = (int(p * len(i)) for p in PARTS)
        role[i[:a]], role[i[a:b]], role[i[b:]] = ENTRAINEMENT, VALIDATION, TEST
    return role


def chronologique(infos: pd.DataFrame, y: np.ndarray, marge_us: int = 0) -> np.ndarray:
    """Épreuve B : dans chaque fenêtre (jour, étiquette), le début apprend, la suite règle, la fin juge.

    Un flux encore ouvert à la frontière chevauche les deux côtés : il est retiré. `marge_us` retire
    en plus tout flux commencé moins de `marge_us` avant la frontière (contrôle de sensibilité).
    """
    role = np.full(len(y), RETIRE, np.int8)
    ts, fin = infos.ts.to_numpy(), infos.fin.to_numpy()
    groupes = infos.groupby(["jour", "etiquette"], observed=True).indices
    for i in groupes.values():
        if y[i[0]] == TENTATIVE:
            continue
        i = i[np.argsort(ts[i], kind="stable")]
        n = len(i)
        b1, b2 = ts[i[int(PARTS[0] * n)]], ts[i[int(PARTS[1] * n)]]
        t, f = ts[i], fin[i]
        r = np.where(t < b1, ENTRAINEMENT, np.where(t < b2, VALIDATION, TEST))
        borne = np.where(r == ENTRAINEMENT, b1, np.where(r == VALIDATION, b2, np.iinfo(np.int64).max))
        r[(f >= borne) | (t > borne - marge_us)] = RETIRE
        role[i] = r
    return role


def sans_famille(role: np.ndarray, y: np.ndarray, classe: int) -> np.ndarray:
    """Épreuve C : une famille disparaît de l'entraînement et de la validation, elle ne reste que dans le test."""
    role = role.copy()
    role[(y == classe) & (role != TEST)] = RETIRE
    return role

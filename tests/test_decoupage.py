"""Les découpages : aucune fuite entre ce qui apprend, ce qui règle et ce qui juge."""

import numpy as np
import pandas as pd
import pytest

from ids import decoupage as d
from ids.variables import TENTATIVE

N = 4000


@pytest.fixture
def jeu():
    alea = np.random.default_rng(3)
    y = alea.choice([0, 1, 2, TENTATIVE], N, p=[0.7, 0.2, 0.05, 0.05])
    ts = alea.integers(0, 3_600_000_000, N)
    infos = pd.DataFrame({"ts": ts, "fin": ts + alea.integers(0, 60_000_000, N), "jour": alea.choice(["lundi", "mardi"], N),
                          "etiquette": np.array(["normal", "scan", "dos", "tentative"])[np.where(y == TENTATIVE, 3, y)]})
    return y, infos


def test_aleatoire_respecte_les_parts(jeu):
    y, _ = jeu
    r = d.aleatoire(y, 0)
    for c in (0, 1, 2):
        parts = np.bincount(r[y == c], minlength=4) / (y == c).sum()
        assert parts == pytest.approx([0.6, 0.2, 0.2, 0], abs=0.01)
    assert (r[y == TENTATIVE] == d.RETIRE).all() and not np.array_equal(r, d.aleatoire(y, 1))


@pytest.mark.parametrize("marge", [0, 30_000_000])
def test_chronologique_sans_chevauchement(jeu, marge):
    y, infos = jeu
    r = d.chronologique(infos, y, marge)
    assert (r[y == TENTATIVE] == d.RETIRE).all()
    for _, i in infos.groupby(["jour", "etiquette"]).indices.items():
        if y[i[0]] == TENTATIVE:
            continue
        ts, fin, role = infos.ts.to_numpy()[i], infos.fin.to_numpy()[i], r[i]
        a, v, t = (role == k for k in (d.ENTRAINEMENT, d.VALIDATION, d.TEST))
        assert a.any() and v.any() and t.any()
        # Un flux d'apprentissage est fini avant que le premier flux de validation ne commence, et ainsi de suite.
        assert fin[a].max() < ts[v].min() - marge * 0 and fin[v].max() < ts[t].min()
        assert ts[a].max() <= ts[v].min() - marge and ts[v].max() <= ts[t].min() - marge


def test_sans_famille(jeu):
    y, infos = jeu
    r = d.chronologique(infos, y)
    s = d.sans_famille(r, y, 2)
    assert not np.isin(s[y == 2], [d.ENTRAINEMENT, d.VALIDATION]).any()
    assert np.array_equal(s[y != 2], r[y != 2]) and ((s == d.TEST) == (r == d.TEST)).all()

"""Les quatre leviers qui réduisent les fausses alertes."""

import numpy as np

from ids import seuils

MIN = 60_000_000


def test_seuil_budget():
    s = np.array([0.1, 0.2, 0.9, 0.8, 0.95, 0.3])
    for budget, permis in ((0, 0), (1, 2), (2, 4)):
        assert (s >= seuils.seuil_budget(s, 2.0, budget)).sum() == permis
    assert seuils.seuil_budget(s, 2.0, 100) == 0.0


def test_seuil_budget_avec_egalites_ne_depasse_jamais():
    s = np.array([0.9] * 5 + [0.1] * 5)
    assert (s >= seuils.seuil_budget(s, 1.0, 3)).sum() == 0


def test_seuil_budget_en_float32():
    """Un score float32 comparé à un seuil float64 ne doit pas repasser au-dessus."""
    s = np.random.default_rng(0).random(10_000).astype(np.float32)
    seuil = seuils.seuil_budget(s, 1.0, 7)
    assert (s >= seuil).sum() == (s.astype(np.float64) >= seuil).sum() == 7


def test_double_avis():
    r = {"seuil": 0.5, "seuil_sur": 0.99, "etrangete_min": 1.0}
    score, etrange = np.array([0.4, 0.6, 0.6, 0.995]), np.array([9.0, 0.0, 2.0, 0.0])
    assert seuils.decider(score, etrange, r).tolist() == [False, False, True, True]
    assert seuils.decider(score, etrange, {"seuil": 0.5}).tolist() == [False, True, True, True]


def test_regler_avis_ne_sacrifie_pas_le_rappel():
    alea = np.random.default_rng(1)
    attaque = np.r_[np.ones(1000, bool), np.zeros(1000, bool)]
    score = np.full(2000, 0.9)
    etrange = np.r_[alea.normal(7, 1, 1000), alea.normal(0, 1, 1000)]
    r = seuils.regler_avis(score, etrange, attaque.astype(int), 0.5)
    a = seuils.decider(score, etrange, r)
    assert (a & attaque).sum() >= 999 and (a & ~attaque).sum() < 100


def test_regler_avis_ne_sacrifie_aucune_famille():
    # 20 000 attaques d'une famille très visible, 150 d'une famille discrète que l'auto-encodeur trouve banale.
    y = np.r_[np.ones(20_000, int), np.full(150, 2), np.zeros(1000, int)]
    score, etrange = np.full(len(y), 0.9), np.r_[np.full(20_000, 9.0), np.zeros(150), np.linspace(0, 1, 1000)]
    r = seuils.regler_avis(score, etrange, y, 0.5, perte_max=0.01)
    assert r["etrangete_min"] is None and seuils.decider(score, etrange, r)[y == 2].all()
    # Sans la borne par famille, le même réglage l'abandonnait tout entière.
    r = seuils.regler_avis(score, etrange, y, 0.5, perte_max=0.01, perte_famille=1.0)
    assert not seuils.decider(score, etrange, r)[y == 2].any()


def test_grouper():
    ts = np.array([0, 10, 59, 61, 200, 30, 5]) * MIN // 60
    src = np.array(["a", "a", "a", "a", "a", "b", "a"], object)
    dst = np.array(["z"] * 7, object)
    alerte = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    g = seuils.grouper(ts, src, dst, alerte)
    assert g[6] == -1 and g[0] == g[1] == g[2] and len({g[0], g[3], g[4], g[5]}) == 4


def test_fausses_alertes_groupees():
    g = np.array([0, 0, 1, 1, 2, -1])
    attaque = np.array([0, 1, 0, 0, 0, 0], bool)
    assert seuils.fausses_alertes_groupees(g, attaque).tolist() == [False, False, True, False, True, False]

"""Les mesures, écrites à la main à partir de la matrice de confusion."""

from __future__ import annotations

import math

import numpy as np

HEURE = 3_600_000_000


def confusion(attaque: np.ndarray, alerte: np.ndarray) -> dict[str, int]:
    a, p = attaque.astype(bool), alerte.astype(bool)
    return {"vp": int((a & p).sum()), "fp": int((~a & p).sum()),
            "fn": int((a & ~p).sum()), "vn": int((~a & ~p).sum())}


def scores(attaque: np.ndarray, alerte: np.ndarray) -> dict[str, float]:
    c = confusion(attaque, alerte)
    vp, fp, fn, vn = (float(c[k]) for k in ("vp", "fp", "fn", "vn"))
    precision = vp / (vp + fp) if vp + fp else 0.0
    rappel = vp / (vp + fn) if vp + fn else 0.0
    racine = math.sqrt((vp + fp) * (vp + fn) * (vn + fp) * (vn + fn))
    return c | {
        "exactitude": (vp + vn) / (vp + vn + fp + fn), "precision": precision, "rappel": rappel,
        "f1": 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0,
        "taux_fausses_alertes": fp / (fp + vn) if fp + vn else 0.0,
        "mcc": (vp * vn - fp * fn) / racine if racine else 0.0,
    }


def aire_roc(attaque: np.ndarray, s: np.ndarray) -> float:
    """Probabilité qu'une attaque ait un score plus haut qu'un flux normal (rangs moyens en cas d'égalité)."""
    a = attaque.astype(bool)
    _, inverse, effectif = np.unique(s, return_inverse=True, return_counts=True)
    rang = (np.cumsum(effectif) - (effectif - 1) / 2)[inverse]
    n1, n0 = int(a.sum()), int((~a).sum())
    return float((rang[a].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def precision_moyenne(attaque: np.ndarray, s: np.ndarray) -> float:
    """Aire sous la courbe précision / rappel, en escalier."""
    ordre = np.argsort(-s, kind="stable")
    a, t = attaque.astype(bool)[ordre], s[ordre]
    dernier = np.r_[np.flatnonzero(np.diff(t)), len(t) - 1]
    vp = np.cumsum(a)[dernier]
    if not vp[-1]:
        return float("nan")
    return float(np.sum(np.diff(np.r_[0, vp]) / vp[-1] * vp / (dernier + 1)))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Intervalle à 95 % d'une proportion, tenable même avec très peu de cas."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    centre, demi = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - demi) / d), min(1.0, (centre + demi) / d)


def heures_observees(ts: np.ndarray, jour: np.ndarray) -> float:
    """Durée réellement couverte par ces flux, jour par jour. Une journée de plus de 24 h trahit une date abîmée."""
    durees = {j: float(ts[jour == j].max() - ts[jour == j].min()) / HEURE for j in np.unique(jour)}
    if any(d > 24 for d in durees.values()):
        raise ValueError(f"journée de plus de 24 h, dates abîmées : {durees}")
    return sum(durees.values())


def rapport_par_blocs(avant: np.ndarray, apres: np.ndarray, blocs: np.ndarray, tirages: int = 4000,
                      graine: int = 0) -> tuple[float, float, float]:
    """Rapport des fausses alertes avant / après, avec un intervalle à 95 % par rééchantillonnage de blocs.

    Les fausses alertes arrivent groupées : on retire au sort des tranches de temps entières, pas des flux.
    """
    _, bloc = np.unique(blocs, return_inverse=True)
    a, b = np.bincount(bloc, weights=avant), np.bincount(bloc, weights=apres)
    tirage = np.random.default_rng(graine).integers(0, len(a), (tirages, len(a)))
    # Le +0,5 évite une division par zéro quand un tirage ne contient plus aucune fausse alerte.
    r = (a[tirage].sum(1) + 0.5) / (b[tirage].sum(1) + 0.5)
    point = (a.sum() + 0.5) / (b.sum() + 0.5)
    return float(point), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))

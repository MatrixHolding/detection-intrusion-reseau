"""Réduire les fausses alertes : quatre leviers, réglés sur la validation, mesurés un par un.

  1. seuil      : le score à partir duquel on alerte est fixé par un budget de fausses alertes par heure ;
  2. difficiles : les flux normaux que le modèle confond pèsent plus lourd dans un second entraînement ;
  3. avis       : une alerte peu sûre doit aussi être jugée inhabituelle par l'auto-encodeur ;
  4. groupes    : les alertes d'une même source vers une même cible, en 60 s, n'en font qu'une.
"""

from __future__ import annotations

import numpy as np

FENETRE_GROUPE = 60_000_000
PERTE_FAMILLE = 0.02  # part du rappel qu'une famille nombreuse peut perdre au double avis


def seuil_budget(scores_normaux: np.ndarray, heures: float, budget: float) -> float:
    """Plus petit seuil qui laisse passer au plus `budget` fausses alertes par heure sur ces flux.

    La valeur suivante est prise dans la précision des scores : comparé en 32 bits, un seuil 64 bits
    placé juste au-dessus d'un score serait arrondi à ce score, et le laisserait passer.
    """
    permis = int(budget * heures)
    s = np.sort(scores_normaux)[::-1]
    return float(np.nextafter(s[permis], s.dtype.type(np.inf))) if permis < len(s) else 0.0


def decider(score: np.ndarray, etrangete: np.ndarray | None, r: dict) -> np.ndarray:
    """La décision du système complet. `r` : seuil, et si le double avis est actif, seuil_sur et etrangete_min."""
    alerte = score >= r["seuil"]
    if etrangete is not None and r.get("etrangete_min") is not None:
        alerte &= (score >= r["seuil_sur"]) | (etrangete >= r["etrangete_min"])
    return alerte


def regler_avis(score: np.ndarray, etrangete: np.ndarray, y: np.ndarray, seuil: float,
                perte_max: float = 0.0005, perte_famille: float = PERTE_FAMILLE, effectif_min: int = 100) -> dict:
    """Cherche sur la validation le double avis qui retire le plus de fausses alertes pour presque aucun rappel.

    `y` porte les familles : aucune famille d'au moins `effectif_min` flux ne perd plus de `perte_famille`.
    Sans cette borne, le réglage gagnait une fausse alerte en abandonnant un quart des flux de botnet.
    """
    base, attaque = score >= seuil, y != 0
    vp0, meilleur = (base & attaque).sum(), {"seuil": seuil, "seuil_sur": seuil, "etrangete_min": None}
    moins = (base & ~attaque).sum()
    suivies = [(y == c, (base & (y == c)).sum()) for c in np.unique(y[attaque]) if (y == c).sum() >= effectif_min]
    for q in (0.5, 0.75, 0.9, 0.95):
        mini = float(np.quantile(etrangete[~attaque], q))
        for sur in (0.999, 0.9999, 0.99999, 2.0):
            r = {"seuil": seuil, "seuil_sur": sur, "etrangete_min": mini}
            a = decider(score, etrangete, r)
            tenu = (a & attaque).sum() >= vp0 - perte_max * attaque.sum() and all(
                (a & f).sum() >= n - perte_famille * f.sum() for f, n in suivies)
            if tenu and (a & ~attaque).sum() < moins:
                moins, meilleur = (a & ~attaque).sum(), r
    return meilleur


def grouper(ts: np.ndarray, src: np.ndarray, dst: np.ndarray, alerte: np.ndarray) -> np.ndarray:
    """Numéro de groupe de chaque flux en alerte (−1 sinon). Un groupe dure 60 s à partir de sa première alerte."""
    groupe, ouverts, suivant = np.full(len(ts), -1, np.int64), {}, 0
    i = np.flatnonzero(alerte)
    for k in i[np.argsort(ts[i], kind="stable")]:
        paire = (src[k], dst[k])
        debut, numero = ouverts.get(paire, (None, -1))
        if debut is None or ts[k] - debut > FENETRE_GROUPE:
            debut, numero, suivant = ts[k], suivant, suivant + 1
            ouverts[paire] = (debut, numero)
        groupe[k] = numero
    return groupe


def fausses_alertes_groupees(groupe: np.ndarray, attaque: np.ndarray) -> np.ndarray:
    """Marque le premier flux de chaque groupe qui ne contient aucune attaque : autant de fausses alertes lues."""
    marque, en_alerte = np.zeros(len(groupe), bool), np.flatnonzero(groupe >= 0)
    vrais = set(groupe[(groupe >= 0) & attaque])
    vus: set[int] = set()
    for k in en_alerte:
        g = groupe[k]
        if g not in vrais and g not in vus:
            marque[k] = True
            vus.add(g)
    return marque

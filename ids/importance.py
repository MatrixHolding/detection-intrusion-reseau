"""Quelles variables font la décision ? Calcul sur la validation, avec le modèle de la graine 0.

    python -m ids.importance

Pour chaque famille, 1 000 flux au plus. La part d'une variable est la moyenne de sa poussée vers la famille
(valeur de Shapley exacte de l'arbre), rapportée à la somme des poussées.
"""

from __future__ import annotations

import json

import numpy as np

from ids import decoupage
from ids.donnees import RACINE
from ids.entrainer import MODELES, charger_jeu, roles
from ids.modeles import Boosting
from ids.variables import CLASSES, EMPREINTE_SYSTEME, RETENUES

SORTIE = RACINE / "resultats" / "importance.json"
PAR_FAMILLE = 1000


def importance(X: np.ndarray, y: np.ndarray, modele: Boosting) -> dict[str, dict[str, float]]:
    rng, parts = np.random.default_rng(0), {}
    for c in range(1, len(CLASSES)):
        i = np.flatnonzero(y == c)
        if not len(i):
            continue
        i = rng.choice(i, min(len(i), PAR_FAMILLE), replace=False)
        poussee = modele.raisons(X[i], y[i]).mean(0).clip(min=0)
        parts[CLASSES[c]] = dict(zip(RETENUES, (poussee / poussee.sum()).round(5).tolist()))
    return parts


if __name__ == "__main__":
    X, y, infos = charger_jeu()
    v = roles("B", y, infos) == decoupage.VALIDATION
    parts = importance(X[v], y[v], Boosting.relire(MODELES / "B_xgboost_0"))
    moyenne = {n: float(np.mean([p[n] for p in parts.values()])) for n in RETENUES}
    empreinte = {f: float(sum(p[n] for n in EMPREINTE_SYSTEME)) for f, p in parts.items()}
    SORTIE.write_text(json.dumps({"familles": parts, "moyenne": moyenne, "part_empreinte": empreinte}, ensure_ascii=False, indent=1), encoding="utf-8")
    for f, p in parts.items():
        print(f, [(n, round(p[n], 3)) for n in sorted(p, key=p.get, reverse=True)[:4]], "empreinte", round(empreinte[f], 3))
    print("moyenne", [(n, round(moyenne[n], 3)) for n in sorted(moyenne, key=moyenne.get, reverse=True)[:12]])

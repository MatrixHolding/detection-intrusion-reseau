"""Mesure la détection dans le labo : la vérité est connue, tout flux de la machine d'essais est une attaque.

    python labo/mesurer.py      écrit resultats/labo.json

Rien n'est réglé sur ces captures : le modèle est celui de `modele/`, tel quel.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from ids.detecter import Detecteur  # noqa: E402
from ids.flux import extraire, lire_trames  # noqa: E402
from ids.variables import CLASSES, matrice  # noqa: E402

CAPTURES = RACINE / "labo" / "captures"


def mesurer(detecteur: Detecteur, capture: dict) -> dict:
    bilan: dict = {}
    depart = time.perf_counter()
    with open(CAPTURES / capture["fichier"], "rb") as f:
        flux = [x for x in extraire(lire_trames(f), bilan) if x.paquets > 1]
    lecture = time.perf_counter() - depart
    df = pd.DataFrame([x.identite() | x.variables() for x in flux])
    X = matrice(df)
    v = detecteur.juger(X)
    essai = ((df.src == capture["attaquant"]) | (df.dst == capture["attaquant"])).to_numpy()
    s = v["score"][essai]
    return {"nom": capture["nom"], "trames": bilan["trames"], "secondes_lecture": round(lecture, 3), "flux": len(df), "essais": int(essai.sum()),
            "essais_signales": int((v["alerte"] & essai).sum()), "normaux_signales": int((v["alerte"] & ~essai).sum()),
            "alertes": len(detecteur.alertes(df, v, X)),
            "score_essais": [float(q) for q in np.quantile(s, (0, 0.5, 1))] if len(s) else None,
            "familles": dict(Counter(CLASSES[f] for f in v["famille"][v["alerte"]]))}


if __name__ == "__main__":
    d = Detecteur()
    sortie = [mesurer(d, c) for c in json.loads((CAPTURES / "captures.json").read_text(encoding="utf-8"))]
    (RACINE / "resultats" / "labo.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in sortie:
        print(r)

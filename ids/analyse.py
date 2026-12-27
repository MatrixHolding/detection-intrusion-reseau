"""Analyse du trafic : ce que contient le jeu avant tout apprentissage.

    python -m ids.analyse

Les effectifs portent sur le jeu entier ; les profils et les corrélations, sur la part d'entraînement seule.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ids import decoupage
from ids.donnees import RACINE, charger_cic2017
from ids.variables import CLASSES, RETENUES, TENTATIVE, VARIABLES, codes, matrice

SORTIE = RACINE / "resultats" / "analyse.json"
PROFILS = ["Flow Duration", "Total Fwd Packet", "Total Length of Bwd Packet", "Flow Packets/s", "Flow IAT Max", "FWD Init Win Bytes"]
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
DIX_MINUTES = 600_000_000


def analyser() -> dict:
    d = charger_cic2017(VARIABLES + ["etiquette", "ts", "jour"])
    y = codes(d.etiquette)
    d["fin"] = d.ts + d["Flow Duration"].astype("int64")
    r = {"flux": len(d), "etiquettes": {}, "jours": {}, "familles": {}, "protocoles": {str(k): int(n) for k, n in d.Protocol.value_counts().items()},
         "sans_duree": int((d["Flow Duration"] == 0).sum())}

    # Doublons : lignes dont les 82 variables sont identiques à celles d'une autre ligne.
    h = pd.util.hash_pandas_object(d[VARIABLES], index=False).to_numpy()
    r["doublons"] = int(pd.Series(h).duplicated().sum())
    r["vecteurs_des_deux_cotes"] = len(np.intersect1d(np.unique(h[y == 0]), np.unique(h[y > 0])))

    for (jour, e), g in d.groupby(["jour", "etiquette"], observed=True):
        if e != "BENIGN":
            r["jours"].setdefault(jour, {})[e] = [int(g.ts.min()), int(g.fin.max()), len(g)]
    for e, i in d.groupby("etiquette", observed=True).indices.items():
        r["etiquettes"][e] = {"flux": len(i), "distincts": len(np.unique(h[i]))}
    r["trafic"] = {jour: {str(t * DIX_MINUTES): int(n) for t, n in (g.ts // DIX_MINUTES).value_counts().sort_index().items()} for jour, g in d.groupby("jour")}

    role = decoupage.chronologique(d, y)
    r["parts"] = {nom: {"normaux": int(((role == k) & (y == 0)).sum()), **{CLASSES[c]: int(((role == k) & (y == c)).sum()) for c in range(1, len(CLASSES))}}
                  for nom, k in (("entrainement", 0), ("validation", 1), ("test", 2))}
    r["frontieres"] = {jour: {e: [[int(q.ts.min()), int(q.ts.max())] if len(q := g[role[g.index] == k]) else None for k in (0, 1, 2)]
                              for e, g in dj.groupby("etiquette", observed=True) if not e.endswith("Attempted")} for jour, dj in d.groupby("jour")}
    r["retires_a_la_frontiere"] = int(((role == decoupage.RETIRE) & (y != TENTATIVE)).sum())
    r["tentatives"] = int((y == TENTATIVE).sum())

    a = role == decoupage.ENTRAINEMENT
    X = matrice(d[a])
    for c, nom in enumerate(CLASSES):
        r["familles"][nom] = {v: [float(q) for q in np.quantile(X[y[a] == c, RETENUES.index(v)], QUANTILES)] for v in PROFILS}
    i = np.random.default_rng(0).choice(len(X), 200_000, replace=False)
    Z = np.sign(X[i]) * np.log1p(np.abs(X[i]))
    varie = Z.std(0) > 0
    noms, C = [v for v, k in zip(RETENUES, varie) if k], np.corrcoef(Z[:, varie], rowvar=False)
    r["constantes"] = [v for v, k in zip(RETENUES, varie) if not k]
    haut = np.argwhere(np.triu(np.abs(C) > 0.99, 1))
    r["paires_correlees"] = [[noms[j], noms[k], float(C[j, k])] for j, k in haut]
    return r


if __name__ == "__main__":
    r = analyser()
    SORTIE.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in r.items() if k not in ("trafic", "jours", "etiquettes", "familles", "paires_correlees")}, len(r["paires_correlees"]), "paires au-dessus de 0,99")

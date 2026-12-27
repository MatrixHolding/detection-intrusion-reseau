"""Les deux bancs d'essai de la littérature, sur leur découpage officiel : NSL-KDD et UNSW-NB15.

    python -m ids.bancs

Les réglages sont ceux choisis sur CIC-IDS2017 : rien n'est réglé ici, le test officiel ne sert qu'à mesurer.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ids import mesures, seuils
from ids.donnees import DOSSIER, RACINE
from ids.entrainer import ESSAIS, GRAINES
from ids.modeles import NOMS, creer

SORTIE = RACINE / "resultats" / "bancs.json"
TAUX_ANOMALIE = 0.01
# préfixe des fichiers, colonnes qui portent la réponse, colonne du type d'attaque, nom du trafic normal
BANCS = {"NSL-KDD": ("nslkdd", ["etiquette", "difficulte"], "etiquette", "normal"),
         "UNSW-NB15": ("unsw", ["id", "attack_cat", "label"], "attack_cat", "Normal")}


def encoder(appris: pd.DataFrame, *autres: pd.DataFrame) -> list[np.ndarray]:
    """Colonnes de texte en 0 / 1, avec les valeurs vues à l'entraînement ; une valeur nouvelle donne des zéros partout."""
    textes = list(appris.select_dtypes(exclude="number").columns)
    colonnes = pd.get_dummies(appris, columns=textes).columns
    return [pd.get_dummies(d, columns=textes).reindex(columns=colonnes, fill_value=0).to_numpy(np.float32) for d in (appris, *autres)]


def mesurer(nom_banc: str) -> dict:
    prefixe, reponses, type_attaque, normal = BANCS[nom_banc]
    appris, test = (pd.read_parquet(DOSSIER / f"{prefixe}_{r}.parquet") for r in ("entrainement", "test"))
    X, Xt = encoder(appris.drop(columns=reponses), test.drop(columns=reponses))
    y, yt = ((d[type_attaque].str.strip() != normal).to_numpy(np.int8) for d in (appris, test))
    connue = test[type_attaque].isin(set(appris[type_attaque])).to_numpy()
    sortie = {"appris": len(X), "test": len(Xt), "attaques_test": int(yt.sum()), "variables": X.shape[1],
              "attaques_de_type_nouveau": int((yt.astype(bool) & ~connue).sum()), "modeles": {}}
    for nom in NOMS:
        reglage = json.loads((ESSAIS / f"B_{nom}_0.json").read_text(encoding="utf-8"))["reglage"]
        for g in GRAINES:
            i = np.random.default_rng(g).permutation(len(X))
            a, v = i[: int(0.8 * len(i))], i[int(0.8 * len(i)):]
            depart = time.time()
            m = creer(nom, 2, g, **reglage).ajuster(X[a], y[a], X[v], y[v])
            duree, s, sv = time.time() - depart, m.score(Xt), m.score(X[v])[y[v] == 0]
            seuil = 0.5 if m.supervise else seuils.seuil_budget(sv, 1.0, TAUX_ANOMALIE * len(sv))
            alerte, attaque = s >= seuil, yt == 1
            r = mesures.scores(attaque, alerte) | {"aire_roc": mesures.aire_roc(attaque, s), "secondes": round(duree, 1),
                                                   "rappel_connues": float(alerte[attaque & connue].mean())}
            if (attaque & ~connue).any():
                r["rappel_nouvelles"] = float(alerte[attaque & ~connue].mean())
            sortie["modeles"].setdefault(nom, []).append(r)
            print(nom_banc, nom, g, {k: round(r[k], 4) for k in ("exactitude", "precision", "rappel", "f1", "taux_fausses_alertes", "aire_roc")}, flush=True)
    return sortie


if __name__ == "__main__":
    SORTIE.write_text(json.dumps({b: mesurer(b) for b in BANCS}, ensure_ascii=False, indent=1), encoding="utf-8")

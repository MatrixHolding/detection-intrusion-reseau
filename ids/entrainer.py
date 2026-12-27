"""Entraînement et réglage. Ce module ne calcule AUCUN score sur le test : il ne fait que l'écarter.

    python -m ids.entrainer regler   B xgboost     essaie la grille courte, garde le meilleur sur la validation
    python -m ids.entrainer graines  B xgboost     entraîne les graines 1 et 2 avec ce réglage
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ids import decoupage, mesures
from ids.donnees import RACINE, charger_cic2017
from ids.modeles import creer
from ids.reglages import GRAINES, GRILLES
from ids.variables import CLASSES, RETENUES, codes, matrice

ESSAIS = RACINE / "resultats" / "essais"
MODELES = RACINE / "modeles"


def charger_jeu() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Variables, familles et repères (temps, jour, adresses) ; les repères ne vont jamais au modèle."""
    d = charger_cic2017(RETENUES + ["etiquette", "ts", "jour", "src", "dst", "sport", "dport"])
    infos = d[["etiquette", "ts", "jour", "src", "dst", "sport", "dport"]].copy()
    infos["fin"] = infos.ts + d["Flow Duration"].astype("int64")
    for c in ("etiquette", "jour"):
        infos[c] = infos[c].astype("category")
    return matrice(d), codes(d.etiquette), infos


def roles(epreuve: str, y: np.ndarray, infos: pd.DataFrame, graine: int = 0) -> np.ndarray:
    return decoupage.aleatoire(y, graine) if epreuve == "A" else decoupage.chronologique(infos, y)


def dossier(epreuve: str, nom: str, graine: int) -> Path:
    d = MODELES / f"{epreuve}_{nom}_{graine}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _un(epreuve: str, nom: str, graine: int, reglage: dict, donnees) -> dict:
    X, y, infos = donnees
    role = roles(epreuve, y, infos, graine if epreuve == "A" else 0)
    a, v = role == decoupage.ENTRAINEMENT, role == decoupage.VALIDATION
    depart = time.time()
    modele = creer(nom, len(CLASSES), graine, **reglage).ajuster(X[a], y[a], X[v], y[v])
    duree = time.time() - depart
    s, attaque = modele.score(X[v]), y[v] != 0
    bilan = {"epreuve": epreuve, "modele": nom, "graine": graine, "reglage": reglage, "secondes": round(duree, 1),
             "appris": int(a.sum()), "validation": {"n": int(v.sum()), "precision_moyenne": mesures.precision_moyenne(attaque, s),
                                                    "aire_roc": mesures.aire_roc(attaque, s)}}
    if modele.supervise:
        bilan["validation"] |= mesures.scores(attaque, s >= 0.5)
    return bilan | {"_modele": modele}


def _garder(bilan: dict) -> None:
    modele = bilan.pop("_modele")
    d = dossier(bilan["epreuve"], bilan["modele"], bilan["graine"])
    modele.enregistrer(d)
    ESSAIS.mkdir(parents=True, exist_ok=True)
    (ESSAIS / f"{d.name}.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")


def regler(epreuve: str, nom: str, donnees) -> dict:
    essais = [_un(epreuve, nom, 0, r, donnees) for r in GRILLES.get(nom, [{}])]
    meilleur = max(essais, key=lambda e: e["validation"]["precision_moyenne"])
    meilleur["grille"] = [{"reglage": e["reglage"], "secondes": e["secondes"],
                           "precision_moyenne": e["validation"]["precision_moyenne"]} for e in essais]
    for e in essais:
        if e is not meilleur:
            e.pop("_modele")
    _garder(meilleur)
    return meilleur


def graines(epreuve: str, nom: str, donnees, liste=GRAINES[1:]) -> list[dict]:
    reglage = json.loads((ESSAIS / f"B_{nom}_0.json").read_text(encoding="utf-8"))["reglage"]
    faits = []
    for g in liste:
        b = _un(epreuve, nom, g, reglage, donnees)
        _garder(b)
        faits.append(b)
    return faits


def main(argv: list[str]) -> None:
    action, epreuve, *noms = argv
    donnees = charger_jeu()
    for nom in noms:
        faits = {"regler": lambda: [regler(epreuve, nom, donnees)], "graines": lambda: graines(epreuve, nom, donnees),
                 "toutes": lambda: graines(epreuve, nom, donnees, GRAINES)}[action]()
        for b in faits:
            v = b["validation"]
            print(f"{epreuve} {nom:12s} g{b['graine']} {b['reglage']} {b['secondes']} s · PM {v['precision_moyenne']:.6f}"
                  f" · AUC {v['aire_roc']:.6f} · fp {v.get('fp')} fn {v.get('fn')} · {b.get('grille', '')}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

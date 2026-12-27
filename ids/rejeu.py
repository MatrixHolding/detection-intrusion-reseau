"""Rejeu d'une journée du jeu de test : les vraies étiquettes sont connues, chaque alerte est donc jugée."""

from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq

from ids import decoupage
from ids.donnees import DOSSIER, RACINE, charger_cic2017
from ids.variables import CLASSES, RETENUES, codes, matrice

JOURS = {"lundi": "trafic normal seul", "mardi": "mots de passe FTP et SSH", "mercredi": "DoS et Heartbleed",
         "jeudi": "attaques web, infiltration", "vendredi": "botnet, balayage, DDoS"}


class RejeuAbsent(RuntimeError):
    """Les données du rejeu ne sont pas sur cette machine."""


def fichier(jour: str):
    return DOSSIER / f"rejeu_{jour}.parquet"


def preparer() -> dict[str, int]:
    """Écrit la part de test de l'épreuve chronologique, jour par jour."""
    d = charger_cic2017(RETENUES + ["etiquette", "ts", "jour", "src", "dst", "sport", "dport"])
    d["fin"] = d.ts + d["Flow Duration"].astype("int64")
    d = d[decoupage.chronologique(d, codes(d.etiquette)) == decoupage.TEST]
    compte = {}
    for jour in JOURS:
        part = d[d.jour == jour].sort_values("ts", kind="stable")
        part.drop(columns=["jour", "fin"]).to_parquet(fichier(jour), index=False)
        compte[jour] = len(part)
    return compte


def rejouer(detecteur, jour: str) -> dict:
    if not fichier(jour).exists():
        raise RejeuAbsent("le jeu de test n'est pas sur cette machine, « make donnees » le télécharge")
    df = pq.read_table(fichier(jour)).to_pandas()
    X, y = matrice(df), codes(df.etiquette)
    v = detecteur.juger(X)
    attaque, alerte = y != 0, v["alerte"]
    manquees = attaque & ~alerte
    return {"nom": f"Rejeu du {jour}", "jour": jour, "debut": int(df.ts.min()), "fin": int(df.ts.max()), "secondes": None,
            "verite": {"attaques": int(attaque.sum()), "trouvees": int((attaque & alerte).sum()), "manquees": int(manquees.sum()),
                       "fausses": int((~attaque & alerte).sum()), "normaux": int((~attaque).sum()),
                       "familles": {CLASSES[c]: [int((alerte & (y == c)).sum()), int((y == c).sum())] for c in np.unique(y[attaque])}}} | detecteur.resumer(df, v, X, attaque)


def bilan() -> dict[str, dict]:
    """Ce qu'un analyste lirait sur la part de test, jour par jour : flux signalés et alertes regroupées."""
    from ids.detecter import Detecteur

    detecteur, sortie = Detecteur(), {}
    for jour in JOURS:
        r = rejouer(detecteur, jour)
        sortie[jour] = r["verite"] | {"alertes": len(r["alertes"]), "alertes_fausses": sum(a["juste"] is False for a in r["alertes"])}
    (RACINE / "resultats" / "rejeu.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return sortie


if __name__ == "__main__":
    print(preparer())
    print({j: b["alertes"] for j, b in bilan().items()})

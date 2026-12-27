"""Contrôle de parité : nos flux contre ceux du jeu publié, sur une vraie tranche de capture.

La tranche commence au milieu de la journée. On ne compare donc que les flux publiés entièrement
contenus dans la tranche, et dont la paire de machines n'avait pas d'échange déjà ouvert avant.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ids.donnees import DOSSIER, RACINE
from ids.flux import DELAI_FLUX, extraire, lire_trames
from ids.variables import VARIABLES

CLE = ["src", "sport", "dst", "dport", "Protocol", "ts"]
TRANCHE = DOSSIER / "mardi_tranche.pcapng"
RAPPORT = RACINE / "resultats" / "parite.json"
SEUIL = 0.99


def flux_en_tableau(flux) -> pd.DataFrame:
    df = pd.DataFrame([f.identite() | f.variables() | {"paquets": f.paquets} for f in flux])
    return df.astype({v: np.float32 for v in VARIABLES}) if len(df) else df


def comparer(chemin=TRANCHE) -> dict:
    bilan: dict = {}
    with open(chemin, "rb") as f:
        nous = flux_en_tableau(extraire(lire_trames(f), bilan))
    debut, fin = bilan["debut"], bilan["fin"]
    publie = pq.read_table(DOSSIER / "cic2017.parquet", filters=[("jour", "==", "mardi")]).to_pandas()
    publie["fin"] = publie.ts + publie["Flow Duration"].astype("int64")
    publie["paire"] = [tuple(sorted(((a, b), (c, d)))) + (e,) for a, b, c, d, e in
                       zip(publie.src, publie.sport, publie.dst, publie.dport, publie.Protocol)]
    deja = set(publie.paire[(publie.ts < debut) & (publie.fin >= debut - DELAI_FLUX)])
    # float32 arrondit les longues durées à 8 µs près : la borne de fin en tient compte.
    dedans = publie[(publie.ts >= debut) & (publie.fin <= fin - 16)]
    attendus = dedans[~dedans.paire.isin(deja)]
    joints = attendus.merge(nous, on=CLE, how="left", suffixes=("", "_nous"), indicator=True)
    trouves = joints[joints._merge == "both"]
    egal = {}
    for v in VARIABLES:
        a, b = trouves[v].to_numpy(), trouves[v if v in CLE else v + "_nous"].to_numpy()
        egal[v] = float(np.isclose(a, b, rtol=1e-5, atol=1e-6).mean())
    return {
        "paquets": bilan["trames"], "debut_us": debut, "fin_us": fin,
        "flux_publies_dans_la_tranche": len(dedans), "ecartes_deja_ouverts": len(dedans) - len(attendus),
        "attendus": len(attendus), "retrouves": len(trouves), "part_retrouves": len(trouves) / len(attendus),
        "doublons_de_cle": int(attendus.duplicated(CLE).sum()),
        "egalite_par_variable": dict(sorted(egal.items(), key=lambda x: x[1])),
        "variables_sous_le_seuil": sorted(v for v, e in egal.items() if e < SEUIL),
        "etiquettes": trouves.etiquette.value_counts().to_dict(),
    }


if __name__ == "__main__":
    r = comparer()
    RAPPORT.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "egalite_par_variable"}, ensure_ascii=False, indent=1))
    print("les plus basses :", list(r["egalite_par_variable"].items())[:12])

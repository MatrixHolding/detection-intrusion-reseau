"""Analyse faite après l'ouverture du test : pourquoi une attaque connue passe inaperçue sur un autre réseau.

Rien ici ne change un modèle, un seuil ou un critère. Quatre questions, un fichier `resultats/transfert.json` :

    ssh       ce qui sépare les essais de mots de passe SSH de 2017, de 2018 et du labo, vu par le modèle
    fausses   ce que sont les flux dits normaux de 2018 que le modèle signale
    rafales   combien de connexions SSH une même source ouvre par minute, en attaque et en trafic normal
    elargi    ce que change, sur le labo, un modèle qui a appris sur les deux réseaux

    python -m ids.transfert
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ids import decoupage
from ids.donnees import DOSSIER, JOURS_2018, RACINE
from ids.entrainer import ESSAIS, charger_jeu, roles
from ids.epreuves import colonnes_sans_empreinte
from ids.evaluer import relire
from ids.flux import extraire, lire_trames
from ids.modeles import creer
from ids.variables import CLASSES, RETENUES, codes, matrice

SORTIE = RACINE / "resultats" / "transfert.json"
CAPTURES = RACINE / "labo" / "captures"
RESEAU_2018 = "172.31."  # adresses des machines du jeu 2018
SSH = {"2017": "SSH-Patator", "2018": "SSH-BruteForce"}
COMPAREES = ["Flow Duration", "Bwd IAT Std", "Fwd Packet Length Max", "Bwd Packet Length Max", "Bwd Init Win Bytes", "FWD Init Win Bytes"]


def remplacements(score, depart: np.ndarray, repere: np.ndarray, seuil: float = 0.5, maximum: int = 10) -> list[dict]:
    """Remplace une à une les valeurs de `depart` par celles de `repere`, la plus utile d'abord, jusqu'à passer le seuil."""
    x, suite = depart.astype(np.float32), []
    for _ in range(maximum):
        essais = np.repeat(x[None], len(x), 0)
        np.fill_diagonal(essais, repere)
        s = score(essais)
        i = int(s.argmax())
        suite.append({"rang": i, "de": float(x[i]), "a": float(repere[i]), "score": float(s[i])})
        x[i] = repere[i]
        if s[i] >= seuil:
            break
    return suite


def par_minute(d: pd.DataFrame) -> pd.Series:
    """Nombre de connexions par source, cible et minute."""
    return d.groupby([d.src.astype(str), d.dst.astype(str), d.ts // 60_000_000]).size()


def refusees(d: pd.DataFrame) -> np.ndarray:
    """Vrai pour un essai de connexion refusé : aucun octet utile dans aucun sens, et une fin par RST."""
    vide = (d["Total Length of Fwd Packet"] == 0) & (d["Total Length of Bwd Packet"] == 0)
    return (vide & (d["RST Flag Count"] > 0)).to_numpy()


def flux_du_labo(fiche: dict) -> tuple[pd.DataFrame, np.ndarray]:
    with open(CAPTURES / fiche["fichier"], "rb") as f:
        d = pd.DataFrame([x.identite() | x.variables() for x in extraire(lire_trames(f), {}) if x.paquets > 1])
    return d, ((d.src == fiche["attaquant"]) | (d.dst == fiche["attaquant"])).to_numpy()


def _lire(fichier: str, filtre) -> pd.DataFrame:
    return pq.read_table(DOSSIER / fichier, columns=RETENUES + ["etiquette", "ts", "src", "dst", "dport"], filters=filtre).to_pandas()


def comparer_ssh(modele, labo: pd.DataFrame, calme: list[pd.DataFrame]) -> tuple[dict, dict]:
    """`labo` : les essais SSH du labo ; `calme` : les connexions SSH normales de chaque capture du labo."""
    jeux = {"2017": _lire("cic2017.parquet", [("dport", "==", 22)]), "2018": _lire("cic2018_14-02.parquet", [("dport", "==", 22)])}
    attaques = {a: d[d.etiquette == SSH[a]] for a, d in jeux.items()} | {"labo": labo}
    medianes = {a: np.median(matrice(d), axis=0) for a, d in attaques.items()}
    suites = {a: [r | {"variable": RETENUES[r.pop("rang")]} for r in remplacements(modele.score, medianes[a], medianes["2017"])] for a in ("2018", "labo")}
    ssh = {"flux": {a: len(d) for a, d in attaques.items()},
           "medianes": {v: {a: float(m[RETENUES.index(v)]) for a, m in medianes.items()} for v in COMPAREES},
           "score_du_flux_median": {a: float(modele.score(m[None].astype(np.float32))[0]) for a, m in medianes.items()}, "remplacements": suites}
    rafales = {a: {"attaque_mediane": float(par_minute(d).median())} for a, d in attaques.items()}
    # 2018 n'a pas de maximum normal : un flux normal sur cinq a été gardé, ce compte serait trop petit.
    rafales["2017"]["normal_max"] = int(par_minute(jeux["2017"][jeux["2017"].etiquette == "BENIGN"]).max())
    rafales["labo"]["normal_max"] = max(int(par_minute(d).max()) for d in calme)
    return ssh, rafales


def fausses_2018(modele, sans_empreinte) -> dict:
    trouvees, vues = [], {}
    for jour in JOURS_2018:
        d = _lire(f"cic2018_{jour}.parquet", None)
        X, e = matrice(d), d.etiquette.astype(str).to_numpy()
        p = modele.proba(X)
        a, b = 1 - p[:, 0] >= 0.5, sans_empreinte.score(X[:, colonnes_sans_empreinte()]) >= 0.5
        for k in np.unique(e):
            n, x, y = vues.get(k, (0, 0, 0))
            vues[k] = (n + int((e == k).sum()), x + int(a[e == k].sum()), y + int(b[e == k].sum()))
        f = d[a & (e == "BENIGN")].assign(famille=p[a & (e == "BENIGN"), 1:].argmax(1) + 1)
        trouvees.append(f)
    f = pd.concat(trouvees)
    ports = f.dport.value_counts()
    return {"flux": len(f), "balayage": int((f.famille == CLASSES.index("Balayage")).sum()), "refusees": int(refusees(f).sum()),
            "externes": int((~f.src.astype(str).str.startswith(RESEAU_2018)).sum()), "sources": int(f.src.nunique()), "cibles": int(f.dst.nunique()),
            "ports": {int(p): int(n) for p, n in ports.head(4).items()}, "nombre_ports": len(ports),
            "par_etiquette": {k: {"flux": n, "reference": x, "sans_empreinte": y} for k, (n, x, y) in vues.items()}}


def elargir(modele, sans_empreinte, labo: list[tuple[dict, pd.DataFrame, np.ndarray]]) -> dict:
    """Même modèle, même réglage, avec en plus les attaques de 2018 et un flux normal gardé sur cinq. Le labo reste un réseau jamais vu."""
    X, y, infos = charger_jeu()
    role = roles("B", y, infos)
    a, v = role == decoupage.ENTRAINEMENT, role == decoupage.VALIDATION
    Xs, ys, Xv, yv = [X[a]], [y[a]], X[v], y[v]
    del X
    ajoutes = {}
    for jour in JOURS_2018:
        d = _lire(f"cic2018_{jour}.parquet", None)
        c = codes(d.etiquette)
        garde = (c > 0) | ((c == 0) & (np.arange(len(d)) % 5 == 0))
        Xs.append(matrice(d[garde]))
        ys.append(c[garde])
        for k in np.unique(c[garde]):
            ajoutes[CLASSES[k]] = ajoutes.get(CLASSES[k], 0) + int((c[garde] == k).sum())
    reglage = json.loads((ESSAIS / "B_xgboost_0.json").read_text(encoding="utf-8"))["reglage"]
    neuf = creer("xgboost", len(CLASSES), 0, **reglage).ajuster(np.concatenate(Xs), np.concatenate(ys), Xv, yv)
    captures = []
    for fiche, d, essai in labo:
        L = matrice(d)
        vus = {"reference": modele.score(L), "sans_empreinte": sans_empreinte.score(L[:, colonnes_sans_empreinte()]), "elargi": neuf.score(L)}
        captures.append({"nom": fiche["nom"], "attaque": int(essai.sum()), "normaux": int((~essai).sum())}
                        | {k: {"trouvees": int((s[essai] >= 0.5).sum()), "fausses": int((s[~essai] >= 0.5).sum())} for k, s in vus.items()})
    return {"ajoutes": ajoutes, "captures": captures}


def main() -> int:
    modele, sans = relire("B", "xgboost", 0), relire("V", "xgboost-sans-empreinte", 0)
    labo = [(f, *flux_du_labo(f)) for f in json.loads((CAPTURES / "captures.json").read_text(encoding="utf-8"))]
    essais_ssh = next(d[e] for f, d, e in labo if f["fichier"] == "mots-de-passe.pcap")
    ssh, rafales = comparer_ssh(modele, essais_ssh, [d[~e & (d.dport == 22)] for _, d, e in labo])
    sortie = {"ssh": ssh, "rafales": rafales, "fausses": fausses_2018(modele, sans), "elargi": elargir(modele, sans, labo)}
    SORTIE.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(sortie, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

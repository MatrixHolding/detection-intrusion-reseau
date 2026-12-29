"""La chaîne complète : une capture entre, des alertes expliquées sortent."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from ids import seuils
from ids.donnees import RACINE
from ids.flux import CaptureIllisible, Flux, extraire, lire_trames
from ids.modeles import AutoEncodeur, Boosting
from ids.variables import CLASSES, LIBELLES, RETENUES, matrice

MODELE = RACINE / "modele"
FLUX_MAX = 600_000  # la plus grosse journée de CIC-IDS2017 en compte 547 557
ALERTES_MAX = 10_000  # la plus chargée des journées rejouées en donne 60
LOT = 10_000  # flux mis en tableau à la fois
INVISIBLES = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]")  # dans un nom de fichier, ils piloteraient le terminal
NOMS_PROTOCOLES = {6: "TCP", 17: "UDP", 1: "ICMP", 132: "SCTP", 2: "IGMP", 0: "autre"}


def lisible(valeur: float, unite: str) -> str:
    """« 57 µs », « 1,8 s », « 12 ko »."""
    v = float(valeur)
    if unite == "us":
        for limite, pas, nom in ((1e3, 1, "µs"), (1e6, 1e3, "ms"), (np.inf, 1e6, "s")):
            if abs(v) < limite:
                v, unite = v / pas, nom
                break
    elif unite in ("o", "o/s"):
        for limite, pas, nom in ((1e3, 1, "o"), (1e6, 1e3, "ko"), (1e9, 1e6, "Mo"), (np.inf, 1e9, "Go")):
            if abs(v) < limite:
                v, unite = v / pas, unite.replace("o", nom, 1)
                break
    elif unite == "/s" and abs(v) >= 1e4:
        v, unite = v / 1e3, "k/s"
    elif unite == "n":
        unite = ""
    texte = f"{v:.0f}" if v == int(v) or abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 1 else f"{v:.2g}"
    return f"{texte.replace('.', ',')} {unite}".strip()


class Detecteur:
    """Modèle, réglages et repères du trafic normal, relus depuis le dossier `modele/`."""

    def __init__(self, dossier: Path = MODELE):
        self.reglage = json.loads((dossier / "reglage.json").read_text(encoding="utf-8"))
        if self.reglage["variables"] != RETENUES:
            raise RuntimeError("le modèle n'a pas été entraîné avec ces variables : relancer l'entraînement")
        self.arbres, self.auto = Boosting.relire(dossier), AutoEncodeur.relire(dossier)

    def juger(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Score, famille la plus probable et décision, flux par flux."""
        p = self.arbres.proba(X)
        score, etrangete = 1.0 - p[:, 0], self.auto.score(X)
        famille = p[:, 1:].argmax(1) + 1 if len(X) else np.zeros(0, int)
        return {"score": score, "etrangete": etrangete, "famille": famille,
                "alerte": seuils.decider(score, etrangete, self.reglage)}

    def raisons(self, X: np.ndarray, famille: np.ndarray) -> list[list[dict]]:
        """Pour chaque flux, les 3 variables qui ont le plus poussé vers sa famille, avec leur plage habituelle."""
        return [[self._raison(i, x[i], p[i]) for i in np.argsort(-p)[:3]] for x, p in zip(X, self.arbres.raisons(X, famille))]

    def _raison(self, i: int, x: float, poids: float) -> dict:
        nom, unite = LIBELLES[RETENUES[i]]
        bas, haut = self.reglage["plage_normale"][RETENUES[i]]
        protocole = RETENUES[i] == "Protocol"  # un numéro de protocole n'a pas de « plage habituelle »
        return {"variable": nom, "valeur": NOMS_PROTOCOLES.get(int(x), str(int(x))) if protocole else lisible(x, unite),
                "habituel": "" if protocole else f"{lisible(bas, unite)} à {lisible(haut, unite)}",
                "poids": round(float(poids), 2), "x": float(x), "bas": bas, "haut": haut}

    def alertes(self, df: pd.DataFrame, verdict: dict[str, np.ndarray], X: np.ndarray,
                attaque: np.ndarray | None = None) -> tuple[list[dict], int]:
        """Regroupe les flux en alerte par source, cible et fenêtre de 60 s, puis explique le plus net.

        Rend les alertes, la plus sûre en premier, et leur nombre total. Au-delà de ALERTES_MAX, seules les plus sûres
        sont expliquées : des milliers de sources inventées ne doivent ni remplir la mémoire ni figer la page.
        `attaque` n'est connu que dans un rejeu : une alerte est alors dite juste si elle contient une vraie attaque.
        """
        ts, dport, duree = df.ts.to_numpy(), df.dport.to_numpy(), df["Flow Duration"].to_numpy().astype("int64")
        groupe = seuils.grouper(ts, df.src.to_numpy(), df.dst.to_numpy(), verdict["alerte"])
        ordre = np.argsort(groupe, kind="stable")
        lots = np.split(ordre, np.searchsorted(groupe[ordre], range(groupe.max(initial=-1) + 1)))[1:]
        surete = [(-round(float(verdict["score"][i].max()), 6), int(ts[i].min())) for i in lots]
        sortie, tetes = [], []
        for g in sorted(range(len(lots)), key=surete.__getitem__)[:ALERTES_MAX]:
            i = lots[g]
            familles = Counter(CLASSES[f] for f in verdict["famille"][i])
            principale = familles.most_common(1)[0][0]
            semblables = i[verdict["famille"][i] == CLASSES.index(principale)]
            tete = semblables[verdict["score"][semblables].argmax()]
            tetes.append(tete)
            ports = np.unique(dport[i]).tolist()
            sortie.append({
                "numero": g + 1, "debut": surete[g][1], "fin": int((ts[i] + duree[i]).max()),
                "source": df.src.iloc[tete], "cible": df.dst.iloc[tete], "ports": ports[:12], "nombre_ports": len(ports),
                "protocole": NOMS_PROTOCOLES.get(int(df.Protocol.iloc[tete]), "autre"),
                "famille": principale, "familles": dict(familles), "flux": len(i),
                "score": -surete[g][0],
            } | ({} if attaque is None else {"juste": bool(attaque[i].any())}))
        for a, r in zip(sortie, self.raisons(X[tetes], verdict["famille"][tetes]) if tetes else []):
            a["raisons"] = r
        return sortie, len(lots)

    def resumer(self, df: pd.DataFrame, v: dict[str, np.ndarray], X: np.ndarray, attaque: np.ndarray | None = None) -> dict:
        """Ce que lit l'analyste : comptes, alertes regroupées, frise."""
        alertes, total = self.alertes(df, v, X, attaque)
        return {"flux": len(df), "juges": len(df), "un_paquet": 0, "flux_en_alerte": int(v["alerte"].sum()),
                "familles": dict(Counter(CLASSES[f] for f in v["famille"][v["alerte"]])),
                "alertes": alertes, "alertes_total": total, "chronologie": _chronologie(df.ts.to_numpy(), v["alerte"])}

    def analyser_flux(self, flux: Iterable[Flux], attaquant: str | None = None) -> dict:
        """Verdict sur une liste de flux. Un flux d'un seul paquet n'existe pas dans le jeu : il n'est pas jugé.

        `attaquant` n'est connu que pour les captures du labo : le résultat dit alors combien de ses flux sont trouvés.
        """
        tous = list(flux)
        juges = [f for f in tous if f.paquets > 1]
        if not juges:
            return {"flux": len(tous), "juges": 0, "un_paquet": len(tous), "flux_en_alerte": 0,
                    "familles": {}, "alertes": [], "alertes_total": 0, "chronologie": []}
        df = pd.concat([pd.DataFrame([f.identite() | f.variables() for f in juges[k:k + LOT]]) for k in range(0, len(juges), LOT)], ignore_index=True)
        X = matrice(df)
        v, attaque = self.juger(X), None if attaquant is None else ((df.src == attaquant) | (df.dst == attaquant)).to_numpy()
        connu = {} if attaque is None else {"labo": {"attaques": int(attaque.sum()), "trouvees": int((attaque & v["alerte"]).sum())}}
        return self.resumer(df, v, X, attaque) | {"flux": len(tous), "un_paquet": len(tous) - len(juges)} | connu

    def analyser(self, source: Path | BinaryIO, nom: str = "", attaquant: str | None = None) -> dict:
        """Analyse une capture. Lève CaptureIllisible si elle ne peut pas être lue en entier."""
        depart, bilan = time.time(), {}
        with open(source, "rb") if isinstance(source, Path) else nullcontext(source) as f:
            flux = list(extraire(lire_trames(f), bilan, FLUX_MAX))
        if not flux:
            raise CaptureIllisible(f"aucun paquet IP parmi les {bilan['trames']} trames de ce fichier")
        resultat = self.analyser_flux(flux, attaquant)
        return {"nom": INVISIBLES.sub("?", nom or Path(str(getattr(source, "name", ""))).name), "trames": bilan["trames"], "sans_ip": bilan["sans_ip"],
                "debut": bilan["debut"], "fin": bilan["fin"], "secondes": round(time.time() - depart, 2)} | resultat


def _chronologie(ts: np.ndarray, alerte: np.ndarray, tranches: int = 60) -> list[dict]:
    """Flux normaux et en alerte par tranche de temps, pour la frise de la page."""
    debut, fin = int(ts.min()), int(ts.max())
    pas = max((fin - debut) // tranches + 1, 1)
    rang = (ts - debut) // pas
    n = int(rang.max()) + 1
    total, rouges = np.bincount(rang, minlength=n), np.bincount(rang[alerte], minlength=n)
    return [{"t": debut + k * pas, "normaux": int(total[k] - rouges[k]), "alertes": int(rouges[k])} for k in range(n)]

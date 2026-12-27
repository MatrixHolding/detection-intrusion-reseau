"""Assemble le dossier `modele/` de l'application : les fichiers évalués, copiés tels quels, et leur réglage.

    python -m ids.assembler

Une fois le test ouvert, écrit aussi `resultats/page.json` : ce que la page dit de la qualité du modèle.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ids import decoupage, leviers
from ids.detecter import MODELE
from ids.entrainer import MODELES, charger_jeu, roles
from ids.variables import RETENUES

GRAINE = 0


def plage_normale(X: np.ndarray) -> dict[str, list[float]]:
    """Neuf flux normaux sur dix tombent entre ces deux valeurs : le repère montré à côté de chaque alerte."""
    bas, haut = np.quantile(X, (0.05, 0.95), axis=0)
    return {v: [float(b), float(h)] for v, b, h in zip(RETENUES, bas, haut)}


def assembler(donnees, reglage: dict, cible: Path = MODELE) -> None:
    X, y, infos = donnees
    appris = (roles("B", y, infos) == decoupage.ENTRAINEMENT) & (y == 0)
    arbres = "xgboost" if reglage["poids"] == 1 else f"xgboost-poids{reglage['poids']}"
    cible.mkdir(exist_ok=True)
    for nom, fichiers in ((arbres, ("arbres.ubj", "arbres.json")), ("autoencodeur", ("autoencodeur.pt",))):
        for f in fichiers:
            shutil.copyfile(MODELES / f"B_{nom}_{GRAINE}" / f, cible / f)
    fiche = reglage | {"variables": RETENUES, "plage_normale": plage_normale(X[appris])}
    (cible / "reglage.json").write_text(json.dumps(fiche, ensure_ascii=False, indent=1), encoding="utf-8")


def qualite(essais: dict) -> dict:
    """Les phrases et le tableau de la page, depuis les mesures du test (`test_leviers.json`)."""
    avant, apres = essais[str(GRAINE)]["reference"], essais[str(GRAINE)]["avis"]
    fr = lambda x, d=1: f"{x:.{d}f}".replace(".", ",").removesuffix(",0")
    pluriel = apres["fausses_par_heure"] >= 2
    milliers = f"{sum(n for _, n in apres['rappel_par_famille'].values()):,}".replace(",", "\u202f")
    return {
        "familles": [{"nom": f, "trouves": k, "total": n} for f, (k, n) in apres["rappel_par_famille"].items()],
        "phrases": [
            f"{fr(apres['fausses_par_heure'])} fausse{'s' * pluriel} alerte{'s' * pluriel} par heure de trafic normal, contre {fr(avant['fausses_par_heure'])} avant réglage.",
            f"Mesuré sur {fr(apres['heures'])} heures de CIC-IDS2017 gardées à part : {fr(100 * apres['rappel'], 2)} % des {milliers} flux d'attaque sont retrouvés.",
            "Ces chiffres valent pour ce réseau et ces attaques. Sur un autre réseau ou devant une attaque nouvelle, le modèle en manque beaucoup plus : le rapport donne les mesures."],
    }


def main() -> None:
    reglage = json.loads(leviers.REGLAGES.read_text(encoding="utf-8"))["graines"][str(GRAINE)]["etapes"]["avis"]["reglage"]
    assembler(charger_jeu(), reglage)
    print(f"{MODELE} : {reglage}")
    mesures = leviers.REGLAGES.with_name("test_leviers.json")
    if mesures.exists():
        mesures.with_name("page.json").write_text(json.dumps(qualite(json.loads(mesures.read_text(encoding="utf-8"))), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

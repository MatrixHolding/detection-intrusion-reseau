"""Prépare les trois fichiers à rendre dans `livraison/`, puis les déplie ailleurs et vérifie qu'ils marchent.

    python uat/livrer.py      code 0 bon, 1 échec

projet.zip            le code, les modèles, les captures du labo et les résultats. Sans les jeux de données, que
                      « make donnees » reprend chez leurs auteurs, et sans le rapport, livré à part.
rapport.pdf           le rapport compilé
rapport-overleaf.zip  ses sources, à compiler avec XeLaTeX
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "livraison"
PROJET = (".gitignore", ".gitattributes", ".github", "ids", "tests", "web", "uat", "labo", "modele", "modeles", "resultats", "docs", "pyproject.toml", "uv.lock", "Makefile",
          "README.md")
RAPPORT = ("main.tex", "chiffres.tex", "references.bib", "sections", "figures", "tableaux", "polices")
IGNORES = {"__pycache__", ".DS_Store", ".pytest_cache"}
ENVIRONNEMENT = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")} | {"PYTHONDONTWRITEBYTECODE": "1"}


def fichiers(racine: Path, noms) -> list[Path]:
    trouves = [f for n in noms for f in ([racine / n] if (racine / n).is_file() else sorted((racine / n).rglob("*"))) if f.is_file()]
    return [f for f in trouves if not IGNORES & set(f.relative_to(racine).parts)]


def archiver(cible: Path, racine: Path, noms, dossier: str) -> int:
    liste = fichiers(racine, noms)
    fuites = [str(f.relative_to(racine)) for f in liste if str(Path.home()).encode() in f.read_bytes()]
    if fuites:
        raise SystemExit(f"chemin personnel dans {fuites}")
    with zipfile.ZipFile(cible, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in liste:
            z.write(f, Path(dossier) / f.relative_to(racine))
    return len(liste)


def deplier(archive: Path, ou: Path) -> Path:
    with zipfile.ZipFile(archive) as z:
        z.extractall(ou)
    return next(ou.iterdir())


def lancer(ou: Path, *commande: str, attendus=(0,)) -> str:
    r = subprocess.run(commande, cwd=ou, env=ENVIRONNEMENT, capture_output=True, encoding="utf-8")
    if r.returncode not in attendus:
        raise SystemExit(f"{' '.join(commande)} : code {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


def verifier_projet(archive: Path) -> str:
    """Installe l'archive dans un dossier vide : mêmes alertes qu'ici, et tests verts sans les données."""
    capture = ("detecter", "labo/captures/balayage.pcap", "--json")
    ici = json.loads(lancer(RACINE, str(RACINE / ".venv/bin/ids"), *capture, attendus=(1,)))["alertes"]
    with tempfile.TemporaryDirectory(prefix="ids-livre-") as t:
        p = deplier(archive, Path(t))
        lancer(p, "uv", "sync", "--frozen", "--quiet")
        ailleurs = json.loads(lancer(p, str(p / ".venv/bin/ids"), *capture, attendus=(1,)))["alertes"]
        if ici != ailleurs:
            raise SystemExit("l'archive ne rend pas les mêmes alertes")
        return lancer(p, str(p / ".venv/bin/python"), "-W", "ignore", "-m", "pytest", "--ignore", "tests/test_page.py").strip().splitlines()[-1]


def verifier_rapport(archive: Path, pdf: Path) -> str:
    texte = lambda f: subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, encoding="utf-8", check=True).stdout
    with tempfile.TemporaryDirectory(prefix="ids-rapport-") as t:
        r = deplier(archive, Path(t))
        lancer(r, "tectonic", "-X", "compile", "main.tex")
        if texte(r / "main.pdf") != texte(pdf):
            raise SystemExit("les sources ne redonnent pas le PDF")
    return f"{texte(pdf).count(chr(12))} pages"


def main() -> int:
    SORTIE.mkdir(exist_ok=True)
    projet, sources, pdf = SORTIE / "projet.zip", SORTIE / "rapport-overleaf.zip", SORTIE / "rapport.pdf"
    n = archiver(projet, RACINE, PROJET, "ids-sujet8")
    print(f"projet.zip : {n} fichiers, {projet.stat().st_size / 1e6:.1f} Mo, déplié ailleurs : {verifier_projet(projet)}", flush=True)
    shutil.copyfile(RACINE / "rapport" / "rapport.pdf", pdf)
    n = archiver(sources, RACINE / "rapport", RAPPORT, "rapport")
    print(f"rapport.pdf : {verifier_rapport(sources, pdf)}, redonnées à l'identique par rapport-overleaf.zip ({n} fichiers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""U8. Le rapport : aucun chiffre de mesure tapé à la main, aucune référence cassée, un PDF à jour.

    python uat/rapport.py      code 0 bon, 1 échec, 3 PDF absent

Un nombre du texte vient de \\val (calculé par le projet) ou de \\src (lu dans un article cité). Les autres
nombres admis sont ci-dessous, avec leur raison ; tout ce qui reste est signalé avec son fichier et sa ligne.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
RAPPORT = RACINE / "rapport"
PDF = RAPPORT / "rapport.pdf"

SANS_TEXTE = [r"(?<!\\)%.*",  # commentaires
              r"\\(?:cite|label|ref|input|val|src|url|includegraphics|captionof|hspace|vspace|setlength|addtolength|rule|fontsize|begin|end|cmidrule|multicolumn)\*?(?:\([^)]*\))?(?:\[[^]]*\])?(?:\{(?:[^{}]|\{[^{}]*\})*\})+",
              r"\\\\\[[^]]*\]", r"\b[\d.,]+\s*(?:\\(?:linewidth|textwidth|textheight|baselineskip)|(?:cm|mm|pt|em|ex)\b)"]
BLOCS = r"\\begin\{(lstlisting|tikzpicture|verbatim)\}.*?\\end\{\1\}|\\\[.*?\\\]"  # code, schémas et formules
ADMIS = [(r"(?:CSE-)?CIC-IDS\s?20\d\d|NSL-KDD|KDD(?:Cup| Cup)?\s?'?99|UNSW-NB15|BoT-IoT", "nom d'un jeu de données"),
         (r"SHA-256|F1|ID3|IPv[46]|TCP/IP|M4 Pro|802\.\w+|AES-\d+", "nom d'une méthode, d'une norme ou d'une machine"),
         (r"\b(?:19|20)\d\d\b", "année"),
         (r"\b\d{1,2}(?:er)?~?\s?(?:janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre)", "date"),
         (r"\\texttt\{[^{}]*\}", "nom de fichier, adresse, port ou version"),
         (r"(?:objectifs?|semaines?|étapes?|sujet|chapitres?)[~\s]\d\b(?![,.]\d)", "numéro d'une partie")]


def chiffres_tapes() -> list[str]:
    trouves = []
    for f in sorted(RAPPORT.glob("sections/*.tex")):
        texte = re.sub(BLOCS, lambda m: "\n" * m[0].count("\n"), f.read_text(encoding="utf-8"), flags=re.S)
        for motif in [*SANS_TEXTE, *(m for m, _ in ADMIS)]:
            texte = re.sub(motif, lambda m: " " + "\n" * m[0].count("\n"), texte)
        for i, ligne in enumerate(texte.split("\n"), 1):
            trouves += [f"{f.name}:{i} « {ligne[max(0, m.start() - 30):m.end() + 20].strip()} »" for m in re.finditer(r"\d[\d.,~]*", ligne)]
    return trouves


def cles_inconnues() -> list[str]:
    connues = set(json.loads((RACINE / "resultats" / "resultats.json").read_text(encoding="utf-8")))
    return sorted({c for f in RAPPORT.glob("sections/*.tex") for c in re.findall(r"\\val(?:\[[^]]*\])?\{([^}]*)\}", f.read_text(encoding="utf-8"))} - connues)


def controler() -> tuple[int, str]:
    if not PDF.exists():
        return 3, "rapport.pdf absent"
    texte = subprocess.run(["pdftotext", "-layout", PDF, "-"], capture_output=True, encoding="utf-8", check=True).stdout
    pages = texte.count("\f")
    cassees = len(re.findall(r"\?\?|\[\?\]", texte))
    sources = [*RAPPORT.glob("sections/*.tex"), *RAPPORT.glob("tableaux/*.tex"), *RAPPORT.glob("figures/*.*"), *RAPPORT.glob("*.tex"), RAPPORT / "references.bib"]
    perime = [f.name for f in sources if f.stat().st_mtime > PDF.stat().st_mtime]
    tapes, inconnues = chiffres_tapes(), cles_inconnues()
    for t in tapes + inconnues + perime:
        print("à voir :", t)
    mesure = f"{pages} pages, {len(tapes)} chiffre tapé à la main, {cassees} référence cassée"
    return (1 if tapes or cassees or inconnues or perime else 0), mesure + (" ; PDF plus ancien que ses sources" if perime else "")


if __name__ == "__main__":
    code, mesure = controler()
    print(mesure)
    sys.exit(code)

"""U9. Une copie neuve du projet s'installe et passe seule, et deux passes de même tirage rendent les mêmes chiffres.

    python uat/copie_neuve.py      code 0 bon, 1 échec, 3 données absentes

Deux dossiers vides reçoivent le code, sans modèle ni résultat. Leurs données sont un flux sur dix de CIC-IDS2017 ;
les étiquettes de moins de 500 flux sont gardées entières, sinon elles disparaîtraient.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
SORTIE = RACINE / "resultats" / "copie_neuve.json"
UN_SUR, ENTIERES = 10, 500
ENVIRONNEMENT = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")} | {"PYTHONDONTWRITEBYTECODE": "1"}
CAPTURE = "labo/captures/balayage.pcap"


def extrait(source: Path, cible: Path) -> int:
    """Un flux sur dix par jour et par étiquette, dans l'ordre du temps."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    d = pq.read_table(source, columns=["jour", "etiquette", "ts"]).to_pandas()
    ordre = d.sort_values("ts", kind="stable")
    groupe = ordre.groupby(["jour", "etiquette"], observed=True)
    rang, taille = groupe.cumcount(), groupe.ts.transform("size")
    lignes = np.sort(ordre.index[(rang % UN_SUR == 0) | (taille < ENTIERES)].to_numpy())
    pq.write_table(pq.read_table(source).take(pa.array(lignes)), cible)
    return len(lignes)


def installer(ou: Path) -> None:
    for d in ("ids", "tests", "web", "uat", "labo"):
        shutil.copytree(RACINE / d, ou / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("pyproject.toml", "uv.lock", "README.md", "Makefile"):
        shutil.copy(RACINE / f, ou)
    (ou / "resultats").mkdir()
    shutil.copy(RACINE / "resultats" / "criteres.json", ou / "resultats")
    shutil.copytree(RACINE / "resultats" / "essais", ou / "resultats" / "essais")  # les réglages retenus, pas les modèles
    (ou / "donnees").mkdir()
    subprocess.run(["uv", "sync", "--frozen", "--quiet"], cwd=ou, env=ENVIRONNEMENT, check=True)


def lancer(ou: Path, *commande: str, attendus=(0,)) -> str:
    r = subprocess.run([str(ou / ".venv/bin/python"), "-W", "ignore", *commande], cwd=ou, env=ENVIRONNEMENT, capture_output=True, encoding="utf-8")
    if r.returncode not in attendus:
        raise RuntimeError(f"{' '.join(commande)} : code {r.returncode}\n{r.stdout[-800:]}\n{r.stderr[-1500:]}")
    return r.stdout


def passer(ou: Path) -> dict:
    lu = lancer(ou, "-c", "import ids.donnees as d; print(d.RACINE)").strip()
    if Path(lu).resolve() != ou.resolve():
        raise RuntimeError(f"la copie lit {lu}")
    lancer(ou, "-m", "ids.entrainer", "toutes", "B", "xgboost", "autoencodeur")
    lancer(ou, "-m", "ids.leviers", "difficiles")
    lancer(ou, "-m", "ids.leviers", "regler")
    lancer(ou, "-m", "ids.evaluer", "leviers")
    lancer(ou, "-m", "ids.assembler")
    alertes = json.loads(lancer(ou, "-m", "ids.cli", "detecter", CAPTURE, "--json", attendus=(0, 1)))["alertes"]
    return {n: json.loads((ou / "resultats" / f"{n}.json").read_text(encoding="utf-8")) for n in ("leviers_validation", "test_leviers")} | {"alertes": alertes}


def main() -> int:
    source = RACINE / "donnees" / "cic2017.parquet"
    if not source.exists():
        print("mesure impossible : donnees/cic2017.parquet absent")
        return 3
    from ids.evaluer import ecarts
    SORTIE.unlink(missing_ok=True)  # un échec ne doit pas laisser lire la mesure d'avant
    depart = time.time()
    with tempfile.TemporaryDirectory(prefix="ids-copie-") as t:
        copies = [Path(t).resolve() / n for n in ("a", "b")]
        for c in copies:
            c.mkdir()
            installer(c)
        flux = extrait(source, copies[0] / "donnees" / "cic2017.parquet")
        shutil.copy(copies[0] / "donnees" / "cic2017.parquet", copies[1] / "donnees")
        try:
            with ThreadPoolExecutor(2) as bassin:
                premiere, seconde = bassin.map(passer, copies)
            tests = lancer(copies[0], "-m", "pytest").strip().splitlines()[-1]
        except RuntimeError as e:
            print("échec :", e)
            return 1
    differences = ecarts(premiere, seconde)
    avis = premiere["test_leviers"]["0"]
    bilan = {"machine": f"{platform.system()} {platform.machine()}", "flux": flux, "ecarts": len(differences), "exemples": differences[:5], "tests": tests, "secondes": round(time.time() - depart),
             "fausses_avant": avis["reference"]["fausses"], "fausses_apres": avis["avis"]["fausses"], "alertes_balayage": len(premiere["alertes"])}
    SORTIE.write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(bilan, ensure_ascii=False))
    return 0 if not differences and "failed" not in tests else 1


if __name__ == "__main__":
    sys.exit(main())

"""U10. Douze erreurs glissées une par une dans une copie du projet : chacune doit faire rougir le test qui la surveille.

    python uat/sabotages.py      code 0 : toutes vues, 1 : une erreur passe inaperçue, 3 : mesure impossible

Un test qui échoue rend le code 1. Tout autre code (test introuvable, import cassé) est une panne, pas une détection.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "resultats" / "sabotages.json"

# erreur glissée, fichier, texte juste, texte faux, test qui doit la voir
ERREURS = [
    ("Le port de destination revient dans les variables", "ids/variables.py",
     '"Dst Port", "Timestamp", "Label",', '"Timestamp", "Label",',
     "tests/test_epreuves.py::test_aucune_adresse_ni_port_ni_date_dans_les_variables"),
    ("Le RST ne termine plus un flux", "ids/flux.py",
     "elif d & RST or (d & ACK and flux.etat == self.DEUX_FIN):", "elif d & ACK and flux.etat == self.DEUX_FIN:",
     "tests/test_flux.py::test_rst_termine_le_flux_et_un_syn_en_ouvre_un_autre"),
    ("L'entraînement et le test sont inversés", "ids/decoupage.py",
     "r = np.where(t < b1, ENTRAINEMENT, np.where(t < b2, VALIDATION, TEST))", "r = np.where(t < b1, TEST, np.where(t < b2, VALIDATION, ENTRAINEMENT))",
     "tests/test_decoupage.py::test_chronologique_sans_chevauchement"),
    ("Le seuil est réglé sur le test", "ids/leviers.py",
     'v = roles("B", y, infos) == decoupage.VALIDATION', 'v = roles("B", y, infos) == decoupage.TEST',
     "tests/test_leviers.py::test_regler_ne_lit_que_la_validation"),
    ("La mise à l'échelle est réapprise sur ce qu'elle juge", "ids/modeles.py",
     "    def appliquer(self, X: np.ndarray) -> np.ndarray:\n", "    def appliquer(self, X: np.ndarray) -> np.ndarray:\n        self.ajuster(X)\n",
     "tests/test_modeles.py::test_l_echelle_ne_connait_que_l_entrainement"),
    ("Une capture tronquée passe pour complète", "ids/flux.py",
     '    if len(corps) != n:\n        raise CaptureIllisible(f"capture tronquée après {lus} paquets")\n    return corps', "    return corps",
     "tests/test_flux.py::test_fichier_illisible_leve_une_erreur"),
    ("Le délai d'un flux passe de 120 à 600 secondes", "ids/flux.py",
     "DELAI_FLUX = 120_000_000", "DELAI_FLUX = 600_000_000",
     "tests/test_flux.py::test_delai_de_120_secondes_coupe_et_garde_le_sens"),
    ("Les détecteurs d'anomalies apprennent aussi sur les attaques", "ids/modeles.py",
     "self.modele.fit(X[y == 0])", "self.modele.fit(X)",
     "tests/test_modeles.py::test_les_detecteurs_d_anomalies_ignorent_les_attaques"),
    ("La précision est calculée comme un rappel", "ids/mesures.py",
     "precision = vp / (vp + fp) if vp + fp else 0.0", "precision = vp / (vp + fn) if vp + fn else 0.0",
     "tests/test_mesures.py::test_scores_egaux_a_sklearn"),
    ("Le regroupement n'a plus de durée limite", "ids/seuils.py",
     "if debut is None or ts[k] - debut > FENETRE_GROUPE:", "if debut is None:",
     "tests/test_seuils.py::test_grouper"),
    ("Un modèle changé après l'ouverture du test est accepté", "ids/evaluer.py",
     "if actes and actes[0][cle] != acte[cle]:", "if False:",
     "tests/test_evaluer.py::test_un_changement_apres_ouverture_ferme_le_test"),
    ("Une capture illisible rend le code « aucune alerte »", "ids/cli.py",
     "file=sys.stderr)\n        return 3", "file=sys.stderr)\n        return 0",
     "tests/test_cli.py::test_codes_de_sortie"),
]
ENVIRONNEMENT = os.environ | {"OMP_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}


def copier(ou: Path) -> Path:
    for d in ("ids", "tests", "web"):
        shutil.copytree(RACINE / d, ou / d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(RACINE / "pyproject.toml", ou)
    return ou


def tester(ou: Path, *tests: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *tests], cwd=ou, env=ENVIRONNEMENT, capture_output=True, encoding="utf-8")


def saboter(erreur: tuple[str, ...]) -> dict:
    nom, fichier, juste, faux, test = erreur
    with tempfile.TemporaryDirectory() as t:
        ou = copier(Path(t))
        texte = (ou / fichier).read_text(encoding="utf-8")
        if texte.count(juste) != 1:
            return {"erreur": nom, "fichier": fichier, "test": test, "code": None, "vue": False, "panne": f"texte trouvé {texte.count(juste)} fois"}
        (ou / fichier).write_text(texte.replace(juste, faux), encoding="utf-8")
        r = tester(ou, test)
    vue = r.returncode == 1 and "FAILED" in r.stdout
    return {"erreur": nom, "fichier": fichier, "test": test, "code": r.returncode, "vue": vue} | ({} if vue else {"panne": r.stdout[-400:]})


def main() -> int:
    with tempfile.TemporaryDirectory() as t:  # témoin : la copie saine se lit elle-même et passe les douze tests
        ou = copier(Path(t))
        lu = subprocess.run([sys.executable, "-c", "import ids.flux; print(ids.flux.__file__)"], cwd=ou, env=ENVIRONNEMENT, capture_output=True, encoding="utf-8").stdout.strip()
        temoin = tester(ou, *(e[4] for e in ERREURS))
        if not Path(lu).resolve().is_relative_to(ou.resolve()) or temoin.returncode:
            print(f"mesure impossible : la copie saine lit {lu} et rend le code {temoin.returncode}\n{temoin.stdout[-1500:]}")
            return 3
    with ThreadPoolExecutor(4) as bassin:
        resultats = list(bassin.map(saboter, ERREURS))
    SORTIE.write_text(json.dumps(resultats, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in resultats:
        print("vue      " if r["vue"] else "PAS VUE  ", r["erreur"], r.get("panne", ""))
    print(f"{sum(r['vue'] for r in resultats)} erreurs vues sur {len(resultats)}")
    return 0 if all(r["vue"] for r in resultats) else 1


if __name__ == "__main__":
    sys.exit(main())

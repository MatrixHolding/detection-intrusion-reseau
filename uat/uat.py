"""Recette : les dix contrôles d'acceptation du projet.

    python uat/uat.py            les dix
    python uat/uat.py U4 U10     ceux-là seulement, les autres gardent leur dernier résultat

Code 0 tenu, 1 manqué, 3 mesure impossible (fichier absent, service muet, contrôle en panne). Une mesure impossible
n'est jamais comptée comme tenue. Résultats dans resultats/uat.json, repris par le rapport.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE), str(RACINE / "uat")]
RESULTATS = RACINE / "resultats"
SORTIE = RESULTATS / "uat.json"


def lire(nom: str) -> dict:
    return json.loads((RESULTATS / f"{nom}.json").read_text(encoding="utf-8"))


def programme(*commande: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", *commande], cwd=RACINE, env=os.environ | {"PYTHONUTF8": "1"}, capture_output=True, encoding="utf-8")


def fr(n: float, decimales: int = 0) -> str:
    return f"{n:,.{decimales}f}".replace(",", " ").replace(".", ",")


def u1() -> tuple[int, str]:
    r = programme("uat/biblio.py")
    lues = lire("bibliographie")["references"]
    listees = set(re.findall(r"^@\w+\{(\w+)", (RACINE / "rapport" / "references.bib").read_text(encoding="utf-8"), re.M))
    texte = "".join(f.read_text(encoding="utf-8") for f in (RACINE / "rapport" / "sections").glob("*.tex"))
    citees = {c.strip() for x in re.findall(r"\\cite\{([^}]*)\}", texte) for c in x.split(",")}
    du_sujet = [n for n in ("Vinayakumar", "Ferrag", "Khraisat", "Alazab", "Javaid") if n in texte]
    justes = sum(not v["ecarts"] for v in lues.values())
    bon = r.returncode == 0 and listees == citees == set(lues) and justes == len(lues) and len(du_sujet) == 5
    return (3 if r.returncode == 3 else 0 if bon else 1), f"{justes} DOI justes sur {len(lues)}, {len(listees & citees)} références citées sur {len(listees)}"


def u2() -> tuple[int, str]:
    import numpy as np
    import pyarrow.parquet as pq
    from ids import decoupage, donnees
    from ids.entrainer import charger_jeu, roles
    from ids.variables import TENTATIVE
    m = json.loads((donnees.DOSSIER / "manifeste.json").read_text(encoding="utf-8"))

    def compter(fichier: str, *colonnes: str) -> dict:
        d = pq.read_table(donnees.DOSSIER / f"{fichier}.parquet", columns=list(colonnes)).to_pandas()
        return d.groupby(list(colonnes), observed=True).size().to_dict()

    ecarts = []
    lus = {}
    for (jour, etiquette), n in compter("cic2017", "jour", "etiquette").items():
        lus.setdefault(jour, {})[etiquette] = n
    if lus != donnees.EFFECTIFS_2017:
        ecarts.append("effectifs de 2017")
    for jour in ("14-02", "15-02"):
        if compter(f"cic2018_{jour}", "etiquette") != m[f"cic2018_{jour}"]["gardes"]:
            ecarts.append(f"effectifs du {jour}")
    tailles = {f: pq.ParquetFile(donnees.DOSSIER / f"{f}.parquet").metadata.num_rows for f in ("nslkdd_entrainement", "nslkdd_test", "unsw_entrainement", "unsw_test")}
    if list(tailles.values()) != [*donnees.EFFECTIFS_NSLKDD.values(), *donnees.EFFECTIFS_UNSW.values()]:
        ecarts.append("effectifs des bancs")
    empreintes = {"cic2017": m["cic2017"]["empreinte"], "nslkdd": m["nslkdd"]["empreinte"], **m["unsw"]["empreintes"]}
    if empreintes != donnees.EMPREINTES:
        ecarts.append("empreintes")
    _, y, infos = charger_jeu()
    role = roles("B", y, infos)
    comptes = [int(((role == r) & (y != TENTATIVE)).sum()) for r in (decoupage.ENTRAINEMENT, decoupage.VALIDATION, decoupage.TEST)]
    tentatives, retires = int((y == TENTATIVE).sum()), int(((role == decoupage.RETIRE) & (y != TENTATIVE)).sum())
    if sum(comptes) + tentatives + retires != len(y) or np.any(role[y == TENTATIVE] != decoupage.RETIRE):
        ecarts.append("flux perdus sans raison")
    total = len(y) + sum(tailles.values()) + sum(sum(m[f"cic2018_{j}"]["gardes"].values()) for j in ("14-02", "15-02"))
    return (1 if ecarts else 0), ", ".join(ecarts) or f"{fr(total)} flux recomptés dans quatre jeux, 0 perdu sans raison"


def u3() -> tuple[int, str]:
    from ids.variables import INTERDITES, RETENUES
    c, aire = lire("criteres")["auc_etiquettes_melangees"], lire("test_variantes")["melange"]["aire_roc"]
    interdites = set(RETENUES) & set(INTERDITES)
    sans_copies = all("hors_doublons" in e for p in "AB" for essais in lire(f"test_{p}").values() for e in essais)
    r = programme("-m", "pytest", "tests/test_modeles.py::test_l_echelle_ne_connait_que_l_entrainement", "tests/test_epreuves.py::test_aucune_adresse_ni_port_ni_date_dans_les_variables")
    bon = not interdites and c[0] <= aire <= c[1] and sans_copies and r.returncode == 0
    return (0 if bon else 1), f"{len(interdites)} colonne interdite, aire ROC de {fr(aire, 3)} avec les étiquettes mélangées"


def u4() -> tuple[int, str]:
    from ids import parite
    r = parite.comparer()
    egales = r["egalite_par_variable"]
    bon = r["part_retrouves"] >= parite.SEUIL and not r["variables_sous_le_seuil"]
    return (0 if bon else 1), f"{fr(r['retrouves'])} flux retrouvés sur {fr(r['attendus'])}, variable la moins fidèle égale à {fr(100 * min(egales.values()), 1)} %"


def u5() -> tuple[int, str]:
    """Les modèles relus depuis le disque rendent les scores écrits, et nos mesures sont celles de scikit-learn."""
    import numpy as np
    from sklearn import metrics
    from ids import decoupage, evaluer
    from ids.entrainer import charger_jeu, roles
    from ids.reglages import GRAINES, NOMS
    attendus = [f"{e}_{n}_{g}" for e in "AB" for n in NOMS for g in GRAINES]
    absents = [a for a in attendus if not (evaluer.MODELES / a).is_dir()]
    if absents:
        return 3, f"{len(absents)} modèles absents"
    passes = lire("verification")
    ici = [p["ecarts"] for k, p in passes.get(evaluer.MACHINE, {}).items() if k in "AB"]
    if len(ici) < 2:
        return 3, "pas de seconde passe sur cette machine : « python -m ids.evaluer verifier A B »"
    ailleurs = [p for m, parties in passes.items() if m != evaluer.MACHINE for p in parties.values()]
    evaluer.ouvrir(["U5"])
    X, y, infos = charger_jeu()
    t = roles("B", y, infos) == decoupage.TEST
    X, attaque, ecrit, ecart = X[t], y[t] != 0, lire("test_B"), 0.0
    for n in NOMS:
        s, e = evaluer.relire("B", n, 0).score(X).astype(np.float64), ecrit[n][0]  # scikit-learn arrondit ses sommes au type des scores
        alerte = s >= e["usuel"]["seuil"]
        justes = {"precision": metrics.precision_score(attaque, alerte, zero_division=0), "rappel": metrics.recall_score(attaque, alerte),
                  "f1": metrics.f1_score(attaque, alerte, zero_division=0), "exactitude": metrics.accuracy_score(attaque, alerte), "mcc": metrics.matthews_corrcoef(attaque, alerte)}
        ecart = max(ecart, abs(metrics.roc_auc_score(attaque, s) - e["aire_roc"]), abs(metrics.average_precision_score(attaque, s) - e["precision_moyenne"]),
                    *(abs(v - e["usuel"][k]) for k, v in justes.items()))
    mesure = f"{len(attendus)} modèles relus, {sum(ici)} écart entre deux passes, mêmes mesures que scikit-learn" + ("" if ecart < 1e-9 else f" à {ecart:.1e} près")
    if ailleurs:
        mesure += f" ; sur une autre machine, {sum(p['ecarts'] for p in ailleurs)} écarts sur {fr(sum(p['valeurs'] for p in ailleurs))} valeurs"
    return (0 if ecart < 1e-9 and sum(ici) == 0 else 1), mesure


def u6() -> tuple[int, str]:
    from ids.chiffres import juger_critere
    lignes = juger_critere(lire("test_leviers"), lire("criteres"))
    nets = [(o.replace(r"\,", " "), tenu) for _, _, o, tenu in lignes]
    return (0 if all(t for _, t in nets) else 1), f"divisées par {nets[0][0]}, borne basse {nets[1][0]}, {nets[2][0]} point de rappel perdu, {nets[3][0]} pour la famille la plus touchée"


def u7() -> tuple[int, str]:
    """La suite entière, dont les essais dans un vrai navigateur."""
    with tempfile.TemporaryDirectory() as t:
        r = programme("-m", "pytest", "--junitxml", f"{t}/tests.xml")
        cas = list(ET.parse(f"{t}/tests.xml").iter("testcase"))
    rates = [c.get("name") for c in cas if c.find("failure") is not None or c.find("error") is not None]
    sautes = [c.get("name") for c in cas if c.find("skipped") is not None]
    navigateur = sum("test_page" in c.get("classname") for c in cas)
    u7.tests = len(cas)
    code = 1 if rates or r.returncode not in (0, 1) else 3 if sautes or not navigateur else 0
    return code, f"{len(cas)} tests, dont {navigateur} dans un vrai navigateur, {len(rates)} raté, {len(sautes)} sauté"


def u8() -> tuple[int, str]:
    import rapport
    return rapport.controler()


def u9() -> tuple[int, str]:
    r = programme("uat/copie_neuve.py")
    if r.returncode == 3:
        return 3, "données absentes"
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-1000:])
    if not (RESULTATS / "copie_neuve.json").exists():
        return 1, "la copie neuve ne passe pas, raison ci-dessus"
    b = lire("copie_neuve")
    return r.returncode, f"copie neuve installée et entraînée sur {fr(b['flux'])} flux, {b['ecarts']} écart entre deux passes"


def u10() -> tuple[int, str]:
    r = programme("uat/sabotages.py")
    if r.returncode == 3:
        return 3, "la copie saine ne passe pas"
    s = lire("sabotages")
    u10.sabotages = len(s)
    return r.returncode, f"{sum(x['vue'] for x in s)} erreurs vues sur {len(s)} glissées dans le code"


PORTES = {"U1": ("Bibliographie", u1), "U2": ("Données", u2), "U3": ("Fuites", u3), "U4": ("Parité des flux", u4), "U5": ("Modèles", u5), "U6": ("Fausses alertes", u6),
          "U7": ("Bout en bout", u7), "U9": ("Reproductible", u9), "U10": ("Sabotages", u10), "U8": ("Rapport", u8)}


def main(demandees: list[str]) -> int:
    for p in demandees or PORTES:
        nom, controle = PORTES[p]
        depart = time.time()
        try:
            code, mesure = controle()
        except Exception as e:  # un contrôle en panne n'est pas un contrôle tenu
            code, mesure = 3, f"{type(e).__name__} : {e}"[:200]
        print(f"{p:4s}{ {0: 'tenu', 1: 'MANQUÉ', 3: 'non mesuré'}[code]:11s} {nom} : {mesure} ({time.time() - depart:.0f} s)", flush=True)
        bilan = json.loads(SORTIE.read_text(encoding="utf-8")) if SORTIE.exists() else {"portes": [], "tests": 0, "sabotages": 0}
        autres = [x for x in bilan["portes"] if x["porte"] != p]
        bilan["portes"] = sorted([*autres, {"porte": p, "nom": nom, "mesure": mesure, "code": code}], key=lambda x: int(x["porte"][1:]))
        bilan |= {"tests": getattr(u7, "tests", bilan["tests"]), "sabotages": getattr(u10, "sabotages", bilan["sabotages"])}
        SORTIE.write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")
    codes = [x["code"] for x in json.loads(SORTIE.read_text(encoding="utf-8"))["portes"] if not demandees or x["porte"] in demandees]
    return 1 if 1 in codes else 3 if 3 in codes else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

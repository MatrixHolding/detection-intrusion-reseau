"""Écrit les chiffres et les tableaux du rapport depuis les fichiers de `resultats/`.

    python -m ids.chiffres

`rapport/chiffres.tex` associe une clé à chaque valeur ; le texte n'écrit que la clé, et la compilation
s'arrête si elle n'existe pas. Les tableaux complets vont dans `rapport/tableaux/`. `resultats/resultats.json`
garde, pour chaque clé, la valeur écrite et les fichiers de mesure dont elle vient.
"""

from __future__ import annotations

import json
import re
import sys
from importlib.metadata import version

import numpy as np

from ids import decoupage, flux, seuils
from ids.donnees import DOSSIER, RACINE
from ids.reglages import BUDGET, GRAINES, GRILLES, NOMS, POIDS, SCORE_DIFFICILE
from ids.variables import CLASSES, ECARTEES, FAMILLES, INTERDITES, LIBELLES, RETENUES, VARIABLES, en_phrase

RESULTATS, RAPPORT = RACINE / "resultats", RACINE / "rapport"
JEUX = {"cic2017": "CIC-IDS2017 corrigé", "cic2018_14-02": "CSE-CIC-IDS2018, 14 février", "cic2018_15-02": "CSE-CIC-IDS2018, 15 février",
        "nslkdd": "NSL-KDD", "unsw": "UNSW-NB15"}
valeurs: dict[str, str] = {}
origines: dict[str, list[str]] = {}  # clé -> fichiers lus par la partie qui l'a posée
lus: set[str] = set()


# ---- Écriture des nombres -------------------------------------------------------------------------------------------

def nombre(v: float, decimales: int | None = None) -> str:
    """12 345 et 0,987 ; sans décimales imposées, un entier reste entier et le reste garde trois chiffres utiles."""
    if decimales is None:
        decimales = 0 if float(v).is_integer() or abs(v) >= 100 else 1 if abs(v) >= 10 else 2
    return f"{v:,.{decimales}f}".replace(",", r"\,").replace(".", ",").replace("-", r"\ensuremath{-}")


def pourcent(p: float, decimales: int = 2) -> str:
    """Part en pour cent, toujours avec le même nombre de décimales, sans jamais arrondir à 100 ou à 0 ce qui ne l'est pas."""
    v = 100 * p
    while decimales < 6 and (round(v, decimales) == 100 and v < 100 or round(v, decimales) == 0 and v > 0):
        decimales += 1
    return nombre(v, 0 if v in (0, 100) else decimales)


def duree(us: float) -> str:
    for limite, pas, nom in ((1e3, 1, "microsecondes"), (1e6, 1e3, "millisecondes"), (float("inf"), 1e6, "secondes")):
        if us < limite:
            return f"{nombre(us / pas, 0 if us / pas >= 10 or us < 1e3 else 1)}~{nom}"
    raise ValueError(us)


def protege(texte: str) -> str:
    return texte.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def insecable(texte: str) -> str:
    """Une phrase déjà écrite : ses grands nombres et ses pourcentages ne se coupent pas en fin de ligne."""
    return re.sub(r" (?=\\%)", "~", re.sub(r"(?<=\d) (?=\d{3}(?!\d))", r"\\,", texte))


def poser(**cles) -> None:
    for k, v in cles.items():
        valeurs[k] = v if isinstance(v, str) else nombre(v)


def proche(v: float, decimales: int) -> str:
    """Une aire ou un F1 : jamais « 1,0000 » pour une valeur qui n'est pas 1."""
    while decimales < 7 and v < 1 and round(v, decimales) == 1:
        decimales += 1
    return nombre(v, decimales)


def ecrire(fichier, texte: str) -> None:
    """N'écrit que si le contenu change : un PDF plus ancien que ses chiffres est alors un PDF à refaire."""
    if not fichier.exists() or fichier.read_text(encoding="utf-8") != texte:
        fichier.write_text(texte, encoding="utf-8")


def tableau(nom: str, colonnes: str, entete: list[str], lignes: list[list[str]], pied: str = "", environnement: str = "tabularx") -> None:
    """Un tableau complet, prêt pour \\input. Une ligne vide `[]` trace un filet."""
    ouverture = rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{colonnes}@{{}}}}" if environnement == "tabularx" else rf"\begin{{{environnement}}}{{@{{}}{colonnes}@{{}}}}"
    corps = [r"\midrule" if not ligne else " & ".join(ligne) + r" \\" for ligne in lignes]
    suite = r"\endhead" if environnement == "longtable" else ""
    ecrire(RAPPORT / "tableaux" / f"{nom}.tex", "\n".join(
        ["% écrit par « python -m ids.chiffres »", ouverture, r"\toprule", " & ".join(entete) + r" \\", r"\midrule" + suite, *corps, r"\bottomrule",
         rf"\end{{{environnement}}}", *([rf"\par\smallskip{{\footnotesize {pied}\par}}"] if pied else [])]) + "\n")


def lire(nom: str, dossier=RESULTATS) -> dict:
    contenu = json.loads((dossier / f"{nom}.json").read_text(encoding="utf-8"))
    lus.add(f"{dossier.name}/{nom}.json")
    return contenu


# ---- Constantes de conception ---------------------------------------------------------------------------------------

def conception() -> None:
    a, b = decoupage.PARTS
    c = lire("criteres")
    rappel, frequence, taux = 0.99, 1e-4, 1e-3
    poser(partEntrainement=round(100 * a), partValidation=round(100 * (b - a)), partTest=round(100 * (1 - b)),
          delaiFlux=flux.DELAI_FLUX // 10**6, fenetreGroupe=seuils.FENETRE_GROUPE // 10**6, avisPerteFamille=round(100 * seuils.PERTE_FAMILLE), seuilUsuel="0,5", scoreDifficile=nombre(SCORE_DIFFICILE, 2),
          poidsA=POIDS[0], poidsB=POIDS[1], budget=BUDGET, nombreGraines=len(GRAINES), confiance=95, aucHasard="0,5",
          critereRapport=c["rapport_min"], critereBorne=c["borne_basse_95_min"], critereEffectif=c["famille_effectif_min"],
          critereAucBas=nombre(c["auc_etiquettes_melangees"][0], 2), critereAucHaut=nombre(c["auc_etiquettes_melangees"][1], 2),
          exempleRappel=round(100 * rappel), exempleTrouvees=round(rappel * 100), seuilCorrelation="0,99",
          exemplePart=round(100 * rappel * frequence / (rappel * frequence + taux * (1 - frequence))),
          exempleTauxMoitie=nombre(100 * rappel * frequence / (1 - frequence), 2),
          colonnesTotal=len(VARIABLES) + len(INTERDITES), colonnesInterdites=len(INTERDITES), variablesCandidates=len(VARIABLES),
          variablesEcartees=len(ECARTEES), variablesRetenues=len(RETENUES), pariteEcartsInitiaux=9)
    tableau("ecartees", "P{4.6cm}L", ["Variable", "Raison"], [[protege(k), protege(v[0].upper() + v[1:])] for k, v in ECARTEES.items()])
    tableau("variables", "P{5.4cm}P{9.6cm}", ["Nom dans le jeu", "Sens"], [[protege(v), protege(LIBELLES[v][0])] for v in RETENUES], environnement="longtable")


# ---- Données --------------------------------------------------------------------------------------------------------

def donnees() -> None:
    m = lire("manifeste", DOSSIER)
    e = m["cic2017"]["effectifs"]
    normaux = sum(j["BENIGN"] for j in e.values())
    nsl, unsw = m["nslkdd"]["effectifs"], m["unsw"]["effectifs"]
    lignes = [["CIC-IDS2017 corrigé", "Étude principale (A, B, C)", nombre(m["cic2017"]["flux"]), nombre(normaux)]]
    for jour in ("14-02", "15-02"):
        j = m[f"cic2018_{jour}"]
        lignes.append([JEUX[f"cic2018_{jour}"], "Autre réseau (D)", nombre(sum(j["gardes"].values())), nombre(j["gardes"]["BENIGN"])])
    lignes += [["NSL-KDD, entraînement", "Comparaison", nombre(nsl["KDDTrain+"]["flux"]), nombre(nsl["KDDTrain+"]["normaux"])],
               ["NSL-KDD, test", "Comparaison", nombre(nsl["KDDTest+"]["flux"]), nombre(nsl["KDDTest+"]["normaux"])],
               ["UNSW-NB15, entraînement", "Comparaison", nombre(unsw["entrainement"]["flux"]), nombre(unsw["entrainement"]["normaux"])],
               ["UNSW-NB15, test", "Comparaison", nombre(unsw["test"]["flux"]), nombre(unsw["test"]["normaux"])]]
    tableau("donnees", "Llrr", ["Jeu", "Usage", "Flux", "Dont normaux"], lignes,
            f"Pour 2018, un flux normal sur {m['cic2018_14-02']['un_normal_sur']} est gardé ; le jeu complet en compte "
            f"{nombre(m['cic2018_14-02']['lus']['BENIGN'])} et {nombre(m['cic2018_15-02']['lus']['BENIGN'])}.")
    poser(fluxTotal=m["cic2017"]["flux"], normauxTotal=normaux, nslEntrainement=nsl["KDDTrain+"]["flux"], nslMiroir=151_165,
          trancheMo=round(m["tranche_mardi"]["octets"] / 1e6), tranchePaquets=m["tranche_mardi"]["paquets"])


def parite() -> None:
    p = lire("parite")
    egales = list(p["egalite_par_variable"].values())
    poser(trancheDuree=round((p["fin_us"] - p["debut_us"]) / 1e6), pariteManquants=p["attendus"] - p["retrouves"], pariteAttendus=p["attendus"],
          pariteRetrouves=p["retrouves"], paritePart=pourcent(p["part_retrouves"], 1))
    tableau("parite", "Lr", ["Contrôle", "Résultat"], [
        ["Flux du jeu publié qui commencent dans la tranche", nombre(p["flux_publies_dans_la_tranche"])],
        ["Flux écartés, déjà ouverts au début de la tranche", nombre(p["ecartes_deja_ouverts"])],
        ["Flux attendus", nombre(p["attendus"])],
        ["Flux retrouvés par notre programme", f"{nombre(p['retrouves'])} ({pourcent(p['part_retrouves'], 1)}~\\%)"],
        ["Variables comparées", nombre(len(egales))],
        ["Variables identiques sur tous les flux retrouvés", nombre(sum(v == 1 for v in egales))],
        ["Part de flux identiques pour la moins bonne variable", f"{pourcent(min(egales), 1)}~\\%"]])


def analyse() -> None:
    a = lire("analyse")
    e = a["etiquettes"]
    attaques = [k for k in e if k != "BENIGN" and not k.endswith("Attempted")]
    for k in ["BENIGN", *attaques]:
        poser(**{f"n-{k}": e[k]["flux"], f"d-{k}": e[k]["distincts"]})
    heures = sum(max(r[1] for r in j["BENIGN"] if r) - min(r[0] for r in j["BENIGN"] if r) for j in a["frontieres"].values()) / 3.6e9
    f = a["familles"]
    poser(doublons=a["doublons"], tentatives=a["tentatives"], retiresFrontiere=a["retires_a_la_frontiere"], pairesCorrelees=len(a["paires_correlees"]),
          vecteursDeuxCotes=a["vecteurs_des_deux_cotes"], etiquettesAttaque=len(attaques), heuresTotal=round(heures),
          normauxParHeure=round(e["BENIGN"]["flux"] / heures, -2), exempleFaussesHeure=round(e["BENIGN"]["flux"] / heures / 1000),
          octetsRetourDos=f["DoS"]["Total Length of Bwd Packet"][2])
    for c in CLASSES:
        valeurs[f"duree-{c}"] = duree(f[c]["Flow Duration"][2])
    par_famille = {c: [k for k in FAMILLES if FAMILLES[k] == c and k in e] for c in CLASSES[1:]}
    lignes = [["Normal", "BENIGN", *(nombre(a["parts"][r]["normaux"]) for r in ("entrainement", "validation", "test"))]]
    lignes += [[c, protege(", ".join(par_famille[c])), *(nombre(a["parts"][r][c]) for r in ("entrainement", "validation", "test"))] for c in CLASSES[1:]]
    tableau("familles", "lLrrr", ["Famille", "Étiquettes réunies", "Entraînement", "Validation", "Test"], lignes)


def erreurs() -> None:
    r = lire("erreurs")
    seules = [k for k, v in r["sources_par_attaque"].items() if list(v) == ["172.16.0.1"]]
    poser(fpValidation=r["fausses"], etiquettesMemeSource=len(seules))
    v, t = (r["ssh_normales_pendant_attaque"][n] for n in ("validation", "test"))
    poser(fpSsh=v["signalees"], sshValidation=v["flux"], sshTest=t["flux"], fpSshTest=t["signalees"])


def en_clair(reglage: dict) -> str:
    noms = {"C": "C =", "max_depth": "profondeur", "min_samples_leaf": "flux par feuille", "profondeur": "profondeur", "couches": "couches", "echantillon": "échantillon", "goulot": "goulot"}
    return ", ".join(f"{noms[k]} {'libre' if v is None else ' / '.join(map(str, v)) if isinstance(v, (list, tuple)) else nombre(v, 1 if isinstance(v, float) and v < 1 else 0)}"
                     for k, v in reglage.items()) or "aucun"


def reglages() -> None:
    lignes = []
    for nom, grille in GRILLES.items():
        r = lire(f"essais/B_{nom}_0")
        essais = {json.dumps(x["reglage"], sort_keys=True): x["precision_moyenne"] for x in r["grille"]}
        retenu = json.dumps(r["reglage"], sort_keys=True)
        for i, g in enumerate(grille):
            cle = json.dumps(g, sort_keys=True)
            lignes.append([NOMS[nom] if i == 0 else "", en_clair(g), nombre(essais[cle], 6), "retenu" if cle == retenu else ""])
    tableau("reglages", "lLrl", ["Modèle", "Réglage", "Précision moyenne", ""], lignes)
    poser(difficiles=len(np.load(RACINE / "modeles" / "difficiles.npy")))


# ---- Résultats du test ----------------------------------------------------------------------------------------------

def moyenne(essais: list[dict], *cles: str) -> float:
    """Moyenne des tirages pour la valeur rangée sous ces clés."""
    def valeur(e):
        for c in cles:
            e = e[c]
        return e
    return float(np.mean([valeur(e) for e in essais]))


def part(k: float, n: float) -> str:
    return f"{nombre(k)}/{nombre(n)}"


def rapport(point: float) -> str:
    """Un rapport se lit à la première décimale ; l'infini (plus aucune fausse alerte) s'écrit."""
    return "infini" if point == float("inf") else nombre(point, 1)


def detection() -> None:
    """Épreuves A et B : les huit modèles, moyenne des tirages."""
    a, b = lire("test_A"), lire("test_B")
    lignes = []
    for n, titre in NOMS.items():
        lignes.append([titre, pourcent(moyenne(a[n], "usuel", "exactitude")), proche(moyenne(a[n], "usuel", "f1"), 4),
                       proche(moyenne(b[n], "usuel", "precision"), 4), proche(moyenne(b[n], "usuel", "rappel"), 4), proche(moyenne(b[n], "usuel", "f1"), 4),
                       nombre(moyenne(b[n], "usuel", "fausses_par_heure")), pourcent(moyenne(b[n], "budget", "rappel"))])
    corps = [" & ".join(x) + r" \\" for x in lignes]
    ecrire(RAPPORT / "tableaux" / "detection.tex", "\n".join([
        "% écrit par « python -m ids.chiffres »", r"\begin{tabularx}{\linewidth}{@{}l*{7}{R}@{}}", r"\toprule",
        r"& \multicolumn{2}{c}{Épreuve A} & \multicolumn{5}{c}{Épreuve B} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-8}",
        r"Modèle & Exact. (\%) & F1 & Précision & Rappel & F1 & Fausses/h & Au budget (\%) \\", r"\midrule", *corps, r"\bottomrule", r"\end{tabularx}"]) + "\n")
    for epreuve, t in (("A", a), ("B", b)):
        for n in NOMS:
            u = t[n]
            poser(**{f"{epreuve}-{n}-exactitude": pourcent(moyenne(u, "usuel", "exactitude")), f"{epreuve}-{n}-f1": proche(moyenne(u, "usuel", "f1"), 4),
                     f"{epreuve}-{n}-rappel": pourcent(moyenne(u, "usuel", "rappel")), f"{epreuve}-{n}-fausses": nombre(moyenne(u, "usuel", "fausses_par_heure")),
                     f"{epreuve}-{n}-budget": pourcent(moyenne(u, "budget", "rappel")), f"{epreuve}-{n}-auc": proche(moyenne(u, "aire_roc"), 4),
                     f"{epreuve}-{n}-fp": nombre(u[0]["usuel"]["fp"]), f"{epreuve}-{n}-fn": nombre(u[0]["usuel"]["fn"]),
                     f"{epreuve}-{n}-manquees": pourcent(1 - moyenne(u, "usuel", "rappel")), f"{epreuve}-{n}-manqueesBudget": pourcent(1 - moyenne(u, "budget", "rappel")),
                     f"{epreuve}-{n}-fausses-min": nombre(min(e["usuel"]["fausses_par_heure"] for e in u)), f"{epreuve}-{n}-fausses-max": nombre(max(e["usuel"]["fausses_par_heure"] for e in u))})
    x = b["xgboost"][0]
    poser(testB=x["usuel"]["vp"] + x["usuel"]["fn"] + x["usuel"]["fp"] + x["usuel"]["vn"], testBattaques=x["usuel"]["vp"] + x["usuel"]["fn"],
          testBheures=nombre(x["heures"], 1), vitesse=nombre(round(min(e["flux_par_seconde"] for e in b["xgboost"]), -4)),
          f1macro=nombre(moyenne(b["xgboost"], "f1_macro"), 3), testBneufs=nombre(x["hors_doublons"]["n"]))
    normales = sum(ligne[0] for ligne in x["confusion"][1:])  # attaques dont la famille la plus probable est « Normal »
    poser(confusionManquees=normales, confusionHesitants=normales - x["usuel"]["fn"])
    lignes = []
    for n, titre in NOMS.items():
        if n != "plancher":
            lignes.append([titre, *(proche(moyenne(t[n], c, "f1"), 4) for t in (a, b) for c in ("usuel", "hors_doublons"))])
            poser(**{f"B-{n}-neufs-f1": proche(moyenne(b[n], "hors_doublons", "f1"), 4), f"A-{n}-neufs-f1": proche(moyenne(a[n], "hors_doublons", "f1"), 4),
                     f"B-{n}-neufs-rappel": pourcent(moyenne(b[n], "hors_doublons", "rappel"))})
    tableau("doublons", "Lrrrr", ["Modèle", "A, tous", "A, sans copies", "B, tous", "B, sans copies"], lignes)
    for f, (k, n, bas, haut) in x["usuel"]["familles"].items():
        kb = x["budget"]["familles"][f][0]
        poser(**{f"xgb-{f}": part(k, n), f"xgbBudget-{f}": part(kb, n), f"xgbBas-{f}": pourcent(bas, 0), f"xgbHaut-{f}": pourcent(haut, 0)})
    tableau("parFamille", "Lrrrr", ["Famille", "Flux au test", "Trouvés, seuil 0,5", "Intervalle à 95~\\%", "Trouvés au budget"],
            [[f, nombre(n), nombre(k), f"{pourcent(bas, 1 + (n > 1e4))} à {pourcent(haut, 1 + (n > 1e4))}~\\%", nombre(x["budget"]["familles"][f][0])] for f, (k, n, bas, haut) in x["usuel"]["familles"].items()])


ETAPES = {"reference": "Modèle de départ, seuil 0,5", "seuil": "+ seuil choisi par un budget", "difficiles": "+ exemples difficiles", "avis": "+ deuxième avis"}


def pertes_par_famille(avant: dict, apres: dict, effectif_min: int) -> dict[str, float]:
    """Part de flux trouvés avant moins part après, pour les familles assez nombreuses."""
    return {f: (k - apres["rappel_par_famille"][f][0]) / n for f, (k, n) in avant["rappel_par_famille"].items() if n >= effectif_min}


def juger_critere(t: dict, c: dict) -> list[tuple[str, str, str, bool]]:
    """Le critère écrit avant l'ouverture du test, appliqué au tirage désigné : (mesure, demandé, obtenu, tenu)."""
    avant, apres = (t[str(c["graine_jugee"])][e] for e in ("reference", "avis"))
    point, bas, _ = apres["rapport_groupes"]
    perte, pertes = avant["rappel"] - apres["rappel"], pertes_par_famille(avant, apres, c["famille_effectif_min"])
    pire = max(pertes, key=pertes.get)
    return [("Fausses alertes par heure divisées par", f"au moins {nombre(c['rapport_min'])}", rapport(point), point >= c["rapport_min"]),
            ("Borne basse de l'intervalle à 95~\\%", f"au-dessus de {nombre(c['borne_basse_95_min'])}", rapport(bas), bas > c["borne_basse_95_min"]),
            ("Rappel perdu, en points", f"au plus {nombre(100 * c['perte_de_rappel_max'])}", nombre(100 * perte, 2), perte <= c["perte_de_rappel_max"]),
            (f"Plus forte perte d'une famille d'au moins {nombre(c['famille_effectif_min'])}~flux, en points", f"au plus {nombre(100 * c['famille_perte_max'])}",
             f"{nombre(100 * pertes[pire], 1)} ({pire})", pertes[pire] <= c["famille_perte_max"])]


def quatre_leviers() -> None:
    t, c = lire("test_leviers"), lire("criteres")
    lignes = []
    for e, titre in ETAPES.items():
        r = t["0"][e]
        point, bas, haut = r["rapport_flux"]
        lignes.append([titre, nombre(r["fausses"]), nombre(r["fausses_par_heure"], 2), "" if e == "reference" else f"{rapport(point)} [{rapport(bas)} ; {rapport(haut)}]",
                       nombre(r["manquees"]), pourcent(r["rappel"])])
    r = t["0"]["avis"]
    point, bas, haut = r["rapport_groupes"]
    lignes.append(["+ regroupement sur 60~s", nombre(r["groupees"]), nombre(r["groupees_par_heure"], 2), f"{rapport(point)} [{rapport(bas)} ; {rapport(haut)}]", nombre(r["manquees"]), pourcent(r["rappel"])])
    tableau("leviers", "l*{5}{R}", ["Étape", "Fausses alertes", "Par heure", "Divisées par", "Attaques manquées", "Rappel (\\%)"], lignes)
    lignes = []
    for g in t:
        avant, apres = t[g]["reference"], t[g]["avis"]
        lignes.append([str(int(g) + 1), nombre(avant["fausses_par_heure"], 2), nombre(apres["fausses_par_heure"], 2), nombre(apres["groupees_par_heure"], 2), rapport(apres["rapport_groupes"][0]),
                       nombre(avant["manquees"]), nombre(apres["manquees"])])
        poser(**{f"tirage{g}-rapport": rapport(apres["rapport_groupes"][0]), f"tirage{g}-rapportFlux": rapport(apres["rapport_flux"][0])})
    tableau("tirages", "l*{6}{R}", ["Tirage", "Avant, par heure", "Après, par heure", "Après, groupées", "Divisées par", "Manquées avant", "Manquées après"], lignes)
    avant, apres = t["0"]["reference"], t["0"]["avis"]
    perte, grandes = avant["rappel"] - apres["rappel"], pertes_par_famille(avant, apres, c["famille_effectif_min"])
    pire = max(grandes, key=grandes.get)
    poser(avantHeure=nombre(avant["fausses_par_heure"], 2), apresHeure=nombre(apres["groupees_par_heure"], 2), apresHeureFlux=nombre(apres["fausses_par_heure"], 2),
          rapportSysteme=rapport(point), rapportBas=rapport(bas), rapportHaut=rapport(haut), rapportFlux=rapport(apres["rapport_flux"][0]),
          rapportFluxBas=rapport(apres["rapport_flux"][1]), rapportFluxHaut=rapport(apres["rapport_flux"][2]),
          perteRappel=nombre(100 * perte, 2), manqueesAvant=avant["manquees"], manqueesApres=apres["manquees"], faussesAvant=avant["fausses"], faussesApres=apres["fausses"],
          familleTouchee=pire, familleToucheePerte=nombre(100 * grandes[pire], 1), familleToucheeAvant=part(*avant["rappel_par_famille"][pire]), familleToucheeApres=part(*apres["rappel_par_famille"][pire]))
    tableau("critere", "LrrP{1.6cm}", ["Mesure", "Demandé", "Obtenu", ""], [[*x[:3], "tenu" if x[3] else "manqué"] for x in juger_critere(t, c)])
    v = lire("leviers_validation")["graines"]
    for g in v:
        e = v[g]["etapes"]
        poser(**{f"reglage{g}-seuil": nombre(e["seuil"]["reglage"]["seuil"], 3), f"reglage{g}-poids": e["avis"]["reglage"]["poids"], f"reglage{g}-final": nombre(e["avis"]["reglage"]["seuil"], 3)})
        s = v[g]["avis_sans_borne"]["validation"]
        poser(**{f"sansBorne{g}-fausses": s["fausses"], f"sansBorne{g}-botnet": part(*s["rappel_par_famille"]["Botnet"]), f"avecBorne{g}-fausses": e["avis"]["validation"]["fausses"],
                 f"avecBorne{g}-botnet": part(*e["avis"]["validation"]["rappel_par_famille"]["Botnet"])})


def bornes_un_pour_cent(c: dict) -> tuple[int, int]:
    """Fausses alertes par heure quand le seuil laisse passer 1 % des normaux de la validation : du modèle le plus calme au plus bavard, à la dizaine."""
    v = [f["un_pour_cent"]["fausses_par_heure"] for modele in c.values() for f in modele.values()]
    return int(min(v) // 10 * 10), int(-(-max(v) // 10) * 10)


def jamais_vues() -> None:
    """Épreuve C : la famille est absente de l'entraînement."""
    c, b = lire("test_C"), lire("test_B")
    lignes = []
    for f, x in c["xgboost"].items():
        apprise = b["xgboost"][0]["usuel"]["familles"][f]
        cases = [(m, p, c[m][f][p]) for m, p in (("xgboost", "usuel"), ("foret", "usuel"), ("xgboost", "un_pour_cent"), ("autoencodeur", "un_pour_cent"), ("isolation", "un_pour_cent"))]
        lignes.append([f, nombre(x["usuel"]["n"]), pourcent(apprise[0] / apprise[1], 1), *(pourcent(e["trouvees"] / e["n"], 1) for _, _, e in cases)])
        for m in c:
            for p in ("usuel", "budget", "un_pour_cent"):
                e = c[m][f][p]
                poser(**{f"C-{m}-{f}-{p}": pourcent(e["trouvees"] / e["n"], 1), f"C-{m}-{f}-{p}-k": part(e["trouvees"], e["n"])})
    ecrire(RAPPORT / "tableaux" / "jamaisVue.tex", "\n".join([
        "% écrit par « python -m ids.chiffres »", r"\begin{tabularx}{\linewidth}{@{}lr*{6}{R}@{}}", r"\toprule",
        r"& & \multicolumn{3}{c}{Seuil 0,5} & \multicolumn{3}{c}{1~\% du trafic normal signalé} \\", r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
        r"Famille retirée & Flux & XGBoost, apprise & XGBoost & Forêt & XGBoost & Auto-encodeur & Isolation Forest \\", r"\midrule",
        *(" & ".join(x) + r" \\" for x in lignes), r"\bottomrule", r"\end{tabularx}"]) + "\n")
    bas, haut = bornes_un_pour_cent(c)
    poser(unPourCentBas=bas, unPourCentHaut=haut)


NOMS_2018 = {"FTP-BruteForce - Attempted": "Force brute FTP, sans effet", "SSH-BruteForce": "Force brute SSH", "DoS GoldenEye": "GoldenEye",
             "DoS GoldenEye - Attempted": "GoldenEye, sans effet", "DoS Slowloris": "Slowloris", "DoS Slowloris - Attempted": "Slowloris, sans effet"}


def autre_reseau() -> None:
    """Épreuve D : les modèles de l'épreuve B sur deux journées de 2018."""
    d, b = lire("test_D"), lire("test_B")
    etiquettes = [k for k in NOMS_2018 if not k.endswith("Attempted")]
    lignes = []
    for n, titre in NOMS.items():
        m = d["modeles"][n]
        if n != "plancher":
            lignes.append([titre, proche(moyenne(b[n], "aire_roc"), 3), proche(m["aire_roc"], 3), nombre(m["usuel"]["fausses_par_heure"], 0 if m["usuel"]["fausses_par_heure"] >= 10 else 1),
                           *(pourcent(m["usuel"]["familles"][k][0] / m["usuel"]["familles"][k][1], 1) for k in etiquettes)])
        poser(**{f"D-{n}-auc": proche(m["aire_roc"], 3)})
        for p in ("usuel", "budget", "recale"):
            poser(**{f"D-{n}-{p}-fausses": nombre(m[p]["fausses_par_heure"], 0 if m[p]["fausses_par_heure"] >= 10 else 1)})
            for k, (vus, total) in m[p]["familles"].items():
                poser(**{f"D-{n}-{p}-{k}": pourcent(vus / total, 1)})
    ecrire(RAPPORT / "tableaux" / "autreReseau.tex", "\n".join([
        "% écrit par « python -m ids.chiffres »", r"\begin{tabularx}{\linewidth}{@{}l*{6}{R}@{}}", r"\toprule",
        r"& \multicolumn{2}{c}{Aire ROC} & \multicolumn{4}{c}{Réseau de 2018, seuil habituel} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-7}",
        "Modèle & 2017 & 2018 & Fausses/h & " + " & ".join(NOMS_2018[k] + r" (\%)" for k in etiquettes) + r" \\", r"\midrule",
        *(" & ".join(x) + r" \\" for x in lignes), r"\bottomrule", r"\end{tabularx}"]) + "\n")
    poser(heures2018=nombre(d["heures"], 1), **{f"n2018-{k}": v for k, v in d["effectifs"].items()})


VARIANTES = {"port": "Port de destination ajouté", "sans-empreinte": "Sans les variables propres au système", "tentatives-normales": "Tentatives sans effet comptées comme normales",
             "marge-120s": "Marge de 120~s à chaque frontière", "melange": "Étiquettes mélangées au hasard"}


def variantes() -> None:
    v, b = lire("test_variantes"), lire("test_B")["xgboost"][0]
    reference = b["usuel"] | {"aire_roc": b["aire_roc"]}
    lignes = []
    for cle, titre, r in [("reference", "Modèle de référence", reference), *((k, t, v[k]) for k, t in VARIANTES.items())]:
        lignes.append([titre, proche(r["aire_roc"], 3 if cle == "melange" else 5), nombre(r["fausses_par_heure"], 2), nombre(r["fn"]), nombre(r["vp"] + r["fn"]), proche(r["f1"], 4)])
        poser(**{f"V-{cle}-auc": proche(r["aire_roc"], 3 if cle == "melange" else 5), f"V-{cle}-fausses": nombre(r["fausses_par_heure"], 2), f"V-{cle}-fp": r["fp"], f"V-{cle}-fn": r["fn"], f"V-{cle}-f1": proche(r["f1"], 4)})
    tableau("variantes", "Lrrrrr", ["Variante de XGBoost", "Aire ROC", "Fausses/h", "Manquées", "Attaques", "F1"], lignes)
    t = v["tentatives_signalees"]
    poser(tentativesSignalees=pourcent(sum(k for k, _ in t.values()) / sum(n for _, n in t.values()), 1))


def bancs() -> None:
    """NSL-KDD et UNSW-NB15, découpages officiels."""
    b = lire("bancs")
    lignes = []
    for n, titre in NOMS.items():
        ligne = [titre]
        for banc in ("NSL-KDD", "UNSW-NB15"):
            m = b[banc]["modeles"][n]
            ligne += [pourcent(moyenne(m, "exactitude"), 1), proche(moyenne(m, "f1"), 3), pourcent(moyenne(m, "taux_fausses_alertes"), 1)]
            poser(**{f"{banc}-{n}-exactitude": pourcent(moyenne(m, "exactitude"), 1), f"{banc}-{n}-f1": proche(moyenne(m, "f1"), 3), f"{banc}-{n}-taux": pourcent(moyenne(m, "taux_fausses_alertes"), 1),
                     f"{banc}-{n}-rappel": pourcent(moyenne(m, "rappel"), 1), f"{banc}-{n}-auc": proche(moyenne(m, "aire_roc"), 3), f"{banc}-{n}-connues": pourcent(moyenne(m, "rappel_connues"), 1)})
            if "rappel_nouvelles" in m[0]:
                poser(**{f"{banc}-{n}-nouvelles": pourcent(moyenne(m, "rappel_nouvelles"), 1)})
        lignes.append(ligne)
    ecrire(RAPPORT / "tableaux" / "bancs.tex", "\n".join([
        "% écrit par « python -m ids.chiffres »", r"\begin{tabularx}{\linewidth}{@{}l*{6}{R}@{}}", r"\toprule",
        r"& \multicolumn{3}{c}{NSL-KDD} & \multicolumn{3}{c}{UNSW-NB15} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Modèle & Exact. (\%) & F1 & Normaux signalés (\%) & Exact. (\%) & F1 & Normaux signalés (\%) \\", r"\midrule",
        *(" & ".join(x) + r" \\" for x in lignes), r"\bottomrule", r"\end{tabularx}"]) + "\n")
    poser(nslTypesNouveaux=b["NSL-KDD"]["attaques_de_type_nouveau"], nslAttaquesTest=b["NSL-KDD"]["attaques_test"], nslPartNouveaux=pourcent(b["NSL-KDD"]["attaques_de_type_nouveau"] / b["NSL-KDD"]["attaques_test"], 0))


def labo() -> None:
    t = lire("labo")
    poser(paquetsSeconde=nombre(round(sum(r["trames"] for r in t) / sum(r["secondes_lecture"] for r in t), -3)))
    tableau("labo", "l*{5}{R}", ["Capture", "Flux", "Dont essais", "Essais signalés", "Normaux signalés", "Alertes affichées"],
            [[protege(r["nom"]), nombre(r["flux"]), nombre(r["essais"]), nombre(r["essais_signales"]), nombre(r["normaux_signales"]), nombre(r["alertes"])] for r in t])
    for r in t:
        poser(**{f"labo-{r['nom']}": part(r["essais_signales"], r["essais"]), f"laboAlertes-{r['nom']}": r["alertes"], f"laboFlux-{r['nom']}": r["flux"], f"laboEssais-{r['nom']}": r["essais"],
                 f"laboNormaux-{r['nom']}": r["normaux_signales"]})
        if r["score_essais"]:
            poser(**{f"laboScore-{r['nom']}": nombre(r["score_essais"][1], 3)})


def importances() -> None:
    i = lire("importance")
    ordre = sorted(i["moyenne"], key=i["moyenne"].get, reverse=True)
    poser(empreinteMin=pourcent(min(i["part_empreinte"].values()), 0), empreinteMax=pourcent(max(i["part_empreinte"].values()), 0),
          empreinteFamilleMax=max(i["part_empreinte"], key=i["part_empreinte"].get), premiereVariable=en_phrase(LIBELLES[ordre[0]][0]), premierePart=pourcent(i["moyenne"][ordre[0]], 0),
          partDix=pourcent(sum(i["moyenne"][n] for n in ordre[:10]), 0))


def transfert() -> None:
    """Analyse faite après l'ouverture du test : ce qui ne passe pas d'un réseau à l'autre."""
    t, d = lire("transfert"), lire("test_D")
    f, ssh, r = t["fausses"], t["ssh"], t["rafales"]
    reste = 5 * (f["flux"] - f["refusees"]) / d["heures"]  # un flux normal sur cinq a été gardé
    poser(faussesAilleurs=f["flux"], faussesAilleursBalayage=pourcent(f["balayage"] / f["flux"], 1), faussesAilleursRefusees=pourcent(f["refusees"] / f["flux"], 1),
          faussesAilleursExternes=pourcent(f["externes"] / f["flux"], 1), faussesAilleursSources=f["sources"], faussesAilleursReste=nombre(reste, 1),
          faussesAilleursSmb=f["ports"]["445"], faussesAilleursTelnet=f["ports"]["23"])
    colonnes = ("2017", "2018", "labo")
    lignes = [["Flux d'attaque lus", *(nombre(ssh["flux"][c]) for c in colonnes)]]
    for v, valeur in ssh["medianes"].items():
        nom, unite = LIBELLES[v]
        secondes = unite == "us"
        lignes.append([protege(nom) + (" (s)" if secondes else ""), *(nombre(valeur[c] / 1e6, 2) if secondes else nombre(valeur[c]) for c in colonnes)])
    lignes.append(["Score d'attaque du flux médian", *(proche(ssh["score_du_flux_median"][c], 4) if ssh["score_du_flux_median"][c] >= 5e-4 else nombre(ssh["score_du_flux_median"][c], 5) for c in colonnes)])
    lignes += [[], ["Connexions par minute, attaque (médiane)", *(nombre(r[c]["attaque_mediane"]) for c in colonnes)],
               ["Connexions par minute, trafic normal (maximum)", *(nombre(r[c]["normal_max"]) if "normal_max" in r[c] else "--" for c in colonnes)]]
    tableau("ssh", "Lrrr", ["", "2017", "2018", "Labo"], lignes)
    for c in ("2018", "labo"):
        suite = ssh["remplacements"][c]
        poser(**{f"ssh-{c}-gestes": len(suite), f"ssh-{c}-arrivee": nombre(suite[-1]["score"], 2)})
    for c in colonnes:
        poser(**{f"ssh-{c}-duree": nombre(ssh["medianes"]["Flow Duration"][c] / 1e6, 1), f"rafale-{c}": r[c]["attaque_mediane"]})
        if "normal_max" in r[c]:
            poser(**{f"rafale-{c}-normal": r[c]["normal_max"]})
    sans = f["par_etiquette"]
    poser(**{f"sansEmpreinte-{k}": part(sans[k]["sans_empreinte"], sans[k]["flux"]) for k in ("SSH-BruteForce", "DoS GoldenEye", "DoS Slowloris")})
    poser(elargiAjoutes=sum(t["elargi"]["ajoutes"].values()))
    for x in t["elargi"]["captures"]:
        poser(**{f"elargi-{x['nom']}": part(x["elargi"]["trouvees"], x["attaque"]), f"elargiAvant-{x['nom']}": part(x["reference"]["trouvees"], x["attaque"])})


def rejeu() -> None:
    jours = lire("rejeu").values()
    poser(rejeuAlertes=sum(j["alertes"] for j in jours), rejeuAlertesFausses=sum(j["alertes_fausses"] for j in jours),
          rejeuFlux=nombre(sum(j["trouvees"] + j["fausses"] for j in jours)))


OUTILS = {"Modèles": {"scikit-learn": "scikit-learn", "xgboost": "XGBoost", "torch": "PyTorch"}, "Données": {"numpy": "NumPy", "pandas": "pandas", "pyarrow": "PyArrow"},
          "Application": {"fastapi": "FastAPI", "uvicorn": "Uvicorn"}, "Figures": {"matplotlib": "Matplotlib"}, "Tests": {"pytest": "pytest", "playwright": "Playwright"}}


def outils() -> None:
    """Versions lues dans l'environnement qui a fait les calculs."""
    lignes = [["Langage", "Python " + ".".join(map(str, sys.version_info[:2]))]]
    lignes += [[usage, ", ".join(f"{nom} {version(paquet)}" for paquet, nom in p.items())] for usage, p in OUTILS.items()]
    tableau("outils", "P{3cm}L", ["Usage", "Outils et versions"], lignes)


def puissance() -> None:
    """Fausses alertes de départ nécessaires pour qu'une division par deux exactement ait une borne basse au-dessus de 1 (comptes indépendants)."""
    n = next(n for n in range(2, 1000, 2) if np.log(2) > 1.96 * np.sqrt(1 / n + 2 / n))
    taux = np.mean([e["usuel"]["fausses_par_heure"] for e in lire("test_B")["xgboost"]])
    poser(faussesNecessaires=n, heuresNecessaires=nombre(round(n / float(taux))))


def anglais() -> None:
    """Les mêmes nombres, écrits à l'anglaise pour le résumé en anglais."""
    for k in ("variablesRetenues", "B-xgboost-rappel", "B-xgboost-fausses", "B-logistique-fausses", "faussesAvant", "faussesApres", "testBheures"):
        poser(**{f"en-{k}": str(valeurs[k]).replace("\\,", " ").replace(",", ".").replace(" ", ",")})


def verification() -> None:
    """La seconde passe de l'évaluation et les contrôles d'acceptation."""
    v, o = lire("verification"), lire("ouvertures")
    ailleurs = v["Linux x86_64"].values()
    poser(memeMachineEcarts=sum(p["ecarts"] for p in v["Darwin arm64"].values()), autreMachineEcarts=sum(p["ecarts"] for p in ailleurs),
          autreMachineValeurs=sum(p["valeurs"] for p in ailleurs), ouvertures=len(o))


def acceptation() -> None:
    u = lire("uat")
    etat = {0: "tenu", 1: "manqué", 3: "non mesuré"}
    tableau("uat", "lP{4.1cm}Lr", ["", "Contrôle", "Mesure", ""], [[protege(x["porte"]), protege(x["nom"]), insecable(protege(x["mesure"])), etat[x["code"]]] for x in u["portes"]])
    poser(uatTenus=sum(x["code"] == 0 for x in u["portes"]), uatTotal=len(u["portes"]), testsTotal=u["tests"], sabotages=u["sabotages"])


PARTIES = [conception, donnees, parite, analyse, erreurs, reglages, detection, quatre_leviers, jamais_vues, autre_reseau, variantes, bancs, labo, importances, transfert, rejeu, outils, puissance, anglais, verification, acceptation]


def main() -> int:
    manque = []
    (RAPPORT / "tableaux").mkdir(parents=True, exist_ok=True)
    for partie in PARTIES:
        lus.clear()
        avant = dict(valeurs)
        try:
            partie()
        except FileNotFoundError as e:
            manque.append(f"{partie.__name__} : pas encore de {e.filename}")
        origines.update({k: sorted(lus) for k in valeurs if k not in avant})
    (RESULTATS / "resultats.json").write_text(json.dumps({k: {"valeur": v, "source": origines[k]} for k, v in valeurs.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    ecrire(RAPPORT / "chiffres.tex", "% écrit par « python -m ids.chiffres » : ne pas modifier à la main\n" + "".join(f"\\chiffre{{{k}}}{{{v}}}\n" for k, v in valeurs.items()))
    print(f"{len(valeurs)} chiffres", *manque, sep="\n")
    return 1 if manque else 0


if __name__ == "__main__":
    sys.exit(main())

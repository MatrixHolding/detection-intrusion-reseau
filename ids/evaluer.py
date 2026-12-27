"""Ouverture du test. Tout est réglé et entraîné avant ; ici on ne fait que mesurer.

Le critère de réussite est écrit dans `resultats/criteres.json` avant la première ouverture. Chaque
ouverture est inscrite dans `resultats/ouvertures.json` avec l'empreinte des critères et des modèles :
si l'un d'eux a changé depuis la première, l'évaluation s'arrête.

    python -m ids.evaluer A B leviers C D variantes
    python -m ids.evaluer verifier A B leviers C D variantes     refait tout et compare à la première passe
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd

from ids import decoupage, leviers, mesures, seuils
from ids.donnees import RACINE, charger_cic2018
from ids.entrainer import GRAINES, MODELES, charger_jeu, roles
from ids.epreuves import VARIANTES, variante
from ids.modeles import NOMS, AutoEncodeur, Boosting
from ids.variables import CLASSES, RETENUES, TENTATIVE, codes, matrice

RESULTATS = RACINE / "resultats"
CRITERES = RESULTATS / "criteres.json"
OUVERTURES = RESULTATS / "ouvertures.json"
VERIFICATION, SECONDE = RESULTATS / "verification.json", RESULTATS / "seconde_passe"
MACHINE = f"{platform.system()} {platform.machine()}"
TAUX_ANOMALIE = 0.01  # les détecteurs d'anomalies alertent sur 1 % du trafic normal de validation


class TestFerme(RuntimeError):
    """Le critère manque ou a changé : le test reste fermé."""


def empreinte_modeles() -> str:
    h = hashlib.sha256()
    for f in sorted(MODELES.rglob("*")):
        if f.is_file():
            h.update(str(f.relative_to(MODELES)).encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def ouvrir(parties: list[str]) -> None:
    if not CRITERES.exists():
        raise TestFerme("resultats/criteres.json n'existe pas : écrire le critère avant d'ouvrir le test")
    acte = {"le": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "parties": parties,
            "criteres": hashlib.sha256(CRITERES.read_bytes()).hexdigest(), "modeles": empreinte_modeles()}
    actes = json.loads(OUVERTURES.read_text(encoding="utf-8")) if OUVERTURES.exists() else []
    for cle in ("criteres", "modeles"):
        if actes and actes[0][cle] != acte[cle]:
            raise TestFerme(f"{cle} : changement depuis la première ouverture du {actes[0]['le']}")
    OUVERTURES.write_text(json.dumps(actes + [acte], ensure_ascii=False, indent=1), encoding="utf-8")


def relire(epreuve: str, nom: str, graine: int):
    d = MODELES / f"{epreuve}_{nom}_{graine}"
    if (d / "arbres.ubj").exists():
        return Boosting.relire(d)
    return AutoEncodeur.relire(d) if (d / "autoencodeur.pt").exists() else joblib.load(d / "modele.joblib")


def empreintes_lignes(X: np.ndarray, bloc: int = 50_000) -> np.ndarray:
    """Une empreinte par ligne. Par blocs, car retourner tout le tableau en colonnes fait travailler le disque quand la mémoire manque."""
    return np.concatenate([pd.util.hash_pandas_object(pd.DataFrame(X[i:i + bloc]), index=False).to_numpy() for i in range(0, len(X), bloc)])


def heures_normales(infos) -> float:
    """Durée observée de trafic normal, d'après les étiquettes du jeu : une variante qui les change garde la même durée."""
    n = (infos.etiquette == "BENIGN").to_numpy()
    return mesures.heures_observees(infos.ts.to_numpy()[n], infos.jour.astype(str).to_numpy()[n])


def par_famille(y: np.ndarray, alerte: np.ndarray) -> dict[str, list]:
    sortie = {}
    for c in range(1, len(CLASSES)):
        n, k = int((y == c).sum()), int(alerte[y == c].sum())
        if n:
            sortie[CLASSES[c]] = [k, n, *mesures.wilson(k, n)]
    return sortie


def courbe(normaux: np.ndarray, attaques: np.ndarray, heures: float) -> list[list[float]]:
    """Rappel pour 0, 1, 2, 5, 10, 20… fausses alertes sur le test : [fausses alertes par heure, rappel]."""
    n, a = np.sort(normaux)[::-1], np.sort(attaques)
    pas = [k for k in [0] + [c * 10**e for e in range(6) for c in (1, 2, 5)] if k < len(n)]
    seuils_essayes = np.nextafter(n[pas], n.dtype.type(np.inf))
    fausses = np.searchsorted(-n, -seuils_essayes, side="right")
    return [[float(f / heures), float(1 - np.searchsorted(a, s) / len(a))] for f, s in zip(fausses, seuils_essayes)]


def mesurer_modele(m, nom: str, valid, test, neuf: np.ndarray) -> dict:
    """Mesures d'un modèle sur le test, au seuil usuel puis au seuil réglé sur la validation pour 1 fausse alerte / h."""
    (Xv, yv, iv), (Xt, yt, it) = valid, test
    depart = time.time()
    st = m.score(Xt)
    vitesse = len(Xt) / (time.time() - depart)
    sv, attaque, hv, ht = m.score(Xv), yt != 0, heures_normales(iv), heures_normales(it)
    usuel = 0.5 if m.supervise else seuils.seuil_budget(sv[yv == 0], 1.0, TAUX_ANOMALIE * int((yv == 0).sum()))
    budget = seuils.seuil_budget(sv[yv == 0], hv, leviers.BUDGET)
    r = {"flux_par_seconde": round(vitesse), "aire_roc": mesures.aire_roc(attaque, st),
         "precision_moyenne": mesures.precision_moyenne(attaque, st), "heures": ht, "courbe": courbe(st[~attaque], st[attaque], ht)}
    for cle, s in (("usuel", usuel), ("budget", budget)):
        a = st >= s
        r[cle] = {"seuil": s} | mesures.scores(attaque, a) | {"familles": par_famille(yt, a)}
        r[cle]["fausses_par_heure"] = r[cle]["fp"] / ht
    r["hors_doublons"] = mesures.scores(attaque[neuf], st[neuf] >= usuel) | {"n": int(neuf.sum())}
    if m.supervise:
        p = m.proba(Xt).argmax(1)
        c = np.zeros((len(CLASSES), len(CLASSES)), int)
        np.add.at(c, (yt, p), 1)
        presentes = np.flatnonzero(c.sum(1))
        f1 = [2 * c[k, k] / max(c[k].sum() + c[:, k].sum(), 1) for k in presentes]
        r |= {"confusion": c.tolist(), "f1_macro": float(np.mean(f1)), "f1_par_classe": {CLASSES[k]: float(f) for k, f in zip(presentes, f1)}}
    return r


def tableau(epreuve: str, X, y, infos) -> dict:
    sortie = {}
    for g in GRAINES:
        role = roles(epreuve, y, infos, g if epreuve == "A" else 0)
        parts = [(X[role == k], y[role == k], infos[role == k]) for k in (decoupage.VALIDATION, decoupage.TEST)]
        neuf = ~np.isin(empreintes_lignes(parts[1][0]), empreintes_lignes(X[role == decoupage.ENTRAINEMENT]))
        for nom in NOMS:
            sortie.setdefault(nom, []).append(mesurer_modele(relire(epreuve, nom, g), nom, *parts, neuf))
            b = sortie[nom][-1]
            print(epreuve, nom, g, f"AP {b['precision_moyenne']:.6f} · usuel fp {b['usuel']['fp']} fn {b['usuel']['fn']} · "
                  f"budget fp {b['budget']['fp']} fn {b['budget']['fn']}", flush=True)
    return sortie


def evaluer_leviers(X, y, infos) -> dict:
    """Les quatre leviers, cumulés un par un, avec les réglages figés sur la validation."""
    t = roles("B", y, infos) == decoupage.TEST
    X, y, infos = X[t], y[t], infos[t].reset_index(drop=True)
    reglages, attaque, sortie = json.loads(leviers.REGLAGES.read_text(encoding="utf-8"))["graines"], y != 0, {}
    ts = infos.ts.to_numpy()
    blocs = ts // (10 * 60_000_000)
    for g in GRAINES:
        etrangete, lignes, marques = relire("B", "autoencodeur", g).score(X), {}, {}
        for nom, e in reglages[str(g)]["etapes"].items():
            r = e["reglage"]
            score = relire("B", "xgboost" if r["poids"] == 1 else f"xgboost-poids{r['poids']}", g).score(X)
            alerte = seuils.decider(score, etrangete, r)
            groupe = seuils.grouper(ts, infos.src.to_numpy(), infos.dst.to_numpy(), alerte)
            lignes[nom] = leviers.mesurer(score, etrangete, attaque, y, infos, r) | {"reglage": r}
            marques[nom] = (alerte & ~attaque, seuils.fausses_alertes_groupees(groupe, attaque))
        n = ~attaque
        for nom in lignes:
            for cle, k in (("rapport_flux", 0), ("rapport_groupes", 1)):
                lignes[nom][cle] = mesures.rapport_par_blocs(marques["reference"][0][n], marques[nom][k][n], blocs[n])
        sortie[g] = lignes
        print("leviers", g, {k: (v["fausses"], v["groupees"], v["manquees"]) for k, v in lignes.items()}, flush=True)
    return sortie


def evaluer_jamais_vues(X, y, infos) -> dict:
    """Épreuve C : part de la famille retirée que chaque modèle signale quand même, au même budget de fausses alertes."""
    role, sortie = roles("B", y, infos), {}
    v, t = role == decoupage.VALIDATION, role == decoupage.TEST
    hv, ht = heures_normales(infos[v]), heures_normales(infos[t])
    for nom in ("xgboost", "foret", "isolation", "autoencodeur"):
        commun = None if nom in ("xgboost", "foret") else relire("B", nom, 0)
        for c in range(1, len(CLASSES)):
            m = commun or relire("C", f"{nom}-sans{c}", 0)
            sv, sn, sa = m.score(X[v & (y == 0)]), m.score(X[t & (y == 0)]), m.score(X[t & (y == c)])
            points = {"usuel": 0.5 if m.supervise else seuils.seuil_budget(sv, 1.0, TAUX_ANOMALIE * len(sv)),
                      "budget": seuils.seuil_budget(sv, hv, leviers.BUDGET),
                      "un_pour_cent": seuils.seuil_budget(sv, 1.0, TAUX_ANOMALIE * len(sv))}
            sortie.setdefault(nom, {})[CLASSES[c]] = {
                k: {"trouvees": int((sa >= s).sum()), "n": len(sa), "intervalle": mesures.wilson(int((sa >= s).sum()), len(sa)),
                    "fausses_par_heure": float((sn >= s).sum() / ht)} for k, s in points.items()} | {
                "aire_roc": mesures.aire_roc(np.r_[np.ones(len(sa)), np.zeros(len(sn))], np.r_[sa, sn])}
        print("jamais vue", nom, {k: round(e["budget"]["trouvees"] / e["budget"]["n"], 3) for k, e in sortie[nom].items()}, flush=True)
    return sortie


def evaluer_2018(X, y, infos) -> dict:
    """Épreuve D : deux journées d'un autre réseau. 1 flux normal sur 5 a été gardé, il compte donc pour 5."""
    v = roles("B", y, infos) == decoupage.VALIDATION
    Xv, yv, hv = X[v], y[v], heures_normales(infos[v])
    d = charger_cic2018(RETENUES + ["etiquette", "ts", "jour", "src", "dst"])
    Z, z = matrice(d), codes(d.etiquette)
    e, normal, heures = d.etiquette.to_numpy(), z == 0, heures_normales(d)
    ts, jour = d.ts.to_numpy(), d.jour.to_numpy()
    debut = np.zeros(len(d), bool)  # la première heure normale de chaque journée sert au recalage du seuil
    for j in np.unique(jour):
        debut |= normal & (jour == j) & (ts < ts[normal & (jour == j)].min() + mesures.HEURE)
    sortie = {"heures": heures, "effectifs": {k: int(n) for k, n in d.etiquette.value_counts().items()}, "modeles": {}}
    for nom in NOMS:
        m = relire("B", nom, 0)
        sv, s = m.score(Xv), m.score(Z)
        points = {"usuel": 0.5 if m.supervise else seuils.seuil_budget(sv[yv == 0], 1.0, TAUX_ANOMALIE * int((yv == 0).sum())),
                  "budget": seuils.seuil_budget(sv[yv == 0], hv, leviers.BUDGET),
                  # 1 h observée par journée, 1 flux normal gardé sur 5 : le budget porte sur le trafic entier.
                  "recale": seuils.seuil_budget(s[debut], len(np.unique(jour)) / 5, leviers.BUDGET)}
        r = {"aire_roc": mesures.aire_roc(z[z >= 0] != 0, s[z >= 0])}
        for cle, seuil in points.items():
            a = s >= seuil
            juges = normal & ~debut if cle == "recale" else normal
            r[cle] = {"seuil": float(seuil), "taux_fausses_alertes": float(a[juges].mean()),
                      "fausses_par_heure": float(5 * a[juges].sum() / (heures - (len(np.unique(jour)) if cle == "recale" else 0))),
                      "familles": {k: [int(a[e == k].sum()), int((e == k).sum())] for k in np.unique(e[~normal])}}
        sortie["modeles"][nom] = r
        print("2018", nom, f"AUC {r['aire_roc']:.4f}", {k: (round(r[k]["fausses_par_heure"], 1), {f: round(a / b, 3) for f, (a, b) in r[k]["familles"].items()}) for k in points}, flush=True)
    return sortie


def evaluer_variantes(X, y, infos) -> dict:
    sortie = {}
    for nom in VARIANTES:
        Z, z, role = variante(nom, X, y, infos)
        t, m = role == decoupage.TEST, relire("V", f"xgboost-{nom}", 0)
        s, attaque = m.score(Z[t]), z[t] != 0
        sortie[nom] = mesures.scores(attaque, s >= 0.5) | {
            "aire_roc": mesures.aire_roc(attaque, s), "precision_moyenne": mesures.precision_moyenne(attaque, s),
            "fausses_par_heure": float(((s >= 0.5) & ~attaque).sum() / heures_normales(infos[t])), "familles": par_famille(z[t], s >= 0.5)}
        print("variante", nom, {k: sortie[nom][k] for k in ("aire_roc", "fp", "fn")}, flush=True)
    tentative = y == TENTATIVE
    a = relire("B", "xgboost", 0).score(X[tentative]) >= 0.5
    e = infos.etiquette.astype(str).to_numpy()[tentative]
    sortie["tentatives_signalees"] = {k: [int(a[e == k].sum()), int((e == k).sum())] for k in np.unique(e)}
    return sortie


def ecarts(premiere, seconde, ou: str = "") -> list[str]:
    """Chemins des valeurs qui diffèrent entre deux passes. Les entiers doivent être égaux, les réels à un millionième près."""
    if isinstance(premiere, dict) and isinstance(seconde, dict):
        cles = premiere.keys() | seconde.keys()
        return [e for c in sorted(cles) if c != "flux_par_seconde" for e in ecarts(premiere.get(c), seconde.get(c), f"{ou}/{c}")]
    if isinstance(premiere, list) and isinstance(seconde, list) and len(premiere) == len(seconde):
        return [e for i, (a, b) in enumerate(zip(premiere, seconde)) for e in ecarts(a, b, f"{ou}/{i}")]
    if isinstance(premiere, float) and isinstance(seconde, float):
        return [] if math.isclose(premiere, seconde, rel_tol=1e-6, abs_tol=1e-6) or (math.isnan(premiere) and math.isnan(seconde)) else [ou]
    return [] if premiere == seconde else [ou]


def compte(resultat) -> int:
    """Nombre de valeurs que `ecarts` compare."""
    if isinstance(resultat, dict):
        return sum(compte(v) for c, v in resultat.items() if c != "flux_par_seconde")
    return sum(map(compte, resultat)) if isinstance(resultat, list) else 1


def comparer(partie: str, resultat: dict, machine: str = MACHINE) -> int:
    """Confronte une seconde passe au fichier de la première. Le compte est gardé machine par machine, car deux processeurs
    n'arrondissent pas de la même façon et un flux posé juste sur un seuil peut changer de côté."""
    premiere = json.loads((RESULTATS / f"test_{partie}.json").read_text(encoding="utf-8"))
    trouves = ecarts(premiere, json.loads(json.dumps(resultat)))
    ou = SECONDE / machine.replace(" ", "-")
    ou.mkdir(parents=True, exist_ok=True)
    (ou / f"test_{partie}.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    bilan = json.loads(VERIFICATION.read_text(encoding="utf-8")) if VERIFICATION.exists() else {}
    bilan.setdefault(machine, {})[partie] = {"valeurs": compte(premiere), "ecarts": len(trouves), "exemples": trouves[:20]}
    VERIFICATION.write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")
    print("vérification", partie, f"{len(trouves)} écart(s)", trouves[:5], flush=True)
    return len(trouves)


def main(argv: list[str]) -> int:
    seconde, argv = argv[:1] == ["verifier"], [a for a in argv if a != "verifier"]
    donnees = charger_jeu()
    ouvrir(argv)
    actions = {"A": lambda: tableau("A", *donnees), "B": lambda: tableau("B", *donnees), "leviers": lambda: evaluer_leviers(*donnees),
               "C": lambda: evaluer_jamais_vues(*donnees), "D": lambda: evaluer_2018(*donnees), "variantes": lambda: evaluer_variantes(*donnees)}
    total = 0
    for partie in argv:
        resultat = actions[partie]()
        if seconde:
            total += comparer(partie, resultat)
        else:
            (RESULTATS / f"test_{partie}.json").write_text(json.dumps(resultat, ensure_ascii=False, indent=1), encoding="utf-8")
    return int(total > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

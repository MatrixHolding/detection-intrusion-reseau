"""Réglage des quatre leviers contre les fausses alertes. Tout se passe sur l'entraînement et la validation.

    python -m ids.leviers difficiles     repère les flux normaux confondus, puis ré-entraîne en les pesant plus
    python -m ids.leviers regler         choisit poids, seuil et double avis sur la validation
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ids import decoupage, mesures, seuils
from ids.donnees import RACINE
from ids.entrainer import ESSAIS, GRAINES, MODELES, charger_jeu, dossier, roles
from ids.modeles import AutoEncodeur, Boosting, creer
from ids.reglages import BUDGET, PLIS, POIDS, SCORE_DIFFICILE
from ids.variables import CLASSES

REGLAGES = RACINE / "resultats" / "leviers_validation.json"


def _reglage() -> dict:
    return json.loads((ESSAIS / "B_xgboost_0.json").read_text(encoding="utf-8"))["reglage"]


def plis_chronologiques(infos, y, role) -> np.ndarray:
    """Numéro de pli de chaque flux d'apprentissage : trois tranches de temps dans chaque fenêtre."""
    pli = np.full(len(y), -1, np.int8)
    ts = infos.ts.to_numpy()
    for i in infos.groupby(["jour", "etiquette"], observed=True).indices.values():
        i = i[role[i] == decoupage.ENTRAINEMENT]
        i = i[np.argsort(ts[i], kind="stable")]
        pli[i] = np.arange(len(i)) * PLIS // max(len(i), 1)
    return pli


def normaux_difficiles(X, y, infos, role) -> np.ndarray:
    """Normaux qu'un modèle entraîné sur les autres tranches prend pour une attaque, ou presque."""
    pli, note = plis_chronologiques(infos, y, role), np.zeros(len(y), np.float32)
    v = role == decoupage.VALIDATION
    for k in range(PLIS):
        a, dehors = (pli >= 0) & (pli != k), pli == k
        note[dehors] = creer("xgboost", len(CLASSES), 0, **_reglage()).ajuster(X[a], y[a], X[v], y[v]).score(X[dehors])
    return (y == 0) & (role == decoupage.ENTRAINEMENT) & (note >= SCORE_DIFFICILE)


def entrainer_difficiles(donnees) -> None:
    X, y, infos = donnees
    role = roles("B", y, infos)
    dur = normaux_difficiles(X, y, infos, role)
    np.save(MODELES / "difficiles.npy", np.flatnonzero(dur))
    a, v = role == decoupage.ENTRAINEMENT, role == decoupage.VALIDATION
    print(f"{dur.sum()} normaux difficiles sur {int((a & (y == 0)).sum())}", flush=True)
    for w in POIDS:
        for g in GRAINES:
            poids = np.where(dur[a], w, 1).astype(np.float32)
            m = creer("xgboost", len(CLASSES), g, **_reglage()).ajuster(X[a], y[a], X[v], y[v], poids=poids)
            m.enregistrer(dossier("B", f"xgboost-poids{w}", g))
            s = m.score(X[v])
            print(f"poids {w} graine {g} : PM {mesures.precision_moyenne(y[v] != 0, s):.6f}", mesures.confusion(y[v] != 0, s >= 0.5), flush=True)


def mesurer(score, etrangete, attaque, y, infos, r) -> dict:
    """Fausses alertes par heure (par flux, puis groupées), rappel global et rappel par famille."""
    alerte = seuils.decider(score, etrangete, r)
    ts, jour = infos.ts.to_numpy(), infos.jour.astype(str).to_numpy()
    heures = mesures.heures_observees(ts[~attaque], jour[~attaque])
    groupe = seuils.grouper(ts, infos.src.to_numpy(), infos.dst.to_numpy(), alerte)
    groupees = int(seuils.fausses_alertes_groupees(groupe, attaque).sum())
    fausses = int((alerte & ~attaque).sum())
    return {"heures": heures, "fausses": fausses, "fausses_par_heure": fausses / heures,
            "groupees": groupees, "groupees_par_heure": groupees / heures,
            "manquees": int((~alerte & attaque).sum()), "rappel": float(alerte[attaque].mean()),
            "rappel_par_famille": {CLASSES[c]: [int(alerte[y == c].sum()), int((y == c).sum())] for c in range(1, len(CLASSES))}}


def regler(donnees) -> dict:
    X, y, infos = donnees
    v = roles("B", y, infos) == decoupage.VALIDATION
    X, y, infos = X[v], y[v], infos[v].reset_index(drop=True)
    attaque = y != 0
    ts, jour = infos.ts.to_numpy(), infos.jour.astype(str).to_numpy()
    heures = mesures.heures_observees(ts[~attaque], jour[~attaque])
    bilan = {"budget_par_heure": BUDGET, "score_difficile": SCORE_DIFFICILE, "graines": {}}
    for g in GRAINES:
        etrangete = AutoEncodeur.relire(dossier("B", "autoencodeur", g)).score(X)
        notes = {w: Boosting.relire(dossier("B", "xgboost" if w == 1 else f"xgboost-poids{w}", g)).score(X) for w in (1, *POIDS)}
        etapes = {"reference": {"poids": 1, "seuil": 0.5}}
        etapes["seuil"] = {"poids": 1, "seuil": seuils.seuil_budget(notes[1][~attaque], heures, BUDGET)}
        # Le poids se choisit au même budget de fausses alertes : celui qui manque le moins d'attaques.
        par_poids = {w: seuils.seuil_budget(notes[w][~attaque], heures, BUDGET) for w in notes}
        w = min(par_poids, key=lambda w: (int((notes[w][attaque] < par_poids[w]).sum()), w))
        etapes["difficiles"] = {"poids": w, "seuil": par_poids[w]}
        etapes["avis"] = {"poids": w} | seuils.regler_avis(notes[w], etrangete, y, par_poids[w])
        # Le même réglage sans la borne par famille : ce que coûterait le double avis si on l'allumait quand même.
        sans_borne = {"poids": w} | seuils.regler_avis(notes[w], etrangete, y, par_poids[w], perte_famille=1.0)
        bilan["graines"][g] = {
            "avis_sans_borne": {"reglage": sans_borne, "validation": mesurer(notes[w], etrangete, attaque, y, infos, sans_borne)},
            "manquees_par_poids": {str(k): int((notes[k][attaque] < s).sum()) for k, s in par_poids.items()},
            "etapes": {nom: {"reglage": r, "validation": mesurer(notes[r["poids"]], etrangete, attaque, y, infos, r)}
                       for nom, r in etapes.items()}}
    REGLAGES.write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")
    return bilan


def main(argv: list[str]) -> None:
    donnees = charger_jeu()
    if "difficiles" in argv:
        entrainer_difficiles(donnees)
    if "regler" in argv:
        for g, b in regler(donnees)["graines"].items():
            for nom, e in b["etapes"].items():
                m = e["validation"]
                print(g, nom, {k: round(x, 6) if x else x for k, x in e["reglage"].items()}, f"{m['fausses']} fausses ({m['fausses_par_heure']:.2f}/h), "
                      f"{m['groupees']} groupées ({m['groupees_par_heure']:.2f}/h), {m['manquees']} manquées", m["rappel_par_famille"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

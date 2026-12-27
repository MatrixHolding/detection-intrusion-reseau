"""D'où viennent les fausses alertes et les attaques manquées de la validation (XGBoost, graine 0, seuil 0,5).

    python -m ids.erreurs      écrit resultats/erreurs.json

Le compte des connexions SSH normales dans la partie de test a été ajouté après coup, pour expliquer le résultat
des leviers : il n'a servi à régler ni le modèle ni les seuils.
"""

from __future__ import annotations

import json

import numpy as np

from ids import decoupage
from ids.donnees import RACINE, charger_cic2017
from ids.entrainer import charger_jeu, dossier, roles
from ids.modeles import Boosting

SERVEUR, ATTAQUANT = "192.168.10.50", "172.16.0.1"


def main() -> None:
    X, y, infos = charger_jeu()
    role, modele = roles("B", y, infos), Boosting.relire(dossier("B", "xgboost", 0))
    v = np.flatnonzero(role == decoupage.VALIDATION)
    alerte = modele.score(X[v]) >= 0.5
    brut = charger_cic2017(["src", "dst", "dport", "etiquette"])
    etiquettes = brut["etiquette"].astype(str)
    f, m = v[alerte & (y[v] == 0)], v[~alerte & (y[v] != 0)]
    # Fenêtre de l'attaque SSH du mardi : les flux normaux vers ce serveur s'y mêlent à l'attaque.
    ts = infos.ts.to_numpy()
    ssh = (etiquettes == "SSH-Patator").to_numpy()
    episode = (ts >= ts[ssh].min()) & (ts <= ts[ssh].max()) & (brut["dst"] == SERVEUR).to_numpy() & (brut["dport"] == 22).to_numpy() & (y == 0)
    connexions = {}
    for nom, r in (("validation", decoupage.VALIDATION), ("test", decoupage.TEST)):
        i = np.flatnonzero(episode & (role == r))
        connexions[nom] = {"flux": len(i), "signalees": int((modele.score(X[i]) >= 0.5).sum())}
    sources = brut.loc[~etiquettes.str.endswith("Attempted") & (etiquettes != "BENIGN"), ["src", "etiquette"]].astype(str)
    bilan = {
        "fausses": len(f), "ssh_normales_pendant_attaque": connexions,
        "fausses_adresse_attaquant": int(((brut["src"].to_numpy()[f] == ATTAQUANT) | (brut["dst"].to_numpy()[f] == ATTAQUANT)).sum()),
        "manquees": {str(k): int(n) for k, n in etiquettes.iloc[m].value_counts().items()},
        "sources_par_attaque": {str(k): {str(a): int(n) for a, n in g["src"].value_counts().head(4).items()} for k, g in sources.groupby("etiquette")},
    }
    (RACINE / "resultats" / "erreurs.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(bilan, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

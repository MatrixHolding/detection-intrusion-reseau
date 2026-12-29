"""La chaîne complète, avec un petit modèle appris sur des captures fabriquées."""

import io
import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from fabrique import ACK, RST, SYN, T0, connexion, pcap, tcp

from ids.detecter import Detecteur, lisible
from ids.flux import CaptureIllisible
from ids.variables import CLASSES


def test_un_balayage_donne_une_seule_alerte_expliquee(petit_modele, balayage):
    r = Detecteur(petit_modele).analyser(io.BytesIO(pcap(balayage)), "essai.pcap")
    assert (r["nom"], r["trames"], r["juges"], r["flux_en_alerte"]) == ("essai.pcap", 240, 60, 40)
    (a,) = r["alertes"]
    assert (a["famille"], a["source"], a["cible"]) == ("Balayage", "10.9.9.9", "10.0.0.2")
    assert (a["flux"], a["nombre_ports"], len(a["ports"])) == (40, 40, 12)
    assert a["debut"] <= a["fin"] and len(a["raisons"]) == 3
    assert all(x["variable"] and x["valeur"] and x["bas"] <= x["haut"] for x in a["raisons"])
    assert sum(k["alertes"] for k in r["chronologie"]) == 40
    assert sum(k["normaux"] for k in r["chronologie"]) == 20


def test_deux_sources_ou_deux_minutes_font_deux_alertes(petit_modele):
    def salve(source, debut):
        return [t for k in range(5) for t in ((debut + k * 1000, tcp(source, 50000 + k, "10.0.0.2", 100 + k, SYN)),
                                              (debut + k * 1000 + 50, tcp("10.0.0.2", 100 + k, source, 50000 + k, RST | ACK)))]
    d = Detecteur(petit_modele)
    trames = salve("10.9.9.9", T0) + salve("10.9.9.8", T0 + 10_000_000) + salve("10.9.9.9", T0 + 70_000_000)
    assert [a["source"] for a in sorted(d.analyser(io.BytesIO(pcap(trames)))["alertes"], key=lambda a: a["debut"])] == ["10.9.9.9", "10.9.9.8", "10.9.9.9"]


def test_trafic_normal_sans_alerte(petit_modele):
    trames = [t for k in range(10) for t in connexion(port=41000 + k, debut=T0 + k * 100_000)]
    r = Detecteur(petit_modele).analyser(io.BytesIO(pcap(trames)))
    assert (r["juges"], r["flux_en_alerte"], r["alertes"]) == (10, 0, [])


def test_un_flux_d_un_seul_paquet_est_compte_mais_pas_juge(petit_modele):
    r = Detecteur(petit_modele).analyser(io.BytesIO(pcap(connexion() + [(T0 + 9_000_000, tcp("10.0.0.7", 1, "10.0.0.8", 2, SYN))])))
    assert (r["flux"], r["juges"], r["un_paquet"]) == (2, 1, 1)


def test_capture_sans_ip_est_une_erreur_pas_un_zero(petit_modele):
    arp = b"\x02" * 12 + b"\x08\x06" + b"\0" * 28
    with pytest.raises(CaptureIllisible, match="aucun paquet IP parmi les 3 trames"):
        Detecteur(petit_modele).analyser(io.BytesIO(pcap([(T0 + k, arp) for k in range(3)])))


def test_un_modele_d_autres_variables_est_refuse(petit_modele, tmp_path):
    fiche = json.loads((petit_modele / "reglage.json").read_text(encoding="utf-8"))
    (tmp_path / "reglage.json").write_text(json.dumps(fiche | {"variables": fiche["variables"][::-1]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="variables"):
        Detecteur(tmp_path)


def test_les_raisons_sont_les_valeurs_de_shapley_du_modele(petit_modele, flux_fabriques):
    """La somme des parts, plus les deux constantes, redonne l'écart entre la famille annoncée et « Normal »."""
    d, (X, y) = Detecteur(petit_modele), flux_fabriques
    X, famille = X[y != 0][:20], d.juger(X[y != 0][:20])["famille"]
    m = xgb.DMatrix(X)
    marge = d.arbres.arbres.predict(m, output_margin=True, strict_shape=True)
    constantes = d.arbres.arbres.predict(m, pred_contribs=True, strict_shape=True)[:, :, -1]
    rang, i = np.searchsorted(d.arbres.presentes, famille), np.arange(len(X))
    ecart = (marge - constantes)[i, rang] - (marge - constantes)[i, 0]
    assert np.allclose(d.arbres.raisons(X, famille).sum(1), ecart, atol=1e-3)


def test_alertes_en_rejeu_dites_justes_ou_fausses(petit_modele, flux_fabriques):
    d, n = Detecteur(petit_modele), 6
    X = np.repeat(flux_fabriques[0][flux_fabriques[1] == CLASSES.index("Balayage")][:1], n, 0)
    df = pd.DataFrame({"ts": T0 + np.arange(n) * 1000, "src": ["a", "a", "a", "b", "b", "b"], "dst": "c", "dport": 80, "Protocol": 6, "Flow Duration": 10})
    alertes, total = d.alertes(df, d.juger(X), X, attaque=np.array([1, 0, 0, 0, 0, 0], bool))
    assert {a["source"]: a["juste"] for a in alertes} == {"a": True, "b": False} and total == 2


@pytest.mark.parametrize("valeur, unite, texte", [
    (57, "us", "57 µs"), (1_800_000, "us", "1,8 s"), (12_000, "o", "12 ko"), (2.5e6, "o/s", "2,5 Mo/s"),
    (3, "n", "3"), (37_735.8, "/s", "37,7 k/s"), (0, "us", "0 µs"), (0.4567, "", "0,46")])
def test_valeurs_lisibles(valeur, unite, texte):
    assert lisible(valeur, unite) == texte

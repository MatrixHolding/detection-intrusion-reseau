"""Bout en bout : un vrai navigateur dépose les captures du labo dans la page, au format bureau et au format téléphone.

Les alertes affichées sont comparées à celles de la ligne de commande et à un calcul refait ici sans le détecteur du projet.
"""

import base64
import json
import socket
import subprocess
import sys
import urllib.request
from functools import cache

import numpy as np
import pandas as pd
import pytest
from conftest import salve
from fabrique import connexion, pcap

from ids.detecter import MODELE
from ids.donnees import RACINE
from ids.flux import extraire, lire_trames

LABO = RACINE / "labo" / "captures"
CAPTURES = [LABO / c["fichier"] for c in json.loads((LABO / "captures.json").read_text(encoding="utf-8"))] if (LABO / "captures.json").exists() else []
pytestmark = pytest.mark.skipif(not CAPTURES or not (MODELE / "reglage.json").exists(), reason="captures du labo ou modèle absents")


@pytest.fixture(scope="module")
def adresse():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    serveur = subprocess.Popen([sys.executable, "-m", "ids.cli", "servir", "--port", str(port)], cwd=RACINE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8")
    try:
        url = next((ligne.split()[-1] for ligne in serveur.stdout if "http://" in ligne), None)
        assert url, "le serveur s'est arrêté"
        urllib.request.urlopen(url, timeout=5)  # un seul essai : l'adresse ne s'affiche que lorsque la page répond
        yield url + "/"
    finally:
        serveur.terminate()
        serveur.wait()


@pytest.fixture(scope="module")
def navigateur():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        n = p.chromium.launch()
        yield n
        n.close()


@pytest.fixture(params=[(1440, 900), (390, 844)], ids=["bureau", "telephone"])
def page(request, navigateur, adresse):
    p = navigateur.new_page(viewport=dict(zip(("width", "height"), request.param)))
    soucis = []
    p.on("pageerror", lambda e: soucis.append(str(e)))
    p.goto(adresse)
    p.wait_for_selector("#jours button")
    yield p
    assert soucis == []
    assert p.evaluate("document.documentElement.scrollWidth - innerWidth") <= 0, "la page déborde en largeur"
    p.close()


@cache
def ligne_de_commande(capture) -> list[tuple[str, str, int]]:
    r = subprocess.run([sys.executable, "-m", "ids.cli", "detecter", str(capture), "--json"], cwd=RACINE, capture_output=True, encoding="utf-8")
    alertes = json.loads(r.stdout)["alertes"]
    assert r.returncode == (1 if alertes else 0), r.stderr
    return sorted((a["source"], a["cible"], a["flux"]) for a in alertes)


def juger_sans_le_projet(d: pd.DataFrame) -> tuple[np.ndarray, list[tuple[str, str, int]]]:
    """Score, seuil et regroupement refaits ici avec XGBoost seul : flux en alerte, puis alertes groupées."""
    import xgboost as xgb
    fiche = json.loads((MODELE / "reglage.json").read_text(encoding="utf-8"))
    assert fiche.get("etrangete_min") is None, "ce calcul ne connaît pas le deuxième avis"
    X = d[fiche["variables"]].replace([np.inf, -np.inf], 0).to_numpy(np.float32)
    p = xgb.Booster(model_file=MODELE / "arbres.ubj").predict(xgb.DMatrix(X))
    en_alerte = 1 - p[:, 0] >= np.float32(fiche["seuil"])
    groupes = []
    for (source, cible), g in d[en_alerte].groupby(["src", "dst"], observed=True):
        debut = None
        for t in sorted(g.ts):
            if debut is None or t - debut > 60_000_000:
                debut = t
                groupes.append([source, cible, 0])
            groupes[-1][2] += 1
    return en_alerte, sorted(map(tuple, groupes))


@cache
def calcul_independant(capture) -> list[tuple[str, str, int]]:
    with open(capture, "rb") as f:
        return juger_sans_le_projet(pd.DataFrame([x.identite() | x.variables() for x in extraire(lire_trames(f)) if x.paquets > 1]))[1]


@pytest.mark.parametrize("capture", CAPTURES, ids=lambda c: c.stem)
def test_la_page_la_commande_et_le_calcul_refait_donnent_les_memes_alertes(page, capture):
    with page.expect_response("**/api/analyser", timeout=90_000) as reponse:
        page.set_input_files("#fichier", capture)
    alertes = reponse.value.json()["alertes"]
    page.wait_for_selector("#resultat:not([hidden])")
    assert sorted((a["source"], a["cible"], a["flux"]) for a in alertes) == ligne_de_commande(capture) == calcul_independant(capture)
    titre = page.inner_text("#titre-resultat")
    assert capture.name in titre and titre.startswith("Aucune alerte" if not alertes else str(len(alertes)))
    lignes = page.locator("#liste .ligne").all_text_contents()
    assert len(lignes) == min(len(alertes), 100)
    for a, texte in zip(alertes, lignes):
        assert a["famille"] in texte and f"{a['source']} vers {a['cible']}" in texte


ILLISIBLES = {"vide": (b"", "vide"), "tronquee": (pcap(salve(40))[:-5], "tronquée"), "texte": (b"bonjour tout le monde", "pas une capture")}


@pytest.mark.parametrize("cas", ILLISIBLES)
def test_un_fichier_illisible_affiche_une_erreur_jamais_aucune_alerte(page, cas):
    octets, attendu = ILLISIBLES[cas]
    page.set_input_files("#fichier", {"name": f"{cas}.pcap", "mimeType": "application/octet-stream", "buffer": octets})
    page.wait_for_selector("#erreur:not([hidden])")
    message = page.inner_text("#erreur")
    assert f"{cas}.pcap" in message and attendu in message
    assert not page.is_visible("#resultat")
    assert "aucune alerte" not in page.inner_text("body").lower() and "0 alerte" not in page.inner_text("body")


def test_un_fichier_lache_sur_la_page_est_analyse(page):
    octets = base64.b64encode(pcap(salve(40))).decode()
    depot = page.evaluate_handle("""(b64) => {
        const d = new DataTransfer();
        d.items.add(new File([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], "lachee.pcap"));
        return d;
    }""", octets)
    page.dispatch_event("#depot", "drop", {"dataTransfer": depot})
    page.wait_for_selector("#resultat:not([hidden])")
    assert "lachee.pcap" in page.inner_text("#titre-resultat")


def test_un_fichier_trop_gros_n_est_pas_envoye(page):
    envois = []
    page.on("request", lambda r: envois.append(r.url) if r.method == "POST" else None)
    page.evaluate("""() => {
        const f = new File(["x"], "enorme.pcap");
        Object.defineProperty(f, "size", { value: 2 ** 31 });
        document.dispatchEvent(Object.assign(new Event("drop", { cancelable: true }), { dataTransfer: { files: [f] } }));
    }""")
    page.wait_for_selector("#erreur:not([hidden])")
    assert "enorme.pcap" in page.inner_text("#erreur") and "plus de 1 Go" in page.inner_text("#erreur") and envois == []


def test_la_page_dit_quand_elle_ne_montre_pas_toutes_les_alertes(page):
    def trop(route):
        recu = route.fetch()
        route.fulfill(response=recu, json=recu.json() | {"alertes_total": 25_000})
    page.route("**/api/exemples/*", trop)
    page.locator("#exemples button", has_text="Balayage").click()
    page.wait_for_selector("#resultat:not([hidden])")
    assert page.inner_text("#titre-resultat").startswith("25\u202f000 alertes") and "plus sûres" in page.inner_text("#phrase")


BORDS = "s => s.map(e => { const r = e.getBoundingClientRect(); return [r.left, r.right, parseFloat(e.style.left), e.textContent] })"


def test_une_capture_de_plusieurs_jours_garde_une_frise_lisible(page):
    """De neuf jours à 136 ans, la plus longue durée qu'un fichier pcap puisse dire : des dates entières, qui ne se touchent pas."""
    for heure, jours in ((0, 9), (69, 10), (0, 40), (0, 49_710)):  # 69 h : la première date tombe tout près du bord gauche
        debut = heure * 3_600_000_000 + 1_000_000
        octets = pcap(connexion(debut=debut) + connexion(debut=debut + jours * 86_400_000_000))
        page.set_input_files("#fichier", {"name": f"{jours}-jours.pcap", "mimeType": "application/octet-stream", "buffer": octets})
        page.locator("#titre-resultat", has_text=f"{jours}-jours.pcap").wait_for()
        axe, dates = page.locator(".axe").bounding_box(), page.locator(".axe span").evaluate_all(BORDS)
        assert 2 <= len({d[3] for d in dates}) == len(dates) <= 9 and all(len(d[3].split("/")) == 3 for d in dates), dates
        assert axe["x"] <= dates[0][0] and dates[-1][1] <= axe["x"] + axe["width"] + 0.5, (jours, axe, dates)
        assert all(a[1] + 6 < b[0] for a, b in zip(dates, dates[1:])), (jours, dates)
    assert "Du 1er janvier 1970 à 00:00:01 au 7 février 2106 à 00:00:01 (UTC)" in page.inner_text("#phrase")


def test_les_captures_du_labo_disent_ce_qui_est_manque(page):
    entier = lambda n: f"{n:,}".replace(",", "\u202f")
    for bouton in page.locator("#exemples button").all():
        with page.expect_response("**/api/exemples/*", timeout=90_000) as reponse:
            bouton.click()
        r = reponse.value.json()
        page.wait_for_function("(n) => document.querySelector('#titre-resultat').textContent.includes(n)", arg=r["nom"])
        phrase = page.inner_text("#phrase")
        if "labo" not in r:
            assert "attaque" not in phrase
        elif r["labo"]["trouvees"]:
            assert f"{entier(r['labo']['trouvees'])} flux d'attaque signalés sur {entier(r['labo']['attaques'])}" in phrase
        else:
            assert f"{entier(r['labo']['attaques'])} flux d'attaque manqués" in phrase


def test_les_heures_de_la_frise_sont_regulieres_et_ne_se_touchent_pas(page):
    page.locator("#exemples button", has_text="Balayage").click()
    page.locator("#titre-resultat").wait_for(state="visible")
    boites = page.locator(".axe span").evaluate_all(BORDS)
    assert len(boites) >= 2
    assert all(droite + 6 < gauche for (_, droite, *_), (gauche, *_) in zip(boites, boites[1:])), boites
    secondes = [sum(int(x) * 60 ** i for i, x in enumerate(reversed(b[3].split(":")))) for b in boites]
    vitesses = [(b[2] - a[2]) / (t - s) for a, b, s, t in zip(boites, boites[1:], secondes, secondes[1:])]
    assert max(vitesses) - min(vitesses) < 1e-3, "des heures régulières doivent être placées à intervalles réguliers"


REJEU = RACINE / "donnees" / "rejeu_jeudi.parquet"


@cache
def jeudi() -> tuple[int, int, int, int]:
    """Attaques, attaques trouvées, fausses alertes et alertes groupées du jeudi, comptées ici."""
    d = pd.read_parquet(REJEU)
    en_alerte, groupes = juger_sans_le_projet(d)
    attaque = (d.etiquette != "BENIGN").to_numpy()
    return int(attaque.sum()), int((attaque & en_alerte).sum()), int((~attaque & en_alerte).sum()), len(groupes)


@pytest.mark.skipif(not REJEU.exists(), reason="données du rejeu absentes")
def test_le_rejeu_d_une_journee_donne_les_comptes_refaits_ici(page):
    attaques, trouvees, fausses, alertes = jeudi()
    page.locator("#jours button", has_text="Jeudi").click()
    page.locator("#titre-resultat").wait_for(state="visible")
    assert page.locator("#titre-resultat").inner_text() == f"{alertes} alertes dans le rejeu du jeudi"
    assert page.locator(".trait").count() == alertes
    phrase = "".join(c for c in page.locator("#phrase").inner_text() if not c.isspace())
    assert phrase.startswith(f"{trouvees}fluxd'attaquetrouvéssur{attaques},{fausses}flux")

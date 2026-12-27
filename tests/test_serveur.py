"""Le serveur local : mêmes alertes que le calcul direct, et une erreur dite pour tout ce qui ne se lit pas."""

import io
import json
import re

import pytest
from fabrique import connexion, pcap, pcapng
from fastapi.testclient import TestClient

from ids import rejeu, serveur
from ids.detecter import Detecteur


@pytest.fixture
def client(petit_modele, monkeypatch, tmp_path):
    monkeypatch.setattr(serveur, "detecteur", lambda d=Detecteur(petit_modele): d)
    monkeypatch.setattr(serveur, "EXEMPLES", tmp_path)
    return TestClient(serveur.app, base_url="http://127.0.0.1")


def deposer(client, contenu: bytes, nom: str = "essai.pcap"):
    return client.post("/api/analyser", files={"capture": (nom, contenu)})


def test_meme_resultat_que_le_calcul_direct(client, petit_modele, balayage):
    recu = deposer(client, pcapng(balayage), "essai.pcapng").json()
    direct = Detecteur(petit_modele).analyser(io.BytesIO(pcapng(balayage)), "essai.pcapng")
    assert recu | {"secondes": 0} == json.loads(json.dumps(direct)) | {"secondes": 0}
    assert len(recu["alertes"]) == 1


@pytest.mark.parametrize("contenu, message", [
    (b"", "fichier vide"),
    (b"ceci n'est pas une capture", "n'est pas une capture"),
    (pcap(connexion())[:-7], "tronquée après 7 paquets"),
    (pcapng(connexion())[:-7], "tronquée après 7 paquets"),
    (pcap([]), "aucun paquet IP parmi les 0 trames"),
])
def test_une_capture_illisible_est_une_erreur(client, contenu, message):
    r = deposer(client, contenu)
    assert r.status_code == 422 and message in r.json()["erreur"] and "alertes" not in r.json()


def test_capture_trop_grosse(client, monkeypatch):
    monkeypatch.setattr(serveur, "TAILLE_MAX", 100)
    assert deposer(client, pcap(connexion())).status_code == 413


def test_exemple_du_labo(client, balayage, tmp_path):
    (tmp_path / "essai.pcap").write_bytes(pcap(balayage))
    (tmp_path / "secret.pcap").write_bytes(pcap(balayage))
    (tmp_path / "captures.json").write_text(json.dumps([{"fichier": "essai.pcap", "nom": "Essai", "contenu": "un balayage", "attaquant": deposer(client, pcap(balayage)).json()["alertes"][0]["source"]}]), encoding="utf-8")
    r = client.post("/api/exemples/essai.pcap").json()
    assert len(r["alertes"]) == 1 and r["alertes"][0]["juste"]
    assert r["labo"] == {"attaques": 40, "trouvees": 40} and r["juges"] == 60
    assert "labo" not in deposer(client, pcap(balayage)).json()  # un fichier déposé n'a pas de réponse connue
    # Seuls les fichiers de la liste s'ouvrent : ni un autre du dossier, ni un chemin.
    for nom in ("secret.pcap", "..%2f..%2fpyproject.toml", "absent.pcap"):
        assert client.post(f"/api/exemples/{nom}").status_code in (404, 405)
    assert [e["nom"] for e in client.get("/api/modele").json()["exemples"]] == ["Essai"]


def test_rejeu_absent_ou_inconnu(client, monkeypatch, tmp_path):
    monkeypatch.setattr(rejeu, "DOSSIER", tmp_path)
    assert client.post("/api/rejeu/dimanche").status_code == 404
    r = client.post("/api/rejeu/mardi")
    assert r.status_code == 409 and "make donnees" in r.json()["erreur"]


def test_un_autre_nom_d_hote_est_refuse(client):
    assert client.get("/api/modele", headers={"Host": "exemple.test"}).status_code == 400


def test_la_page_ne_charge_rien_de_l_exterieur(client):
    reponse = client.get("/")
    assert reponse.status_code == 200 and "default-src 'self'" in reponse.headers["content-security-policy"]
    for chemin in ("/", "/page.css", "/page.js"):
        texte = client.get(chemin).text
        assert not re.findall(r"(?:src|href|url|import|fetch)\W{1,3}(?:https?:)?//", texte)
    assert not re.findall(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", client.get("/page.js").text)
    assert not re.findall(r"<script(?![^>]*src)|\son\w+=|style=", reponse.text)

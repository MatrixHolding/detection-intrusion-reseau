"""Ce qu'un fichier piégé, un déluge d'adresses inventées ou un autre site ouvert dans le navigateur ne doivent pas pouvoir faire."""

import asyncio
import io
import random
import struct

import pytest
from conftest import salve
from fabrique import SYN, T0, connexion, pcap, pcapng, tcp
from fastapi.testclient import TestClient

import ids.detecter
from ids import cli, flux, serveur
from ids.detecter import Detecteur
from ids.flux import Assembleur, CaptureIllisible, extraire, lire_trames


@pytest.fixture(scope="module")
def detecteur(petit_modele):
    return Detecteur(petit_modele)


@pytest.fixture
def client(detecteur, monkeypatch):
    monkeypatch.setattr(serveur, "detecteur", lambda: detecteur)
    return TestClient(serveur.app, base_url="http://127.0.0.1:8808")


@pytest.fixture
def ecouter(detecteur, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ids.detecter, "Detecteur", lambda: detecteur)

    def lancer(octets: bytes) -> tuple[int, str, str]:
        (tmp_path / "essai.pcap").write_bytes(octets)
        return cli.main(["ecouter", str(tmp_path / "essai.pcap")]), *capsys.readouterr()
    return lancer


# --------------------------------------------------------------------------- un fichier piégé

def bloc(genre: int, corps: bytes) -> bytes:
    n = len(corps) + 12
    return struct.pack("<II", genre, n) + corps + struct.pack("<I", n)


SECTION = bloc(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
INTERFACE = bloc(1, struct.pack("<HHI", 1, 0, 0))


@pytest.mark.parametrize("suite, message", [
    (INTERFACE + bloc(6, b"\0" * 8), "abîmée"),
    (bloc(1, b""), "abîmée"),
    (bloc(1, struct.pack("<HHIHH", 1, 0, 0, 9, 1)), "en-tête"),
    (INTERFACE + bloc(6, struct.pack("<IIIII", 0, 0xFFFFFFFF, 0, 0, 0)), "date impossible"),
], ids=["paquet sans ses champs", "interface sans ses champs", "unité de temps sans valeur", "date après 2106"])
def test_un_pcapng_piege_est_refuse(suite, message):
    with pytest.raises(CaptureIllisible, match=message):
        list(extraire(lire_trames(io.BytesIO(SECTION + suite))))


def test_un_pcapng_qui_declare_des_interfaces_sans_fin_est_refuse(monkeypatch):
    monkeypatch.setattr(flux, "INTERFACES_MAX", 10)
    with pytest.raises(CaptureIllisible, match="abîmée"):
        list(lire_trames(io.BytesIO(SECTION + INTERFACE * 12)))


@pytest.mark.parametrize("o", "<>", ids=["petit boutiste", "gros boutiste"])
def test_un_paquet_range_dans_l_ancien_bloc_pcapng_est_lu(o):
    """Wireshark le montre encore : sauté sans un mot, il cacherait une attaque derrière « aucune alerte »."""
    def bloc(genre, corps):
        return struct.pack(o + "II", genre, len(corps) + 12) + corps + struct.pack(o + "I", len(corps) + 12)
    octets = bloc(0x0A0D0D0A, struct.pack(o + "IHHq", 0x1A2B3C4D, 1, 0, -1)) + bloc(1, struct.pack(o + "HHI", 1, 0, 0))
    for ts, t in connexion():  # interface 0, sept paquets perdus avant celui-ci
        octets += bloc(2, struct.pack(o + "HHIIII", 0, 7, ts >> 32, ts & 0xFFFFFFFF, len(t), len(t)) + t + b"\0" * (-len(t) % 4))
    assert list(lire_trames(io.BytesIO(octets))) == [(ts, 1, t) for ts, t in connexion()]


def test_des_captures_abimees_au_hasard_sont_jugees_ou_refusees(detecteur):
    """Tirage fixe de 2 000 captures dont un à quatre octets ont changé : un verdict ou un refus, jamais une panne."""
    alea, sains, refus = random.Random(0), [pcap(connexion()), pcapng(connexion())], 0
    for _ in range(2000):
        t = bytearray(alea.choice(sains))
        for _ in range(alea.randint(1, 4)):
            t[alea.randrange(len(t))] = alea.choice((0, 1, 0x7F, 0x80, 0xFF, alea.randrange(256)))
        try:
            assert detecteur.analyser(io.BytesIO(bytes(t)))["flux"] >= 1
        except CaptureIllisible:
            refus += 1
    assert 0 < refus < 2000


def test_un_nom_de_fichier_ne_pilote_pas_le_terminal(detecteur, client):
    assert detecteur.analyser(io.BytesIO(pcap(connexion())), "a\x1b[2J\n\u202eb é.pcap")["nom"] == "a?[2J??b é.pcap"
    assert client.post("/api/analyser", files={"capture": ("/", pcap(connexion()))}).json()["nom"] == "capture"


# --------------------------------------------------------------------------- un déluge

def test_trop_de_flux_est_un_refus_jamais_une_analyse_a_moitie(detecteur, balayage, monkeypatch):
    monkeypatch.setattr(ids.detecter, "FLUX_MAX", 60)
    assert detecteur.analyser(io.BytesIO(pcap(balayage)))["flux"] == 60
    monkeypatch.setattr(ids.detecter, "FLUX_MAX", 59)
    with pytest.raises(CaptureIllisible, match="plus de 59.*ids ecouter"):
        detecteur.analyser(io.BytesIO(pcap(balayage)))


def test_un_deluge_d_alertes_garde_les_plus_sures_et_dit_leur_nombre(detecteur, monkeypatch):
    octets = pcap(sorted(t for k in range(8) for t in salve(3, T0 + k * 1000, f"10.9.9.{k + 1}", 30 + 50 * k)))
    toutes = detecteur.analyser(io.BytesIO(octets))
    scores = [a["score"] for a in toutes["alertes"]]
    assert toutes["alertes_total"] == len(scores) == 8 and scores == sorted(scores, reverse=True)
    monkeypatch.setattr(ids.detecter, "ALERTES_MAX", 3)
    peu = detecteur.analyser(io.BytesIO(octets))
    assert peu["alertes"] == toutes["alertes"][:3]
    assert (peu["alertes_total"], peu["flux_en_alerte"]) == (8, toutes["flux_en_alerte"])


def test_l_ecoute_borne_les_flux_qu_elle_garde(ecouter, monkeypatch):
    """Mille adresses inventées pendant un balayage : le nombre de flux gardés ne dépasse pas la limite et le balayage reste vu."""
    gardes, ajouter = [], Assembleur.ajouter

    def compter(self, p):
        fini = ajouter(self, p)
        gardes.append(len(self.ouverts))
        return fini
    monkeypatch.setattr(Assembleur, "ajouter", compter)
    octets = pcap(sorted(salve(40) + [(T0 + k * 100, tcp(f"11.0.{k // 250}.{k % 250 + 1}", 1, "10.0.0.2", 80, SYN)) for k in range(1000)]))
    code, sortie, erreurs = ecouter(octets)
    assert (code, sortie.count("Balayage"), max(gardes)) == (1, 1, 1040) and "trop de flux" not in erreurs
    gardes.clear()
    monkeypatch.setattr(cli, "OUVERTS_MAX", 100)
    monkeypatch.setattr(cli, "FINIS_MAX", 50)
    code, sortie, erreurs = ecouter(octets)
    assert (code, sortie.count("Balayage"), max(gardes)) == (1, 1, 101) and erreurs.count("trop de flux") == 1


@pytest.mark.parametrize("octets, raison", [
    (pcap(connexion(), lien=147), "type de lien 147"), (pcapng(connexion()) + bloc(6, b""), "abîmée après 8 paquets"), (pcap(connexion())[:-5], "tronquée après 7 paquets"), (pcap([]), "aucune trame"),
], ids=["type de lien inconnu", "bloc piégé après du trafic normal", "dernier paquet coupé", "aucun paquet"])
def test_une_ecoute_arretee_avant_la_fin_ne_dit_pas_rien_a_signaler(ecouter, octets, raison):
    code, _, erreurs = ecouter(octets)
    assert code == 3 and raison in erreurs


def test_l_ecoute_ne_se_tait_pas_quand_l_horloge_recule(ecouter, monkeypatch):
    """Une remise à l'heure recule d'une heure : le balayage qui suit est affiché dans la minute, et le suivant aussi."""
    affiches = []

    def trames(_):
        yield T0 + 3_600_000_000, 1, tcp("10.0.0.7", 1, "10.0.0.2", 80, SYN)
        for debut in (T0, T0 + 90_000_000):
            yield from ((ts, 1, t) for ts, t in salve(40, debut))
            yield debut + 30_000_000, 1, tcp("10.0.0.7", 2, "10.0.0.2", 80, SYN)
            affiches.append(cles.count(("10.9.9.9", "10.0.0.2")))
    cles, lignes = [], cli._lignes
    monkeypatch.setattr(cli, "_lignes", lambda a: cles.append((a["source"], a["cible"])) or lignes(a))
    monkeypatch.setattr(cli, "lire_trames", trames)
    assert ecouter(b"")[0] == 1 and affiches == [1, 2]


# --------------------------------------------------------------------------- un autre site ouvert dans le navigateur

@pytest.mark.parametrize("origine", ["https://site.example", "http://127.0.0.1:3000", "http://127.0.0.1:8808.site.example", "null"])
def test_un_autre_site_ne_lance_aucune_analyse(client, monkeypatch, origine):
    monkeypatch.setattr(serveur, "detecteur", lambda: pytest.fail("l'analyse a été lancée"))
    for chemin in ("/api/analyser", "/api/exemples/balayage.pcap", "/api/rejeu/mardi"):
        r = client.post(chemin, headers={"Origin": origine}, files={"capture": ("essai.pcap", pcap(connexion()))})
        assert r.status_code == 403 and "autre site" in r.json()["erreur"]


@pytest.mark.parametrize("adresse", ["http://127.0.0.1:8808", "http://localhost:8808"])
def test_la_page_elle_meme_lance_ses_analyses(client, adresse):
    page = TestClient(serveur.app, base_url=adresse)
    assert page.post("/api/analyser", headers={"Origin": adresse}, files={"capture": ("essai.pcap", pcap(connexion()))}).status_code == 200


@pytest.mark.parametrize("entete, valeur, code", [("content-length", str(1 << 31), 413), ("transfer-encoding", "chunked", 411), ("origin", "https://site.example", 403)])
def test_un_envoi_refuse_n_est_pas_lu(entete, valeur, code):
    """Le corps n'est jamais demandé : un envoi de plusieurs Go ne remplit ni la mémoire ni le disque."""
    async def corps():
        pytest.fail("le corps a été lu")

    async def repondre(message):
        reponses.append(message)
    reponses = []
    demande = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/api/analyser", "raw_path": b"/api/analyser",
               "query_string": b"", "root_path": "", "server": ("127.0.0.1", 8808), "client": ("127.0.0.1", 50000), "headers": [(b"host", b"127.0.0.1:8808"), (entete.encode(), valeur.encode())]}
    asyncio.run(serveur.app(demande, corps, repondre))
    assert reponses[0]["status"] == code


def test_chaque_reponse_porte_les_en_tetes_de_protection(client):
    regle = serveur.EN_TETES["Content-Security-Policy"]
    assert "unsafe" not in regle and all(r in regle for r in ("default-src 'self'", "base-uri 'none'", "form-action 'none'", "frame-ancestors 'none'"))
    for r in (client.get("/"), client.get("/page.js"), client.get("/api/modele"), client.get("/absent"), client.post("/api/analyser"), client.post("/api/analyser", headers={"Origin": "null"})):
        assert {n: r.headers.get(n) for n in serveur.EN_TETES} == serveur.EN_TETES, r.status_code

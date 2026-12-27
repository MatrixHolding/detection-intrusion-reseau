"""La ligne de commande : codes de sortie, sortie JSON et écoute en direct."""

import json
import socket

import pytest
from conftest import salve
from fabrique import T0, connexion, pcap

import ids.detecter
from ids.cli import main
from ids.detecter import Detecteur


@pytest.fixture(autouse=True)
def modele(petit_modele, monkeypatch):
    monkeypatch.setattr(ids.detecter, "Detecteur", lambda: Detecteur(petit_modele))


@pytest.fixture
def fichier(tmp_path):
    def ecrire(contenu: bytes) -> str:
        (tmp_path / "essai.pcap").write_bytes(contenu)
        return str(tmp_path / "essai.pcap")
    return ecrire


def test_codes_de_sortie(fichier, balayage, capsys):
    assert main(["detecter", fichier(pcap(connexion()))]) == 0
    assert main(["detecter", fichier(pcap(balayage))]) == 1
    assert "Balayage" in capsys.readouterr().out
    for contenu in (b"", b"pas une capture", pcap(balayage)[:-5]):
        assert main(["detecter", fichier(contenu)]) == 3
        sortie = capsys.readouterr()
        assert "capture illisible" in sortie.err and "0 alerte" not in sortie.out + sortie.err
    assert main(["detecter", "/chemin/absent.pcap"]) == 3
    with socket.create_server(("127.0.0.1", 0)) as pris:
        assert main(["servir", "--port", str(pris.getsockname()[1])]) == 1
    assert "déjà pris" in capsys.readouterr().err


def test_la_sortie_se_lit_en_francais(fichier, balayage, capsys):
    main(["detecter", fichier(pcap(balayage))])
    premiere, _, alerte, ports, raison, *_ = capsys.readouterr().out.splitlines()
    assert premiere.endswith(" en alerte, 1 alerte à lire") and " s, " in premiere and "." not in premiere.removeprefix("essai.pcap")
    assert " vers " in alerte and "score 0," in alerte or "score 1,0" in alerte
    assert ports.strip().startswith("ports ") and " autre" in ports and " : " in raison
    main(["detecter", fichier(pcap(connexion()))])
    assert capsys.readouterr().out.strip().endswith("0 en alerte, 0 alerte à lire")


def test_les_libelles_gardent_leurs_sigles():
    from ids.variables import LIBELLES, en_phrase
    assert en_phrase("Durée totale de la connexion TCP") == "durée totale de la connexion TCP"
    assert not [l for l, _ in LIBELLES.values() if l[:2].isupper()], "un libellé qui commence par un sigle le perdrait"


def test_json_egal_au_calcul_direct(fichier, balayage, capsys, petit_modele, tmp_path):
    main(["detecter", fichier(pcap(balayage)), "--json"])
    lu, direct = json.loads(capsys.readouterr().out), Detecteur(petit_modele).analyser(tmp_path / "essai.pcap")
    assert lu | {"secondes": 0} == json.loads(json.dumps(direct)) | {"secondes": 0}


def test_ecoute_en_direct(fichier, capsys):
    """Trois salves d'une même source : la deuxième tombe dans la minute de la première, elle n'est pas répétée."""
    trames = salve(6, T0) + salve(6, T0 + 20_000_000) + salve(6, T0 + 90_000_000) + connexion(debut=T0 + 100_000_000)
    assert main(["ecouter", fichier(pcap(trames))]) == 1
    sortie = capsys.readouterr()
    assert sortie.out.count("Balayage") == 2 and "2 alertes" in sortie.err


def test_ecoute_coupee_juge_ce_qui_est_lu(fichier, capsys):
    """Ctrl-C côté tcpdump coupe le dernier paquet : ce qui précède est jugé."""
    assert main(["ecouter", fichier(pcap(salve(6))[:-5])]) == 1
    assert "Balayage" in capsys.readouterr().out
    assert main(["ecouter", fichier(b"rien")]) == 3

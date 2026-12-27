"""Générateur d'essais du labo : trois comportements d'attaque, à faible dose, pour éprouver la détection.

La cible n'est pas un paramètre : c'est la machine « victime » du labo. Si ce nom désigne une adresse
hors du réseau fermé, le programme s'arrête sans envoyer un paquet.
"""

import ipaddress
import os
import socket
import subprocess
import sys
import time

LABO = ipaddress.ip_network("10.88.0.0/24")


def verifier(adresse: str) -> str:
    if ipaddress.ip_address(adresse) not in LABO:
        sys.exit(f"refus : {adresse} n'est pas dans le labo {LABO}")
    return adresse


def balayage(ip: str) -> str:
    for port in range(1, 1001):
        with socket.socket() as s:
            s.settimeout(0.3)
            s.connect_ex((ip, port))
        time.sleep(0.01)
    return "1000 ports essayés"


def mots_de_passe(ip: str) -> str:
    """Trois mots de passe inventés par connexion ; le compte du labo en a un tiré au hasard."""
    os.makedirs("/tmp/a", exist_ok=True)
    with open("/tmp/a/reponse", "w") as f:
        f.write("#!/bin/sh\necho faux-$$\n")
    os.chmod("/tmp/a/reponse", 0o700)
    env = os.environ | {"SSH_ASKPASS": "/tmp/a/reponse", "SSH_ASKPASS_REQUIRE": "force"}
    options = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "PubkeyAuthentication=no", "-o", "NumberOfPasswordPrompts=3"]
    for _ in range(10):
        lot = [subprocess.Popen(["ssh", *options, f"etudiant@{ip}", "true"], env=env, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(4)]
        if any(p.wait() == 0 for p in lot):
            sys.exit("un mot de passe inventé a été accepté : labo mal construit")
    return "40 connexions, 120 mots de passe faux"


def http_lent(ip: str, pause: int, lignes: int) -> str:
    """Quarante demandes jamais terminées, une ligne d'en-tête à la fois ; le site continue de répondre au client normal."""
    ouvertes = [socket.create_connection((ip, 80)) for _ in range(40)]
    for s in ouvertes:
        s.sendall(b"GET / HTTP/1.1\r\nHost: victime\r\n")
    for k in range(lignes):
        time.sleep(pause)
        for s in ouvertes:
            s.sendall(b"X-Suite: %d\r\n" % k)
    for s in ouvertes:
        s.close()
    return f"40 demandes HTTP laissées ouvertes {pause * lignes} s"


ESSAIS = {"balayage": balayage, "mots-de-passe": mots_de_passe,
          "http-lent-8s": lambda ip: http_lent(ip, 8, 5), "http-lent-15s": lambda ip: http_lent(ip, 15, 8)}

if __name__ == "__main__":
    print(f"essais : {ESSAIS[sys.argv[1]](verifier(socket.gethostbyname('victime')))}")

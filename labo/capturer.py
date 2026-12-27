"""Construit le labo, joue les scénarios, écrit une capture par scénario, puis arrête le labo.

    python labo/capturer.py                     tous les scénarios
    python labo/capturer.py mots-de-passe       ceux-là seulement

Un essai ne compte que si la victime l'a vu : le nombre de mots de passe refusés se lit dans son journal.
Chaque paquet est coupé à 128 octets : l'outil ne lit que les en-têtes, et les fichiers restent petits.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ICI = Path(__file__).parent
COMPOSE = ["docker", "compose", "-f", str(ICI / "compose.yml")]
# nom : (titre, contenu, début de l'essai en s, durée du trafic normal en s, mots de passe refusés attendus)
SCENARIOS = {
    "normal": ("Trafic normal", "pages, SSH et copies de fichiers", None, 60, 0),
    "balayage": ("Balayage", "1 000 ports essayés", 12, 60, 0),
    "mots-de-passe": ("Mots de passe SSH", "120 essais faux", 5, 100, 120),
    "http-lent-8s": ("HTTP lent, 8 s", "40 demandes jamais finies, une ligne toutes les 8 s", 5, 60, 0),
    "http-lent-15s": ("HTTP lent, 15 s", "40 demandes jamais finies, une ligne toutes les 15 s", 5, 135, 0),
}
ATTAQUANT = "10.88.0.66"  # vérité du labo : tout flux de cette machine est un essai


def compose(*suite: str, **options) -> subprocess.CompletedProcess:
    return subprocess.run([*COMPOSE, *suite], check=True, **options)


def refus() -> int:
    """Mots de passe refusés, d'après le journal de la victime."""
    return compose("logs", "--no-color", "victime", capture_output=True, encoding="utf-8").stdout.count("Failed password")


def jouer(nom: str) -> None:
    _, _, debut, duree, attendus = SCENARIOS[nom]
    avant = refus()
    compose("exec", "-d", "victime", "tcpdump", "-i", "eth0", "-s", "128", "-U", "-w", f"/captures/{nom}.pcap")
    time.sleep(1.5)
    client = subprocess.Popen([*COMPOSE, "exec", "-T", "client", "python", "/labo/client.py", str(duree)])
    if debut:
        time.sleep(debut)
        compose("exec", "-T", "essais", "python", "/labo/essais.py", nom)
    if client.wait():
        sys.exit(f"{nom} : le client normal a échoué, la capture ne vaut rien")
    time.sleep(1.5)
    compose("exec", "-T", "victime", "pkill", "-INT", "tcpdump")
    time.sleep(0.5)
    if (vus := refus() - avant) != attendus:
        sys.exit(f"{nom} : {vus} mots de passe refusés au journal de la victime, {attendus} attendus")
    print(f"{nom} : {vus} mots de passe refusés au journal de la victime", flush=True)


if __name__ == "__main__":
    compose("up", "-d", "--build", "--quiet-pull")
    try:
        for machine in ("victime", "client", "essais"):
            compose("exec", "-T", machine, "ethtool", "-K", "eth0", "tso", "off", "gso", "off", "gro", "off", stdout=subprocess.DEVNULL)
        for nom in sys.argv[1:] or SCENARIOS:
            jouer(nom)
    finally:
        compose("down", "--volumes")
    liste = [{"fichier": f"{n}.pcap", "nom": t, "contenu": c, "attaquant": ATTAQUANT if d else None} for n, (t, c, d, *_) in SCENARIOS.items()]
    (ICI / "captures" / "captures.json").write_text(json.dumps(liste, ensure_ascii=False, indent=1), encoding="utf-8")

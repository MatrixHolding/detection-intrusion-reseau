"""Ce que montre l'application, copié pour le rapport : la page dans un navigateur sans fenêtre, et la commande.

    python uat/captures.py      code 0 bon, 3 données du rejeu absentes

Écrit dans rapport/figures/ : page-rejeu.png (ordinateur), page-telephone.png et commande.txt.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
FIGURES = RACINE / "rapport" / "figures"


def port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ouvrir(navigateur, url: str, largeur: int, hauteur: int, groupe: str, bouton: str):
    page = navigateur.new_page(viewport={"width": largeur, "height": hauteur}, device_scale_factor=2)
    page.goto(url)
    page.locator(f"{groupe} button", has_text=bouton).click()
    page.locator("#titre-resultat").wait_for(state="visible", timeout=60_000)
    page.locator("#frise .trait").first.wait_for(state="attached")
    page.mouse.move(0, 0)
    page.wait_for_timeout(500)
    return page


def main() -> int:
    if not (RACINE / "donnees" / "rejeu_jeudi.parquet").exists():
        print("mesure impossible : donnees/rejeu_jeudi.parquet absent, lancer make donnees")
        return 3
    from playwright.sync_api import sync_playwright
    port = port_libre()
    serveur = subprocess.Popen([sys.executable, "-m", "ids.cli", "servir", "--port", str(port)], cwd=RACINE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/"
    try:
        for _ in range(200):
            try:
                urllib.request.urlopen(url + "api/modele", timeout=1)
                break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as p:
            n = p.chromium.launch()
            bureau = ouvrir(n, url, 1240, 1180, "#jours", "Jeudi")
            bureau.screenshot(path=FIGURES / "page-rejeu.png")
            telephone = ouvrir(n, url, 390, 1180, "#exemples", "Balayage")
            haut = telephone.locator("#resultat").bounding_box()["y"]
            telephone.evaluate("y => scrollTo(0, y - 12)", haut)
            telephone.wait_for_timeout(200)
            telephone.screenshot(path=FIGURES / "page-telephone.png")
            n.close()
    finally:
        serveur.terminate()
        serveur.wait()
    capture = "labo/captures/balayage.pcap"
    r = subprocess.run([sys.executable, "-m", "ids.cli", "detecter", capture], cwd=RACINE, capture_output=True, encoding="utf-8")
    if r.returncode != 1:  # une capture de balayage doit donner des alertes
        print(f"la commande a rendu le code {r.returncode} : {r.stderr}")
        return 1
    (FIGURES / "commande.txt").write_text(f"$ ids detecter {capture}\n{r.stdout}", encoding="utf-8")
    print("page-rejeu.png, page-telephone.png et commande.txt écrits")
    return 0


if __name__ == "__main__":
    sys.exit(main())

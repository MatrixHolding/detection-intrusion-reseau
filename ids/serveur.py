"""La page locale : on dépose une capture, on lit les alertes. Écoute sur 127.0.0.1 seulement."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ids.detecter import Detecteur
from ids.donnees import RACINE
from ids.flux import CaptureIllisible
from ids.rejeu import JOURS, RejeuAbsent, rejouer

EXEMPLES = RACINE / "labo" / "captures"
PAGE = RACINE / "web"
FICHE_MODELE = RACINE / "resultats" / "page.json"
TAILLE_MAX = 1 << 30
ENVELOPPE = 1 << 16  # ce que le navigateur ajoute autour du fichier
TROP_GROS = "capture de plus de 1 Go : passer par « ids detecter »"
EN_TETES = {
    "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
}

app = FastAPI(title="Détection d'intrusion réseau", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
detecteur = cache(Detecteur)


@app.exception_handler(CaptureIllisible)
def capture_illisible(_: Request, e: CaptureIllisible) -> JSONResponse:
    """Une capture illisible est une erreur affichée, jamais un résultat « aucune alerte »."""
    return JSONResponse({"erreur": str(e)}, status_code=422)


@app.exception_handler(HTTPException)
def erreur_http(_: Request, e: HTTPException) -> JSONResponse:
    return JSONResponse({"erreur": e.detail}, status_code=e.status_code)


def _refus(requete: Request) -> JSONResponse | None:
    """Ce qui est refusé avant d'être lu : une demande lancée par un autre site ouvert dans le navigateur, un envoi trop gros."""
    e = requete.headers
    ici = f"http://{e.get('host')}"
    if e.get("origin", ici) != ici:  # le navigateur dit toujours de quel site vient un envoi
        return JSONResponse({"erreur": "demande venue d'un autre site"}, 403)
    if "transfer-encoding" in e:
        return JSONResponse({"erreur": "envoi sans taille annoncée"}, 411)
    if int(e.get("content-length", 0)) > TAILLE_MAX + ENVELOPPE:
        return JSONResponse({"erreur": TROP_GROS}, 413)
    return None


@app.middleware("http")
async def entetes(requete: Request, suite):
    reponse = _refus(requete) or await suite(requete)
    reponse.headers.update(EN_TETES)
    return reponse


@app.get("/api/modele")
def modele() -> dict:
    """Ce que la page dit du modèle : tout vient des fichiers de résultats, rien n'est tapé dans la page."""
    mesures = json.loads(FICHE_MODELE.read_text(encoding="utf-8")) if FICHE_MODELE.exists() else {}
    return mesures | {"exemples": _exemples(), "jours": [{"jour": j, "contenu": c} for j, c in JOURS.items()], "taille_max": TAILLE_MAX}


def _exemples() -> list[dict]:
    liste = EXEMPLES / "captures.json"
    return json.loads(liste.read_text(encoding="utf-8")) if liste.exists() else []


@app.post("/api/analyser")
def analyser(capture: UploadFile) -> dict:
    if (capture.size or 0) > TAILLE_MAX:
        raise HTTPException(413, TROP_GROS)
    return detecteur().analyser(capture.file, Path(capture.filename or "").name or "capture")


@app.post("/api/exemples/{nom}")
def exemple(nom: str) -> dict:
    fiche = next((e for e in _exemples() if e["fichier"] == nom), None)
    if fiche is None:
        raise HTTPException(404, "exemple inconnu")
    return detecteur().analyser(EXEMPLES / nom, attaquant=fiche.get("attaquant"))


@app.post("/api/rejeu/{jour}")
def rejeu(jour: str) -> dict:
    if jour not in JOURS:
        raise HTTPException(404, "jour inconnu")
    try:
        return rejouer(detecteur(), jour)
    except RejeuAbsent as e:
        raise HTTPException(409, str(e)) from e


app.mount("/", StaticFiles(directory=PAGE, html=True))

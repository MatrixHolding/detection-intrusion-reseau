"""La ligne de commande.

    ids detecter capture.pcap [--json]                 codes : 0 rien à signaler, 1 alertes, 3 capture illisible
    ids servir [--port 8808]                           la page, sur cette machine seulement
    sudo tcpdump -i en0 -U -w - | ids ecouter          écoute en direct ; seul tcpdump a besoin des droits
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

from ids.flux import DELAI_FLUX, Assembleur, CaptureIllisible, decoder, lire_trames
from ids.variables import en_phrase

PERIODE = 5_000_000  # en direct, les flux finis sont jugés toutes les 5 s de capture
MINUTE = 60_000_000
OUVERTS_MAX = 500_000  # en direct, flux suivis à la fois : des adresses inventées en masse rempliraient la mémoire
FINIS_MAX = 50_000  # en direct, flux finis gardés avant d'être jugés


def _heure(us: int) -> str:
    return datetime.fromtimestamp(us / 1e6, UTC).strftime("%H:%M:%S")


def _nombre(x: float) -> str:
    """À la française : « 1 067 », « 0,999892 »."""
    return f"{x:,}".replace(",", " ").replace(".", ",")


def _compte(n: int, nom: str) -> str:
    return f"{_nombre(n)} {nom}" + ("s" if n > 1 and not nom.endswith("x") else "")


def _lignes(a: dict) -> str:
    ports, reste = ", ".join(map(str, a["ports"][:4])), a["nombre_ports"] - 4
    raisons = [f"{en_phrase(r['variable'])} : {r['valeur']}" + (f" (d'habitude {r['habituel']})" if r["habituel"] else "") for r in a["raisons"]]
    return "\n          ".join([
        f"{_heure(a['debut'])}  {a['famille']}, {a['source']} vers {a['cible']}, {_compte(a['flux'], 'flux')}, score {_nombre(a['score'])}",
        f"port{'s' if a['nombre_ports'] > 1 else ''} {ports}" + (f" et {_compte(reste, 'autre')}" if reste > 0 else ""), *raisons])


def detecter(args) -> int:
    from ids.detecter import Detecteur

    try:
        r = Detecteur().analyser(Path(args.capture))
    except (CaptureIllisible, OSError) as e:
        print(f"capture illisible : {e}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(r, ensure_ascii=False))
    else:
        seuls = f" ({r['un_paquet']} d'un seul paquet, non jugés)" if r["un_paquet"] else ""
        print(f"{r['nom']} : {_compte(r['trames'], 'trame')}, {_compte(r['flux'], 'flux')}{seuls} en {_nombre(r['secondes'])} s, "
              f"{_nombre(r['flux_en_alerte'])} en alerte, {_compte(r['alertes_total'], 'alerte')} à lire"
              + (f", voici les {_nombre(len(r['alertes']))} plus sûres" if r["alertes_total"] > len(r["alertes"]) else ""))
        for a in r["alertes"]:
            print("\n" + _lignes(a))
    return 1 if r["alertes"] else 0


def ecouter(args) -> int:
    from ids.detecter import Detecteur

    detecteur, assembleur, finis = Detecteur(), Assembleur(), []
    dernier, vus, total, sature, coupure = None, {}, 0, False, None

    def juger() -> None:
        """Une alerte est affichée une fois par source, cible et fenêtre de 60 s ; la suite n'est que comptée."""
        nonlocal total
        r = detecteur.analyser_flux(finis)
        for a in sorted(r["alertes"], key=lambda a: a["debut"]):
            cle = (a["source"], a["cible"])
            if a["debut"] - vus.get(cle, -10**18) > MINUTE:
                vus[cle] = a["debut"]
                total += 1
                print(_lignes(a), flush=True)
        if reste := r["alertes_total"] - len(r["alertes"]):
            print(f"trop d'alertes à la fois : {_nombre(reste)} moins sûres ne sont pas affichées", file=sys.stderr, flush=True)
        finis.clear()
        for cle in [c for c, debut in vus.items() if abs(dernier - debut) > DELAI_FLUX + MINUTE]:  # plus aucun flux à venir n'est aussi ancien
            del vus[cle]

    print("écoute en cours, Ctrl-C pour arrêter", file=sys.stderr, flush=True)
    try:
        for ts, lien, octets in lire_trames(args.entree):
            paquet = decoder(ts, lien, octets)
            dernier = ts if dernier is None else dernier
            if paquet is not None and (fini := assembleur.ajouter(paquet)) is not None:
                finis.append(fini)
            if len(assembleur.ouverts) > OUVERTS_MAX:
                if not sature:
                    print("trop de flux à la fois : les plus anciens sont jugés avant leur fin", file=sys.stderr, flush=True)
                sature = True
                finis += assembleur.alleger(OUVERTS_MAX // 10 + 1)
            if abs(ts - dernier) >= PERIODE or len(finis) >= FINIS_MAX:  # abs : une horloge remise à l'heure ne fait pas taire l'écoute
                dernier = ts
                finis += assembleur.expirer(ts)
                juger()
    except KeyboardInterrupt:
        pass
    except CaptureIllisible as e:
        coupure = e
    if dernier is None:  # rien n'a jamais été lu : ce n'est pas « rien à signaler »
        print(f"capture illisible : {coupure or 'aucune trame reçue'}", file=sys.stderr, flush=True)
        return 3
    finis += assembleur.vider()
    juger()
    if coupure:  # la suite n'a pas été lue : ce n'est pas « rien à signaler »
        print(f"écoute arrêtée avant la fin : {coupure}", file=sys.stderr)
    print(_compte(total, "alerte"), file=sys.stderr)
    return 1 if total else 3 if coupure else 0


def servir(args) -> int:
    try:
        socket.create_server(("127.0.0.1", args.port)).close()
    except OSError:
        print(f"Le port {args.port} est déjà pris. L'application tourne peut-être déjà : http://127.0.0.1:{args.port}\nSinon, en choisir un autre : ids servir --port {args.port + 1}", file=sys.stderr)
        return 1
    print("Démarrage. La première fois, compter jusqu'à une minute.", flush=True)
    import uvicorn

    class Serveur(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            print(f"La page est prête : http://127.0.0.1:{args.port}", flush=True)

    serveur = Serveur(uvicorn.Config("ids.serveur:app", host="127.0.0.1", port=args.port, log_level="warning", server_header=False))
    try:
        serveur.run()
    except KeyboardInterrupt:
        pass
    return 0 if serveur.started else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ids", description="Détection d'intrusion réseau par apprentissage automatique")
    sous = p.add_subparsers(required=True)
    d = sous.add_parser("detecter", help="analyser un fichier pcap ou pcapng")
    d.add_argument("capture")
    d.add_argument("--json", action="store_true")
    d.set_defaults(action=detecter)
    e = sous.add_parser("ecouter", help="analyser ce que tcpdump envoie sur l'entrée standard")
    e.add_argument("entree", nargs="?", type=argparse.FileType("rb"), default=sys.stdin.buffer)
    e.set_defaults(action=ecouter)
    s = sous.add_parser("servir", help="ouvrir la page sur cette machine")
    s.add_argument("--port", type=int, default=8808)
    s.set_defaults(action=servir)
    for sortie in (sys.stdout, sys.stderr):
        sortie.reconfigure(encoding="utf-8")  # sous Windows, une sortie redirigée perdrait les accents
    args = p.parse_args(argv)
    return args.action(args)


if __name__ == "__main__":
    sys.exit(main())

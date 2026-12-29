"""De la capture réseau aux flux bidirectionnels.

Réécriture en Python des règles du CICFlowMeter corrigé (Engelen et al., 2021), celui qui a
produit le jeu d'entraînement : un modèle ne peut juger que des variables calculées comme
celles qu'il a apprises. `tests/test_parite.py` compare les deux, flux par flux.

Le jeu publié sort d'une version antérieure au code public actuel. Quatre règles y diffèrent ;
elles sont reproduites telles quelles, parce que le modèle a appris sur ces valeurs :
  - « Bwd Init Win Bytes » est la DERNIÈRE fenêtre annoncée au retour, pas la première ;
  - « Fwd Act Data Pkts » ne compte pas le premier paquet du flux ;
  - les « sous-flux » divisent par le nombre de paquets, et toutes ces moyennes sont entières ;
  - « Total TCP Flow Time » reste à 0 hors TCP.

Les durées sont en microsecondes, comme dans le jeu. Les cumuls sont des entiers exacts.
"""

from __future__ import annotations

import socket
import struct
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import BinaryIO, NamedTuple

DELAI_FLUX = 120_000_000
DELAI_ACTIVITE = 5_000_000
DATE_MAX = 1_000_000 << 32  # en 2106, la dernière date qu'un pcap sait écrire
TCP, UDP, ICMP, SCTP, IGMP, ICMP6 = 6, 17, 1, 132, 2, 58
FIN, SYN, RST, PSH, ACK, URG, ECE, CWR = 1, 2, 4, 8, 16, 32, 64, 128


class CaptureIllisible(ValueError):
    """Le fichier n'est pas une capture, il est abîmé, ou il est trop gros. Jamais confondu avec « aucune alerte »."""


class Paquet(NamedTuple):
    ts: int
    src: bytes
    dst: bytes
    sport: int
    dport: int
    proto: int
    utile: int
    entete: int
    drapeaux: int
    fenetre: int
    icmp_type: int
    icmp_code: int


# --------------------------------------------------------------------------- lecture des fichiers

def _lire(f: BinaryIO, n: int, lus: int) -> bytes:
    corps = f.read(n)
    if len(corps) != n:
        raise CaptureIllisible(f"capture tronquée après {lus} paquets")
    return corps


def lire_trames(f: BinaryIO) -> Iterator[tuple[int, int, bytes]]:
    """Rend (horodatage en µs, type de lien, octets) pour chaque trame d'un fichier pcap ou pcapng."""
    magie = f.read(4)
    if not magie:
        raise CaptureIllisible("fichier vide")
    if magie == b"\x0a\x0d\x0d\x0a":
        yield from _lire_pcapng(f)
        return
    formats = {b"\xd4\xc3\xb2\xa1": ("<", 1), b"\xa1\xb2\xc3\xd4": (">", 1),
               b"\x4d\x3c\xb2\xa1": ("<", 1000), b"\xa1\xb2\x3c\x4d": (">", 1000)}
    if magie not in formats:
        raise CaptureIllisible("ce fichier n'est pas une capture réseau (pcap ou pcapng)")
    boutisme, diviseur = formats[magie]
    lien = struct.unpack(boutisme + "HHiIII", _lire(f, 20, 0))[5] & 0xFFFF
    entete, lus = struct.Struct(boutisme + "IIII"), 0
    while tete := f.read(16):
        if len(tete) != 16:
            raise CaptureIllisible(f"capture tronquée après {lus} paquets")
        s, frac, prise, _ = entete.unpack(tete)
        if prise > 1 << 24:
            raise CaptureIllisible(f"capture abîmée après {lus} paquets")
        yield s * 1_000_000 + frac // diviseur, lien, _lire(f, prise, lus)
        lus += 1


BLOC_MIN = {1: 20, 2: 32, 6: 32}  # interface, paquets : un bloc plus court n'a pas tous ses champs
INTERFACES_MAX = 1 << 16


def _lire_pcapng(f: BinaryIO) -> Iterator[tuple[int, int, bytes]]:
    boutisme, liens, unites, lus = "<", [], [], 0
    type_bloc = b"\x0a\x0d\x0d\x0a"
    while type_bloc:
        if len(type_bloc) != 4:
            raise CaptureIllisible(f"capture tronquée après {lus} paquets")
        taille = _lire(f, 4, lus)
        if type_bloc == b"\x0a\x0d\x0d\x0a":
            ordre = _lire(f, 4, lus)
            boutisme = {b"\x4d\x3c\x2b\x1a": "<", b"\x1a\x2b\x3c\x4d": ">"}.get(ordre)
            if boutisme is None:
                raise CaptureIllisible("en-tête pcapng abîmé")
            liens, unites, deja = [], [], 4
        else:
            deja = 0
        genre, longueur = struct.unpack(boutisme + "II", type_bloc + taille)
        if longueur % 4 or not BLOC_MIN.get(genre, 12 + deja) <= longueur <= 1 << 25 or len(liens) > INTERFACES_MAX:
            raise CaptureIllisible(f"capture abîmée après {lus} paquets")
        corps = _lire(f, longueur - 8 - deja, lus)
        if corps[-4:] != taille:
            raise CaptureIllisible(f"capture abîmée après {lus} paquets")
        if genre == 1:
            liens.append(struct.unpack_from(boutisme + "H", corps)[0])
            unites.append(_resolution(corps[8:-4], boutisme))
        elif genre in (2, 6):  # 2 : l'ancien bloc de paquet, où le numéro d'interface tient sur deux octets
            interface, haut, bas, prise = struct.unpack_from(boutisme + ("HxxIII" if genre == 2 else "IIII"), corps)
            if interface >= len(liens) or prise > len(corps) - 24:
                raise CaptureIllisible(f"capture abîmée après {lus} paquets")
            ts = ((haut << 32) | bas) * 1_000_000 // unites[interface]
            if ts >= DATE_MAX:
                raise CaptureIllisible(f"date impossible après {lus} paquets")
            yield ts, liens[interface], corps[20:20 + prise]
            lus += 1
        elif genre == 3:
            raise CaptureIllisible("paquets sans horodatage : les durées ne peuvent pas être calculées")
        type_bloc = f.read(4)


def _resolution(options: bytes, boutisme: str) -> int:
    """Unités de temps par seconde (option if_tsresol) ; le défaut du format est la microseconde."""
    i = 0
    while i + 4 <= len(options):
        code, taille = struct.unpack_from(boutisme + "HH", options, i)
        if code == 0:
            break
        if code == 9 and taille == 1:
            if i + 4 == len(options):
                raise CaptureIllisible("en-tête pcapng abîmé")
            v = options[i + 4]
            return 2 ** (v & 0x7F) if v & 0x80 else 10 ** v
        i += 4 + taille + (-taille % 4)
    return 1_000_000


# --------------------------------------------------------------------------- décodage

_IP4 = struct.Struct("!BxHxxHxB2x4s4s")
_TCP = struct.Struct("!HH8xBBH")
_DEUX = struct.Struct("!HH")


def decoder(ts: int, lien: int, t: bytes) -> Paquet | None:
    """Une trame devient un paquet IP, ou None si elle ne porte pas d'IP (ARP, STP…)."""
    if lien == 1:
        i, genre = 14, t[12:14]
        while genre in (b"\x81\x00", b"\x88\xa8"):
            i, genre = i + 4, t[i + 2:i + 4]
    elif lien == 113:
        i, genre = 16, t[14:16]
    elif lien == 276:
        i, genre = 20, t[0:2]
    elif lien in (0, 108):
        i, genre = 4, b""
    elif lien in (12, 14, 101, 228, 229):
        i, genre = 0, b""
    else:
        raise CaptureIllisible(f"type de lien {lien} non pris en charge")
    if genre not in (b"\x08\x00", b"\x86\xdd", b"") or len(t) < i + 20:
        return None
    version = t[i] >> 4
    if version == 4:
        vihl, total, frag, proto, src, dst = _IP4.unpack_from(t, i)
        j = i + (vihl & 15) * 4
        # Longueur nulle : segmentation laissée à la carte réseau, la trame fait foi.
        fin = i + total if total else len(t)
        if frag & 0x1FFF:
            return Paquet(ts, src, dst, 0, 0, 0, 0, 0, 0, 0, -1, -1)
    elif version == 6 and len(t) >= i + 40:
        charge, proto = struct.unpack_from("!HB", t, i + 4)
        src, dst, j = t[i + 8:i + 24], t[i + 24:i + 40], i + 40
        fin = j + charge if charge else len(t)
        while proto in (0, 43, 60) and len(t) >= j + 8:
            proto, j = t[j], j + 8 + t[j + 1] * 8
    else:
        return None
    if proto == TCP and len(t) >= j + 16:
        sport, dport, decalage, drapeaux, fenetre = _TCP.unpack_from(t, j)
        entete = (decalage >> 4) * 4
        return Paquet(ts, src, dst, sport, dport, TCP, max(fin - j - entete, 0), entete, drapeaux, fenetre, -1, -1)
    if proto == UDP and len(t) >= j + 8:
        sport, dport = _DEUX.unpack_from(t, j)
        return Paquet(ts, src, dst, sport, dport, UDP, max(fin - j - 8, 0), 8, 0, 0, -1, -1)
    if proto in (ICMP, ICMP6) and len(t) >= j + 2:
        return Paquet(ts, src, dst, 0, 0, ICMP, 0, 0, 0, 0, t[j], t[j + 1])
    if proto == SCTP and len(t) >= j + 12:
        sport, dport = _DEUX.unpack_from(t, j)
        return Paquet(ts, src, dst, sport, dport, SCTP, max(fin - j - 12, 0), 12, 0, 0, -1, -1)
    return Paquet(ts, src, dst, 0, 0, IGMP if proto == IGMP else 0, 0, 0, 0, 0, -1, -1)


# --------------------------------------------------------------------------- flux

class Cumul:
    """Effectif, somme, somme des carrés, minimum et maximum d'une suite d'entiers."""

    __slots__ = ("n", "somme", "carres", "mini", "maxi")

    def __init__(self):
        self.n = self.somme = self.carres = self.mini = self.maxi = 0

    def ajouter(self, x: int) -> None:
        if not self.n or x < self.mini:
            self.mini = x
        if not self.n or x > self.maxi:
            self.maxi = x
        self.n += 1
        self.somme += x
        self.carres += x * x

    @property
    def moyenne(self) -> float:
        return self.somme / self.n if self.n else 0.0

    @property
    def variance(self) -> float:
        n = self.n
        return (n * self.carres - self.somme * self.somme) / (n * (n - 1)) if n > 1 else 0.0

    @property
    def ecart(self) -> float:
        return self.variance ** 0.5


class Rafale:
    """Rafales (« bulk ») d'un sens : au moins 4 paquets utiles à moins d'une seconde l'un de l'autre."""

    __slots__ = ("debut", "dernier", "paquets", "octets", "nombre", "total_paquets", "total_octets", "duree")

    def __init__(self):
        self.debut = self.dernier = self.paquets = self.octets = 0
        self.nombre = self.total_paquets = self.total_octets = self.duree = 0

    def ajouter(self, ts: int, utile: int, dernier_autre_sens: int) -> None:
        if dernier_autre_sens > self.debut:
            self.debut = 0
        if utile <= 0:
            return
        if self.debut == 0 or ts - self.dernier > 1_000_000:
            self.debut, self.paquets, self.octets = ts, 1, utile
        else:
            self.paquets += 1
            self.octets += utile
            if self.paquets == 4:
                self.nombre += 1
                self.total_paquets += 4
                self.total_octets += self.octets
                self.duree += ts - self.debut
            elif self.paquets > 4:
                self.total_paquets += 1
                self.total_octets += utile
                self.duree += ts - self.dernier
        self.dernier = ts

    def valeurs(self) -> tuple[int, int, int]:
        n = self.nombre
        debit = self.total_octets * 1_000_000 // self.duree if self.duree else 0
        return (self.total_octets // n, self.total_paquets // n, debit) if n else (0, 0, debit)


class Sens:
    """Ce qu'on retient d'un sens du flux."""

    __slots__ = ("taille", "ecarts", "dernier", "entetes", "entete_min", "utiles", "fenetre",
                 "psh", "urg", "rst", "fin", "rafale")

    def __init__(self):
        self.taille, self.ecarts, self.rafale = Cumul(), Cumul(), Rafale()
        self.dernier = self.entetes = self.entete_min = self.utiles = self.fenetre = 0
        self.psh = self.urg = self.rst = self.fin = 0


class Flux:
    """Un échange entre deux machines, dans les deux sens. Le premier paquet donne le sens « aller »."""

    __slots__ = ("src", "dst", "sport", "dport", "proto", "debut", "dernier", "taille", "ecarts",
                 "aller", "retour", "drapeaux", "debut_actif", "fin_actif", "actif",
                 "inactif", "icmp_type", "icmp_code", "etat", "duree_connexion")

    def __init__(self, p: Paquet, src: bytes, dst: bytes, sport: int, dport: int):
        self.src, self.dst, self.sport, self.dport, self.proto = src, dst, sport, dport, p.proto
        self.debut = self.dernier = self.debut_actif = self.fin_actif = p.ts
        self.taille, self.ecarts, self.actif, self.inactif = Cumul(), Cumul(), Cumul(), Cumul()
        self.aller, self.retour = Sens(), Sens()
        self.drapeaux = [0] * 8
        self.etat = self.duree_connexion = 0
        self.icmp_type, self.icmp_code = p.icmp_type, p.icmp_code
        self._compter(p, premier=True)

    def ajouter(self, p: Paquet) -> None:
        if p.ts - self.fin_actif > DELAI_ACTIVITE:
            if self.fin_actif > self.debut_actif:
                self.actif.ajouter(self.fin_actif - self.debut_actif)
            self.inactif.ajouter(p.ts - self.fin_actif)
            self.debut_actif = p.ts
        self.fin_actif = p.ts
        self._compter(p)
        self.ecarts.ajouter(p.ts - self.dernier)
        self.dernier = p.ts

    def _compter(self, p: Paquet, premier: bool = False) -> None:
        aller = p.src == self.src
        s, autre = (self.aller, self.retour) if aller else (self.retour, self.aller)
        s.rafale.ajouter(p.ts, p.utile, autre.rafale.dernier)
        self.taille.ajouter(p.utile)
        if s.taille.n:
            s.ecarts.ajouter(p.ts - s.dernier)
        s.taille.ajouter(p.utile)
        s.dernier = p.ts
        s.entetes += p.entete
        s.entete_min = p.entete if premier else min(s.entete_min, p.entete)
        if p.utile and not premier:
            s.utiles += 1
        if premier or not aller:
            s.fenetre = p.fenetre
        d = p.drapeaux
        if d:
            s.psh += d >> 3 & 1
            s.urg += d >> 5 & 1
            s.rst += d >> 2 & 1
            s.fin += d & 1
            for bit in range(8):
                if d >> bit & 1:
                    self.drapeaux[bit] += 1

    @property
    def paquets(self) -> int:
        return self.taille.n

    def variables(self) -> dict[str, float]:
        a, r, t = self.aller, self.retour, self.taille
        duree = self.dernier - self.debut
        secondes = duree / 1e6
        na, nr, k = a.taille.n, r.taille.n, t.n
        v: dict[str, float] = {
            "Protocol": self.proto, "Flow Duration": duree, "Total Fwd Packet": na, "Total Bwd packets": nr,
            "Total Length of Fwd Packet": a.taille.somme, "Total Length of Bwd Packet": r.taille.somme,
        }
        for nom, s in (("Fwd", a), ("Bwd", r)):
            v |= {f"{nom} Packet Length Max": s.taille.maxi, f"{nom} Packet Length Min": s.taille.mini,
                  f"{nom} Packet Length Mean": s.taille.moyenne, f"{nom} Packet Length Std": s.taille.ecart}
        # Durée nulle : le jeu publié porte un débit infini, que `variables.matrice` ramène à 0.
        v["Flow Bytes/s"] = t.somme / secondes if duree else 0
        v["Flow Packets/s"] = t.n / secondes if duree else 0
        for nom, c in (("Flow", self.ecarts), ("Fwd", a.ecarts), ("Bwd", r.ecarts)):
            if nom != "Flow":
                v[f"{nom} IAT Total"] = c.somme
            v |= {f"{nom} IAT Mean": c.moyenne, f"{nom} IAT Std": c.ecart,
                  f"{nom} IAT Max": c.maxi, f"{nom} IAT Min": c.mini}
        v |= {"Fwd PSH Flags": a.psh, "Bwd PSH Flags": r.psh, "Fwd URG Flags": a.urg, "Bwd URG Flags": r.urg,
              "Fwd RST Flags": a.rst, "Bwd RST Flags": r.rst,
              "Fwd Header Length": a.entetes, "Bwd Header Length": r.entetes,
              "Fwd Packets/s": na / secondes if duree else 0, "Bwd Packets/s": nr / secondes if duree else 0,
              "Packet Length Min": t.mini, "Packet Length Max": t.maxi, "Packet Length Mean": t.moyenne,
              "Packet Length Std": t.ecart, "Packet Length Variance": t.variance}
        for bit, nom in enumerate(("FIN", "SYN", "RST", "PSH", "ACK", "URG", "ECE", "CWR")):
            v[f"{nom} Flag Count"] = self.drapeaux[bit]
        v |= {"Down/Up Ratio": nr / na if na else 0, "Average Packet Size": t.moyenne,
              "Fwd Segment Size Avg": a.taille.moyenne, "Bwd Segment Size Avg": r.taille.moyenne}
        for nom, s in (("Fwd", a), ("Bwd", r)):
            v |= dict(zip((f"{nom} Bytes/Bulk Avg", f"{nom} Packet/Bulk Avg", f"{nom} Bulk Rate Avg"),
                          s.rafale.valeurs()))
        v |= {"Subflow Fwd Packets": na // k, "Subflow Fwd Bytes": a.taille.somme // k,
              "Subflow Bwd Packets": nr // k, "Subflow Bwd Bytes": r.taille.somme // k,
              "FWD Init Win Bytes": a.fenetre, "Bwd Init Win Bytes": r.fenetre,
              "Fwd Act Data Pkts": a.utiles, "Fwd Seg Size Min": a.entete_min}
        for nom, c in (("Active", self.actif), ("Idle", self.inactif)):
            v |= {f"{nom} Mean": c.moyenne, f"{nom} Std": c.ecart, f"{nom} Max": c.maxi, f"{nom} Min": c.mini}
        v |= {"ICMP Code": self.icmp_code, "ICMP Type": self.icmp_type,
              "Total TCP Flow Time": self.duree_connexion + duree if self.proto == TCP else 0}
        return v

    def identite(self) -> dict:
        famille = socket.AF_INET if len(self.src) == 4 else socket.AF_INET6
        return {"ts": self.debut, "src": socket.inet_ntop(famille, self.src), "sport": self.sport,
                "dst": socket.inet_ntop(famille, self.dst), "dport": self.dport}


class Assembleur:
    """Range les paquets par flux et rend chaque flux quand il se termine."""

    OUVERT, UN_FIN, DEUX_FIN, TERMINE = 0, 1, 2, 3

    def __init__(self):
        self.ouverts: dict[tuple, Flux] = {}

    def ajouter(self, p: Paquet) -> Flux | None:
        """Ajoute un paquet ; rend le flux que ce paquet vient de clore, s'il y en a un."""
        a, b = (p.src, p.sport), (p.dst, p.dport)
        cle = (a, b, p.proto) if a < b else (b, a, p.proto)
        flux, d = self.ouverts.get(cle), p.drapeaux
        if flux is None:
            self.ouverts[cle] = self._nouveau(p)
            return None
        nouvelle_connexion = flux.etat == self.TERMINE and d & SYN
        if p.ts - flux.debut > DELAI_FLUX or nouvelle_connexion:
            silence = flux.proto == UDP and p.ts - flux.dernier > DELAI_FLUX
            if nouvelle_connexion or silence or p.proto not in (TCP, UDP):
                self.ouverts[cle] = self._nouveau(p)
            else:  # même échange, coupé par le délai : il garde son sens et sa durée cumulée
                suite = Flux(p, flux.src, flux.dst, flux.sport, flux.dport)
                suite.duree_connexion = flux.duree_connexion + p.ts - flux.debut
                self.ouverts[cle] = suite
            return flux
        if p.proto == ICMP and flux.icmp_code != p.icmp_code and flux.icmp_type != p.icmp_type:
            self.ouverts[cle] = self._nouveau(p)
            return flux
        flux.ajouter(p)
        if d & FIN:
            if flux.etat == self.OUVERT:
                flux.etat = self.UN_FIN
            elif flux.etat == self.UN_FIN and flux.aller.fin and flux.retour.fin:
                flux.etat = self.DEUX_FIN
        elif d & RST or (d & ACK and flux.etat == self.DEUX_FIN):
            flux.etat = self.TERMINE
        return None

    @staticmethod
    def _nouveau(p: Paquet) -> Flux:
        if p.drapeaux & SYN and p.drapeaux & ACK:  # réponse vue avant la demande : on remet dans l'ordre
            return Flux(p, p.dst, p.src, p.dport, p.sport)
        return Flux(p, p.src, p.dst, p.sport, p.dport)

    def expirer(self, maintenant: int) -> list[Flux]:
        """Écoute en direct : clôt ce qui est terminé ou trop vieux, sans attendre un paquet de plus, même si l'horloge a reculé."""
        finis = [c for c, f in self.ouverts.items()
                 if abs(maintenant - f.debut) > DELAI_FLUX or (f.etat == self.TERMINE and abs(maintenant - f.dernier) > DELAI_ACTIVITE)]
        return [self.ouverts.pop(c) for c in finis]

    def alleger(self, n: int) -> list[Flux]:
        """Écoute en direct, trop de flux à la fois : rend les n plus anciens sans attendre leur fin."""
        return [self.ouverts.pop(c) for c in list(islice(self.ouverts, n))]

    def vider(self) -> list[Flux]:
        restants, self.ouverts = list(self.ouverts.values()), {}
        return restants


def extraire(trames: Iterable[tuple[int, int, bytes]], bilan: dict | None = None, limite: int | None = None) -> Iterator[Flux]:
    """Tous les flux d'une capture. `bilan` reçoit le compte des trames lues et ignorées.

    Au-delà de `limite` flux, la capture est refusée : un fichier fait pour cela remplirait la mémoire.
    """
    bilan = {} if bilan is None else bilan
    bilan |= {"trames": 0, "sans_ip": 0, "debut": None, "fin": None}
    assembleur, clos = Assembleur(), 0
    for ts, lien, octets in trames:
        bilan["trames"] += 1
        paquet = decoder(ts, lien, octets)
        if paquet is None:
            bilan["sans_ip"] += 1
            continue
        if bilan["debut"] is None:
            bilan["debut"] = ts
        bilan["fin"] = ts
        fini = assembleur.ajouter(paquet)
        if fini is not None:
            clos += 1
            yield fini
        if limite is not None and clos + len(assembleur.ouverts) > limite:
            maximum = f"{limite:,}".replace(",", " ")
            raise CaptureIllisible(f"trop de flux pour une seule analyse (plus de {maximum}), à lire avec « ids ecouter »")
    yield from assembleur.vider()

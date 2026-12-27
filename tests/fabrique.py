"""Fabrique de trames et de captures : les tests n'utilisent aucun fichier téléchargé."""

from __future__ import annotations

import socket
import struct

FIN, SYN, RST, PSH, ACK = 1, 2, 4, 8, 16
T0 = 1_700_000_000_000_000


def ip4(src: str, dst: str, proto: int, charge: bytes) -> bytes:
    tete = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(charge), 1, 0, 64, proto, 0,
                       socket.inet_aton(src), socket.inet_aton(dst))
    return b"\x02" * 12 + b"\x08\x00" + tete + charge


def tcp(src, sport, dst, dport, drapeaux, donnees=b"", fenetre=1000, options=0) -> bytes:
    tete = struct.pack("!HHIIBBHHH", sport, dport, 0, 0, (5 + options) << 4, drapeaux, fenetre, 0, 0)
    return ip4(src, dst, 6, tete + b"\x01" * (4 * options) + donnees)


def udp(src, sport, dst, dport, donnees=b"") -> bytes:
    return ip4(src, dst, 17, struct.pack("!HHHH", sport, dport, 8 + len(donnees), 0) + donnees)


def icmp(src, dst, genre=8, code=0) -> bytes:
    return ip4(src, dst, 1, struct.pack("!BBHHH", genre, code, 0, 1, 1) + b"ping" * 8)


def pcap(trames: list[tuple[int, bytes]], nano: bool = False, gros: bool = False, lien: int = 1) -> bytes:
    """Un fichier pcap : trames = [(horodatage en µs, octets)]."""
    o = ">" if gros else "<"
    sortie = struct.pack(o + "IHHiIII", 0xA1B23C4D if nano else 0xA1B2C3D4, 2, 4, 0, 0, 65535, lien)
    for ts, t in trames:
        sortie += struct.pack(o + "IIII", ts // 1_000_000, ts % 1_000_000 * (1000 if nano else 1), len(t), len(t)) + t
    return sortie


def pcapng(trames: list[tuple[int, bytes]], resolution: int = 6, gros: bool = False) -> bytes:
    """Le même contenu en pcapng, avec une unité de temps de 10^-resolution seconde."""
    o = ">" if gros else "<"

    def bloc(genre: int, corps: bytes) -> bytes:
        corps += b"\0" * (-len(corps) % 4)
        n = len(corps) + 12
        return struct.pack(o + "II", genre, n) + corps + struct.pack(o + "I", n)

    sortie = bloc(0x0A0D0D0A, struct.pack(o + "IHHq", 0x1A2B3C4D, 1, 0, -1))
    sortie += bloc(1, struct.pack(o + "HHI", 1, 0, 0) + struct.pack(o + "HHB3x", 9, 1, resolution) + struct.pack(o + "HH", 0, 0))
    for ts, t in trames:
        unites = ts * 10 ** resolution // 1_000_000
        sortie += bloc(6, struct.pack(o + "IIIII", 0, unites >> 32, unites & 0xFFFFFFFF, len(t), len(t)) + t)
    return sortie


def connexion(client="10.0.0.1", port=40000, serveur="10.0.0.2", service=80, debut=T0,
              demande=b"GET / HTTP/1.1\r\n\r\n", reponse=b"x" * 500, pas=1000) -> list[tuple[int, bytes]]:
    """Une connexion TCP complète : ouverture, une demande, une réponse, fermeture propre."""
    a, r = (client, port, serveur, service), (serveur, service, client, port)
    suite = [tcp(*a, SYN), tcp(*r, SYN | ACK), tcp(*a, ACK), tcp(*a, PSH | ACK, demande),
             tcp(*r, PSH | ACK, reponse), tcp(*a, FIN | ACK), tcp(*r, FIN | ACK), tcp(*a, ACK)]
    return [(debut + i * pas, t) for i, t in enumerate(suite)]

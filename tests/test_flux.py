"""L'extracteur : lecture des fichiers, règles de découpage, valeurs calculées à la main."""

import io
import struct

import numpy as np
import pandas as pd
import pytest

from fabrique import ACK, FIN, PSH, RST, SYN, T0, connexion, icmp, ip4, pcap, pcapng, tcp, udp
from ids.flux import CaptureIllisible, Assembleur, decoder, extraire, lire_trames
from ids.variables import VARIABLES, matrice

A, B = "10.0.0.1", "10.0.0.2"


def flux(trames, bilan=None, fichier=pcap, **options):
    return list(extraire(lire_trames(io.BytesIO(fichier(trames, **options))), bilan))


def test_connexion_simple_valeurs_a_la_main():
    f, = flux(connexion())
    v = f.variables()
    assert set(v) == set(VARIABLES)
    assert f.identite() == {"ts": T0, "src": A, "sport": 40000, "dst": B, "dport": 80}
    assert (v["Total Fwd Packet"], v["Total Bwd packets"], v["Flow Duration"]) == (5, 3, 7000)
    assert (v["Total Length of Fwd Packet"], v["Total Length of Bwd Packet"]) == (18, 500)
    assert v["Flow IAT Mean"] == 1000 and v["Flow IAT Std"] == 0
    assert v["Fwd IAT Total"] == 7000 and v["Bwd IAT Max"] == 3000
    assert (v["SYN Flag Count"], v["FIN Flag Count"], v["ACK Flag Count"], v["RST Flag Count"]) == (2, 2, 7, 0)
    assert v["Flow Packets/s"] == pytest.approx(8 / 0.007) and v["Down/Up Ratio"] == 3 / 5
    # Écart-type d'échantillon, recalculé par NumPy sur les 8 tailles.
    assert v["Packet Length Std"] == pytest.approx(np.std([0, 0, 0, 18, 500, 0, 0, 0], ddof=1))


@pytest.mark.parametrize("options", [{}, {"nano": True}, {"gros": True}])
def test_pcap_toutes_variantes(options):
    assert [f.variables() for f in flux(connexion(), **options)] == [f.variables() for f in flux(connexion())]


@pytest.mark.parametrize("options", [{}, {"resolution": 9}, {"gros": True}])
def test_pcapng_rend_les_memes_flux(options):
    assert [f.variables() for f in flux(connexion(), fichier=pcapng, **options)] == [f.variables() for f in flux(connexion())]


def test_rst_termine_le_flux_et_un_syn_en_ouvre_un_autre():
    a, r = (A, 1, B, 2), (B, 2, A, 1)
    t = [tcp(*a, SYN), tcp(*r, RST | ACK), tcp(*a, SYN), tcp(*r, RST | ACK)]
    assert [f.paquets for f in flux([(T0 + i, x) for i, x in enumerate(t)])] == [2, 2]


def test_sans_fermeture_un_nouveau_syn_reste_dans_le_flux():
    assert len(flux([(T0, tcp(A, 1, B, 2, SYN)), (T0 + 5, tcp(A, 1, B, 2, SYN))])) == 1


def test_echange_de_fin_termine_le_flux():
    assert len(flux(connexion() + connexion(debut=T0 + 10_000))) == 2


def test_delai_de_120_secondes_coupe_et_garde_le_sens():
    t = [(T0, tcp(A, 1, B, 2, SYN)), (T0 + 119_000_000, tcp(B, 2, A, 1, ACK)), (T0 + 121_000_000, tcp(B, 2, A, 1, ACK))]
    un, deux = flux(t)
    assert (un.paquets, deux.paquets) == (2, 1)
    assert deux.identite()["src"] == A and deux.variables()["Total Bwd packets"] == 1
    assert deux.variables()["Total TCP Flow Time"] == 121_000_000


def test_syn_ack_vu_en_premier_remet_le_sens():
    f, = flux([(T0, tcp(B, 80, A, 1, SYN | ACK)), (T0 + 1, tcp(A, 1, B, 80, ACK))])
    assert f.identite()["src"] == A


def test_pause_de_plus_de_cinq_secondes():
    v = flux([(T0, udp(A, 1, B, 2)), (T0 + 1_000_000, udp(A, 1, B, 2)), (T0 + 9_000_000, udp(A, 1, B, 2))])[0].variables()
    assert v["Idle Max"] == 8_000_000 and v["Active Max"] == 1_000_000


def test_duree_nulle_vaut_zero_comme_dans_la_matrice():
    f, = flux([(T0, udp(A, 1, B, 2, b"ab")), (T0, udp(B, 2, A, 1, b"cd"))])
    v = f.variables()
    assert v["Flow Duration"] == 0 and v["Flow Bytes/s"] == 0 and v["Flow Packets/s"] == 0
    publie = pd.DataFrame([v | {"Flow Bytes/s": np.inf, "Flow Packets/s": np.inf}])
    assert np.array_equal(matrice(publie), matrice(pd.DataFrame([v])))


def test_bourrage_ethernet_non_compte():
    f, = flux([(T0, tcp(A, 1, B, 2, ACK) + b"\0" * 6), (T0 + 1, tcp(B, 2, A, 1, ACK))])
    assert f.variables()["Total Length of Fwd Packet"] == 0


def test_trames_sans_ip_comptees_a_part():
    bilan = {}
    assert len(flux([(T0, b"\xff" * 12 + b"\x08\x06" + b"\0" * 28)] + connexion(), bilan)) == 1
    assert (bilan["trames"], bilan["sans_ip"]) == (9, 1)


def test_icmp_et_ipv6():
    f, = flux([(T0, icmp(A, B)), (T0 + 1, icmp(B, A, 0))])
    assert f.variables()["Protocol"] == 1 and f.variables()["ICMP Type"] == 8
    ip6 = b"\x02" * 12 + b"\x86\xdd" + b"\x60\0\0\0" + (12).to_bytes(2) + b"\x11\x40" + b"\0" * 15 + b"\1" + b"\0" * 15 + b"\2"
    p = decoder(T0, 1, ip6 + b"\0\5\0\6\0\x0c\0\0" + b"abcd")
    assert (p.proto, p.sport, p.dport, p.utile) == (17, 5, 6, 4)


@pytest.mark.parametrize("octets, message", [
    (b"", "vide"), (b"PK\x03\x04" + b"\0" * 60, "pas une capture"), (b"bonjour tout le monde", "pas une capture"),
    (pcap(connexion())[:-5], "tronquée"), (pcap(connexion())[:30], "tronquée"),
    (pcapng(connexion())[:-9], "tronquée"), (pcap(connexion(), lien=147), "type de lien"),
])
def test_fichier_illisible_leve_une_erreur(octets, message):
    with pytest.raises(CaptureIllisible, match=message):
        list(extraire(lire_trames(io.BytesIO(octets))))


def test_pcapng_abime_au_milieu():
    """Une longueur de bloc fausse, au deuxième paquet : le fichier est refusé, pas lu à moitié."""
    sain = pcapng(connexion())
    deuxieme = 28 + 32 + struct.unpack_from("<I", sain, 28 + 32 + 4)[0]
    for faux in (b"\xff\xff\xff\xff", b"\x50\0\0\0", b"\x03\0\0\0"):
        t = bytearray(sain)
        t[deuxieme + 4:deuxieme + 8] = faux
        with pytest.raises(CaptureIllisible):
            list(extraire(lire_trames(io.BytesIO(bytes(t)))))


def test_expirer_en_direct():
    a = Assembleur()
    for ts, t in connexion():
        a.ajouter(decoder(ts, 1, t))
    assert a.expirer(T0 + 1_000_000) == [] and len(a.expirer(T0 + 6_000_000)) == 1 and not a.ouverts
    a.ajouter(decoder(T0, 1, udp(A, 1, B, 2)))
    assert a.expirer(T0 + 119_000_000) == [] and len(a.expirer(T0 + 121_000_000)) == 1


def test_fragment_ip_sans_ports():
    t = bytearray(udp(A, 1, B, 2, b"x" * 20))
    t[20:22] = b"\x00\x05"
    p = decoder(T0, 1, bytes(t))
    assert (p.sport, p.dport, p.proto) == (0, 0, 0)


def test_drapeaux_par_sens():
    t = [tcp(A, 1, B, 2, PSH | ACK, b"a"), tcp(B, 2, A, 1, PSH | ACK, b"b"), tcp(B, 2, A, 1, FIN | ACK)]
    v = flux([(T0 + i, x) for i, x in enumerate(t)])[0].variables()
    assert (v["Fwd PSH Flags"], v["Bwd PSH Flags"], v["FIN Flag Count"], v["Fwd Act Data Pkts"]) == (1, 1, 1, 0)


def test_ip_seul_sans_transport():
    assert decoder(T0, 1, ip4(A, B, 89, b"ospf")).proto == 0

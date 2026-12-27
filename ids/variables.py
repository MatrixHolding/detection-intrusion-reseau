"""Les variables d'un flux : une seule définition, lue par l'entraînement et par la détection."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Ordre exact des colonnes du jeu CIC-IDS2017 corrigé (Liu et al., 2022).
COLONNES_CIC = [
    "id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol", "Timestamp",
    "Flow Duration", "Total Fwd Packet", "Total Bwd packets", "Total Length of Fwd Packet",
    "Total Length of Bwd Packet", "Fwd Packet Length Max", "Fwd Packet Length Min",
    "Fwd Packet Length Mean", "Fwd Packet Length Std", "Bwd Packet Length Max",
    "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total",
    "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags", "Fwd RST Flags", "Bwd RST Flags", "Fwd Header Length",
    "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s", "Packet Length Min", "Packet Length Max",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWR Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Fwd Segment Size Avg", "Bwd Segment Size Avg", "Fwd Bytes/Bulk Avg", "Fwd Packet/Bulk Avg",
    "Fwd Bulk Rate Avg", "Bwd Bytes/Bulk Avg", "Bwd Packet/Bulk Avg", "Bwd Bulk Rate Avg",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max",
    "Idle Min", "ICMP Code", "ICMP Type", "Total TCP Flow Time", "Label", "Attempted Category",
]

# Ce que le modèle ne voit jamais : ces colonnes décrivent le labo du jeu de données (qui, quand,
# quel port), pas le comportement du flux. Un modèle qui les apprend récite la capture.
INTERDITES = {
    "id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp", "Label",
    "Attempted Category",
}

VARIABLES = [c for c in COLONNES_CIC if c not in INTERDITES]

# Colonnes calculables mais écartées du modèle, avec la raison mesurée sur le jeu.
ECARTEES = {
    "Fwd Header Length": "débordement sur 16 bits dans le jeu publié (valeurs négatives)",
    "Bwd Header Length": "débordement sur 16 bits dans le jeu publié (valeurs négatives)",
    "Fwd Segment Size Avg": "copie exacte de Fwd Packet Length Mean",
    "Bwd Segment Size Avg": "copie exacte de Bwd Packet Length Mean",
    "Average Packet Size": "copie exacte de Packet Length Mean",
    "Packet Length Variance": "carré de Packet Length Std",
    "Subflow Fwd Packets": "divisée par le nombre de paquets : vaut 0 ou 1",
    "Subflow Bwd Packets": "divisée par le nombre de paquets : vaut 0 presque partout",
    "Subflow Fwd Bytes": "octets par paquet, déjà donnés par les moyennes",
    "Subflow Bwd Bytes": "octets par paquet, déjà donnés par les moyennes",
}
RETENUES = [v for v in VARIABLES if v not in ECARTEES]

# Ces variables dépendent surtout du système qui émet (Linux, Windows) : leur effet est mesuré à part.
EMPREINTE_SYSTEME = ["FWD Init Win Bytes", "Bwd Init Win Bytes", "Fwd Seg Size Min"]

# Familles d'attaques : les étiquettes du jeu regroupées par mode opératoire.
FAMILLES = {
    "FTP-Patator": "Force brute",
    "SSH-Patator": "Force brute",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "Heartbleed",
    "DDoS": "DDoS",
    "Portscan": "Balayage",
    "Infiltration - Portscan": "Balayage",
    "Infiltration": "Infiltration",
    "Web Attack - Brute Force": "Web",
    "Web Attack - XSS": "Web",
    "Web Attack - SQL Injection": "Web",
    "Botnet": "Botnet",
    # Étiquette propre à CSE-CIC-IDS2018 : même attaque, autre outil.
    "SSH-BruteForce": "Force brute",
}


def famille(etiquette: str) -> str:
    """« Normal », une famille d'attaque, ou « Tentative » quand l'attaque n'a rien envoyé d'utile."""
    if etiquette == "BENIGN":
        return "Normal"
    if etiquette.endswith("- Attempted"):
        return "Tentative"
    if etiquette in FAMILLES:
        return FAMILLES[etiquette]
    raise KeyError(f"étiquette inconnue : {etiquette}")


CLASSES = ["Normal", "Balayage", "DoS", "DDoS", "Force brute", "Web", "Botnet", "Infiltration", "Heartbleed"]
TENTATIVE = -1


def matrice(df: pd.DataFrame) -> np.ndarray:
    """Le tableau donné au modèle. Un débit sans durée (division par zéro) vaut 0, partout pareil."""
    X = df[RETENUES].to_numpy(np.float32, copy=True)
    X[~np.isfinite(X)] = 0
    return X


def codes(etiquettes: pd.Series) -> np.ndarray:
    """Rang de la famille dans CLASSES ; TENTATIVE pour une attaque restée sans effet."""
    table = {e: TENTATIVE if famille(e) == "Tentative" else CLASSES.index(famille(e)) for e in etiquettes.unique()}
    return etiquettes.map(table).to_numpy(np.int8)


# Libellés lus par l'analyste : (nom, unité). « us » : microsecondes ; « o » : octets ; « n » : un compte.
def en_phrase(libelle: str) -> str:
    """Le libellé au milieu d'une phrase : seule la première lettre change, TCP et PSH restent en capitales."""
    return libelle[0].lower() + libelle[1:]


LIBELLES = {
    "Protocol": ("Protocole", ""),
    "Flow Duration": ("Durée du flux", "us"),
    "Total Fwd Packet": ("Paquets à l'aller", "n"),
    "Total Bwd packets": ("Paquets au retour", "n"),
    "Total Length of Fwd Packet": ("Octets utiles à l'aller", "o"),
    "Total Length of Bwd Packet": ("Octets utiles au retour", "o"),
    "Fwd Packet Length Max": ("Plus gros paquet à l'aller", "o"),
    "Fwd Packet Length Min": ("Plus petit paquet à l'aller", "o"),
    "Fwd Packet Length Mean": ("Taille moyenne à l'aller", "o"),
    "Fwd Packet Length Std": ("Variation de taille à l'aller", "o"),
    "Bwd Packet Length Max": ("Plus gros paquet au retour", "o"),
    "Bwd Packet Length Min": ("Plus petit paquet au retour", "o"),
    "Bwd Packet Length Mean": ("Taille moyenne au retour", "o"),
    "Bwd Packet Length Std": ("Variation de taille au retour", "o"),
    "Flow Bytes/s": ("Débit", "o/s"),
    "Flow Packets/s": ("Paquets par seconde", "/s"),
    "Flow IAT Mean": ("Silence moyen entre paquets", "us"),
    "Flow IAT Std": ("Variation des silences", "us"),
    "Flow IAT Max": ("Plus long silence", "us"),
    "Flow IAT Min": ("Plus court silence", "us"),
    "Fwd IAT Total": ("Durée des envois à l'aller", "us"),
    "Fwd IAT Mean": ("Silence moyen à l'aller", "us"),
    "Fwd IAT Std": ("Variation des silences à l'aller", "us"),
    "Fwd IAT Max": ("Plus long silence à l'aller", "us"),
    "Fwd IAT Min": ("Plus court silence à l'aller", "us"),
    "Bwd IAT Total": ("Durée des envois au retour", "us"),
    "Bwd IAT Mean": ("Silence moyen au retour", "us"),
    "Bwd IAT Std": ("Variation des silences au retour", "us"),
    "Bwd IAT Max": ("Plus long silence au retour", "us"),
    "Bwd IAT Min": ("Plus court silence au retour", "us"),
    "Fwd PSH Flags": ("Drapeaux PSH à l'aller", "n"),
    "Bwd PSH Flags": ("Drapeaux PSH au retour", "n"),
    "Fwd URG Flags": ("Drapeaux URG à l'aller", "n"),
    "Bwd URG Flags": ("Drapeaux URG au retour", "n"),
    "Fwd RST Flags": ("Coupures RST à l'aller", "n"),
    "Bwd RST Flags": ("Coupures RST au retour", "n"),
    "Fwd Packets/s": ("Paquets par seconde à l'aller", "/s"),
    "Bwd Packets/s": ("Paquets par seconde au retour", "/s"),
    "Packet Length Min": ("Plus petit paquet", "o"),
    "Packet Length Max": ("Plus gros paquet", "o"),
    "Packet Length Mean": ("Taille moyenne des paquets", "o"),
    "Packet Length Std": ("Variation de taille des paquets", "o"),
    "FIN Flag Count": ("Fins de connexion (FIN)", "n"),
    "SYN Flag Count": ("Ouvertures de connexion (SYN)", "n"),
    "RST Flag Count": ("Coupures (RST)", "n"),
    "PSH Flag Count": ("Drapeaux PSH", "n"),
    "ACK Flag Count": ("Accusés de réception (ACK)", "n"),
    "URG Flag Count": ("Drapeaux URG", "n"),
    "CWR Flag Count": ("Drapeaux CWR", "n"),
    "ECE Flag Count": ("Drapeaux ECE", "n"),
    "Down/Up Ratio": ("Rapport retour / aller", ""),
    "Fwd Bytes/Bulk Avg": ("Octets par rafale à l'aller", "o"),
    "Fwd Packet/Bulk Avg": ("Paquets par rafale à l'aller", "n"),
    "Fwd Bulk Rate Avg": ("Débit des rafales à l'aller", "o/s"),
    "Bwd Bytes/Bulk Avg": ("Octets par rafale au retour", "o"),
    "Bwd Packet/Bulk Avg": ("Paquets par rafale au retour", "n"),
    "Bwd Bulk Rate Avg": ("Débit des rafales au retour", "o/s"),
    "FWD Init Win Bytes": ("Fenêtre TCP à l'ouverture", "o"),
    "Bwd Init Win Bytes": ("Dernière fenêtre TCP au retour", "o"),
    "Fwd Act Data Pkts": ("Paquets porteurs de données à l'aller", "n"),
    "Fwd Seg Size Min": ("Plus petit en-tête à l'aller", "o"),
    "Active Mean": ("Période active moyenne", "us"),
    "Active Std": ("Variation des périodes actives", "us"),
    "Active Max": ("Plus longue période active", "us"),
    "Active Min": ("Plus courte période active", "us"),
    "Idle Mean": ("Pause moyenne", "us"),
    "Idle Std": ("Variation des pauses", "us"),
    "Idle Max": ("Plus longue pause", "us"),
    "Idle Min": ("Plus courte pause", "us"),
    "ICMP Code": ("Code ICMP", ""),
    "ICMP Type": ("Type ICMP", ""),
    "Total TCP Flow Time": ("Durée totale de la connexion TCP", "us"),
}

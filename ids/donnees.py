"""Téléchargement, contrôle et conversion des jeux de données.

Un jeu n'est accepté que si ses effectifs sont ceux attendus, jour par jour et étiquette
par étiquette. Une lecture incomplète lève une erreur : elle ne rend jamais un jeu partiel.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import struct
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ids.variables import COLONNES_CIC, VARIABLES

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "donnees"
DISQUE_MINIMUM = 12e9

KUL = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/"
HF = "https://huggingface.co/datasets/"

SOURCES = {
    "cic2017": KUL + "CICIDS2017_improved.zip",
    "cic2018": KUL + "CSECICIDS2018_improved.zip",
    "nslkdd": HF + "Mireu-Lab/NSL-KDD/resolve/main/Archives/KDD.zip",
    "unsw_a": HF + "Mireu-Lab/UNSW-NB15/resolve/main/train.csv",
    "unsw_b": HF + "Mireu-Lab/UNSW-NB15/resolve/main/test.csv",
    "capture_mardi": HF + "bvsam/cic-ids-2017/resolve/main/pcap/Tuesday-WorkingHours.pcap",
}

# Empreintes relevées au premier téléchargement (27/12/2026) : les éditeurs n'en publient pas.
EMPREINTES = {
    "cic2017": "97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883",
    "nslkdd": "38f810a076977903668ca8398ca938e6bea44a7c93a5909495a042f4c4b5f697",
    "unsw_a": "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559",
    "unsw_b": "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa",
}

JOURS_2017 = {
    "lundi": "monday.csv",
    "mardi": "tuesday.csv",
    "mercredi": "wednesday.csv",
    "jeudi": "thursday.csv",
    "vendredi": "friday.csv",
}
JOURS_2018 = {"14-02": "Wednesday-14-02-2018.csv", "15-02": "Thursday-15-02-2018.csv"}

EFFECTIFS_2017 = {
    "lundi": {"BENIGN": 371624},
    "mardi": {
        "BENIGN": 315106, "FTP-Patator": 3972, "SSH-Patator": 2961,
        "SSH-Patator - Attempted": 27, "FTP-Patator - Attempted": 12,
    },
    "mercredi": {
        "BENIGN": 319120, "DoS Hulk": 158468, "DoS GoldenEye": 7567, "DoS Slowloris": 3859,
        "DoS Slowhttptest - Attempted": 3368, "DoS Slowloris - Attempted": 1847,
        "DoS Slowhttptest": 1740, "DoS Hulk - Attempted": 581,
        "DoS GoldenEye - Attempted": 80, "Heartbleed": 11,
    },
    "jeudi": {
        "BENIGN": 288172, "Infiltration - Portscan": 71767,
        "Web Attack - Brute Force - Attempted": 1292, "Web Attack - XSS - Attempted": 655,
        "Web Attack - Brute Force": 73, "Infiltration - Attempted": 45, "Infiltration": 36,
        "Web Attack - XSS": 18, "Web Attack - SQL Injection": 13,
        "Web Attack - SQL Injection - Attempted": 5,
    },
    "vendredi": {
        "BENIGN": 288544, "Portscan": 159066, "DDoS": 95144,
        "Botnet - Attempted": 4067, "Botnet": 736,
    },
}
EFFECTIFS_NSLKDD = {"KDDTrain+": 125973, "KDDTest+": 22544}
EFFECTIFS_UNSW = {"entrainement": 175341, "test": 82332}

# Tranche de la capture du mardi qui sert au contrôle de parité de l'extracteur.
TRANCHE_MARDI = (400_000_000, 800_000_000)

COLONNES_NSL = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent
hot num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations
num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count
serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate
srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate
dst_host_same_src_port_rate dst_host_srv_diff_host_rate dst_host_serror_rate
dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate etiquette difficulte""".split()


class DonneesInvalides(RuntimeError):
    """Le jeu lu n'a pas les effectifs ou l'empreinte attendus."""


# --------------------------------------------------------------------------- réseau

def _requete(url: str, debut: int | None = None, fin: int | None = None, essais: int = 5) -> bytes:
    entetes = {"User-Agent": "ids-sujet8/1.0"}
    if debut is not None:
        entetes["Range"] = f"bytes={debut}-{fin}"
    erreur: Exception | None = None
    for n in range(essais):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=entetes), timeout=90) as r:
                corps = r.read()
            if debut is not None and len(corps) != fin - debut + 1:
                raise OSError(f"plage incomplète : {len(corps)} octets")
            return corps
        except Exception as e:  # réseau : on réessaie, puis on échoue franchement
            erreur = e
            time.sleep(1 + 2 * n)
    raise OSError(f"lecture impossible de {url} : {erreur}")


def taille_distante(url: str) -> int:
    requete = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ids-sujet8/1.0"})
    with urllib.request.urlopen(requete, timeout=60) as r:
        return int(r.headers["Content-Length"])


class FichierDistant(io.RawIOBase):
    """Fichier HTTP lu par plages : permet d'ouvrir une archive sans la télécharger en entier."""

    def __init__(self, url: str):
        self.url, self.position, self.taille = url, 0, taille_distante(url)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, decalage: int, origine: int = 0) -> int:
        self.position = {0: decalage, 1: self.position + decalage, 2: self.taille + decalage}[origine]
        return self.position

    def readinto(self, tampon) -> int:
        if self.position >= self.taille:
            return 0
        fin = min(self.position + len(tampon), self.taille) - 1
        corps = _requete(self.url, self.position, fin)
        tampon[: len(corps)] = corps
        self.position += len(corps)
        return len(corps)


def telecharger(url: str, cible: Path, debut: int = 0, fin: int | None = None, fils: int = 8) -> Path:
    """Télécharge [debut, fin[ en morceaux parallèles ; le fichier n'apparaît qu'une fois complet."""
    if shutil.disk_usage(DOSSIER).free < DISQUE_MINIMUM:
        raise OSError("moins de 12 Go libres sur le disque : téléchargement arrêté")
    fin = taille_distante(url) if fin is None else fin
    provisoire = cible.with_suffix(cible.suffix + ".partiel")
    pas = 8 << 20
    with open(provisoire, "wb") as f:
        f.truncate(fin - debut)

    def morceau(a: int) -> None:
        b = min(a + pas, fin)
        corps = _requete(url, a, b - 1)
        with open(provisoire, "r+b") as g:
            g.seek(a - debut)
            g.write(corps)

    with ThreadPoolExecutor(fils) as pool:
        list(pool.map(morceau, range(debut, fin, pas)))
    provisoire.rename(cible)
    return cible


def empreinte(chemin: Path) -> str:
    with open(chemin, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _controler_empreinte(nom: str, chemin: Path) -> str:
    lue, attendue = empreinte(chemin), EMPREINTES.get(nom)
    if attendue and lue != attendue:
        raise DonneesInvalides(f"{nom} : empreinte {lue}, attendue {attendue}")
    return lue


# --------------------------------------------------------------------------- jeux CIC

def _options_cic() -> pacsv.ConvertOptions:
    types = {c: pa.float32() for c in VARIABLES}
    types |= {
        "Timestamp": pa.timestamp("us"), "Label": pa.string(), "Src IP": pa.string(),
        "Dst IP": pa.string(), "Src Port": pa.int32(), "Dst Port": pa.int32(),
    }
    return pacsv.ConvertOptions(column_types=types, include_columns=list(types), strings_can_be_null=False)


def _renommer(table: pa.Table, jour: str) -> pa.Table:
    noms = {"Timestamp": "ts", "Label": "etiquette", "Src IP": "src", "Dst IP": "dst",
            "Src Port": "sport", "Dst Port": "dport"}
    table = table.rename_columns([noms.get(c, c) for c in table.column_names])
    table = table.set_column(table.column_names.index("ts"), "ts", pc.cast(table["ts"], pa.int64()))
    return table.append_column("jour", pa.array([jour] * len(table), pa.string()))


def _compter(table: pa.Table) -> dict[str, int]:
    return {e["values"].as_py(): e["counts"].as_py() for e in pc.value_counts(table["etiquette"])}


def _verifier_entete(entete: list[str]) -> None:
    if entete != COLONNES_CIC:
        raise DonneesInvalides(f"colonnes inattendues : {set(entete) ^ set(COLONNES_CIC)}")


def preparer_cic2017(garder_archive: bool = False) -> dict:
    archive = DOSSIER / "CICIDS2017_improved.zip"
    if not archive.exists():
        telecharger(SOURCES["cic2017"], archive)
    lue = _controler_empreinte("cic2017", archive)
    effectifs, ecrivain = {}, None
    cible = DOSSIER / "cic2017.parquet"
    try:
        with zipfile.ZipFile(archive) as z:
            for jour, nom in JOURS_2017.items():
                with z.open(nom) as f:
                    _verifier_entete(f.readline().decode().strip().split(","))
                with z.open(nom) as f:
                    table = _renommer(pacsv.read_csv(f, convert_options=_options_cic()), jour)
                effectifs[jour] = _compter(table)
                if effectifs[jour] != EFFECTIFS_2017[jour]:
                    raise DonneesInvalides(f"{jour} : {effectifs[jour]} au lieu de {EFFECTIFS_2017[jour]}")
                ecrivain = ecrivain or pq.ParquetWriter(cible.with_suffix(".partiel"), table.schema, compression="zstd")
                ecrivain.write_table(table)
    finally:
        if ecrivain:
            ecrivain.close()
    cible.with_suffix(".partiel").rename(cible)
    if not garder_archive:
        archive.unlink()
    return {"empreinte": lue, "effectifs": effectifs, "flux": sum(sum(e.values()) for e in effectifs.values())}


def preparer_cic2018(jour: str, un_sur: int = 5) -> dict:
    """Une journée de 2018, lue en flux dans l'archive distante : toutes les attaques, 1 flux normal sur 5."""
    cible = DOSSIER / f"cic2018_{jour}.parquet"
    recu, garde, numero = {}, {}, 0
    ecrivain = None
    archive = zipfile.ZipFile(io.BufferedReader(FichierDistant(SOURCES["cic2018"]), 16 << 20))
    with archive.open(JOURS_2018[jour]) as f:
        _verifier_entete(f.readline().decode().strip().split(","))
    try:
        with archive.open(JOURS_2018[jour]) as f:
            lecteur = pacsv.open_csv(f, pacsv.ReadOptions(block_size=32 << 20), convert_options=_options_cic())
            for lot in lecteur:
                table = _renommer(pa.Table.from_batches([lot]), jour)
                for k, v in _compter(table).items():
                    recu[k] = recu.get(k, 0) + v
                normal = np.asarray(pc.equal(table["etiquette"], "BENIGN"))
                rang = np.cumsum(normal) + numero
                numero = int(rang[-1])
                table = table.filter(pa.array(~normal | (rang % un_sur == 0)))
                for k, v in _compter(table).items():
                    garde[k] = garde.get(k, 0) + v
                ecrivain = ecrivain or pq.ParquetWriter(cible.with_suffix(".partiel"), table.schema, compression="zstd")
                ecrivain.write_table(table)
    finally:
        if ecrivain:
            ecrivain.close()
    if garde.get("BENIGN", 0) != recu.get("BENIGN", 0) // un_sur or len(recu) < 2:
        raise DonneesInvalides(f"2018 {jour} : lu {recu}, gardé {garde}")
    cible.with_suffix(".partiel").rename(cible)
    return {"lus": recu, "gardes": garde, "un_normal_sur": un_sur}


# --------------------------------------------------------------------------- bancs d'essai

def preparer_nslkdd() -> dict:
    archive = DOSSIER / "NSL-KDD.zip"
    if not archive.exists():
        telecharger(SOURCES["nslkdd"], archive, fils=1)
    lue, effectifs = _controler_empreinte("nslkdd", archive), {}
    with zipfile.ZipFile(archive) as z:
        for nom, attendu in EFFECTIFS_NSLKDD.items():
            with z.open(f"KDD/{nom}.txt") as f:
                df = pd.read_csv(f, names=COLONNES_NSL, header=None)
            if len(df) != attendu or df.isna().any().any():
                raise DonneesInvalides(f"NSL-KDD {nom} : {len(df)} lignes au lieu de {attendu}")
            effectifs[nom] = {"flux": len(df), "normaux": int((df.etiquette == "normal").sum())}
            df.to_parquet(DOSSIER / f"nslkdd_{'entrainement' if 'Train' in nom else 'test'}.parquet")
    return {"empreinte": lue, "effectifs": effectifs}


def preparer_unsw() -> dict:
    """Sur le miroir, les noms train et test sont inversés : on reconnaît chaque fichier à son effectif."""
    resultat = {"empreintes": {}, "effectifs": {}}
    par_taille = {v: k for k, v in EFFECTIFS_UNSW.items()}
    for cle in ("unsw_a", "unsw_b"):
        fichier = DOSSIER / f"{cle}.csv"
        if not fichier.exists():
            telecharger(SOURCES[cle], fichier, fils=4)
        resultat["empreintes"][cle] = _controler_empreinte(cle, fichier)
        df = pd.read_csv(fichier, encoding="utf-8-sig")
        if len(df) not in par_taille:
            raise DonneesInvalides(f"UNSW-NB15 : {len(df)} lignes, effectif inconnu")
        role = par_taille.pop(len(df))
        resultat["effectifs"][role] = {"flux": len(df), "normaux": int((df.label == 0).sum()), "fichier": cle}
        df.to_parquet(DOSSIER / f"unsw_{role}.parquet")
        fichier.unlink()
    if par_taille:
        raise DonneesInvalides(f"UNSW-NB15 : il manque {par_taille}")
    return resultat


def preparer_tranche_mardi() -> dict:
    """400 Mo pris au milieu de la capture du mardi, recalés sur un début de bloc : une capture pcapng valide."""
    brut, cible = DOSSIER / "mardi_tranche.bin", DOSSIER / "mardi_tranche.pcapng"
    if not brut.exists():
        telecharger(SOURCES["capture_mardi"], brut, *TRANCHE_MARDI)
    entete, corps = _requete(SOURCES["capture_mardi"], 0, 4095), brut.read_bytes()

    def bloc(o: int, t: bytes) -> tuple[int, int]:
        """(type, longueur) du bloc placé en o, ou (0, 0) s'il n'est pas entier et cohérent."""
        if o + 12 > len(t):
            return 0, 0
        genre, n = struct.unpack_from("<II", t, o)
        entier = 12 <= n <= 70_000 and n % 4 == 0 and o + n <= len(t)
        return (genre, n) if entier and struct.unpack_from("<I", t, o + n - 4)[0] == n else (0, 0)

    fin_entete = 0
    while bloc(fin_entete, entete)[0] not in (0, 6):
        fin_entete += bloc(fin_entete, entete)[1]
    debut = next(o for o in range(0, 1 << 20, 4)
                 if bloc(o, corps)[0] == 6 and bloc(o + bloc(o, corps)[1], corps)[0] == 6)
    o, paquets = debut, 0
    while bloc(o, corps)[1]:
        o, paquets = o + bloc(o, corps)[1], paquets + 1
    if len(corps) - o > 70_000:
        raise DonneesInvalides(f"tranche du mardi : lecture arrêtée à {o} sur {len(corps)}")
    cible.write_bytes(entete[:fin_entete] + corps[debut:o])
    brut.unlink()
    return {"octets": cible.stat().st_size, "paquets": paquets, "plage": TRANCHE_MARDI}


# --------------------------------------------------------------------------- lecture

def charger_cic2017(colonnes: list[str] | None = None) -> pd.DataFrame:
    return pq.read_table(DOSSIER / "cic2017.parquet", columns=colonnes).to_pandas()


def charger_cic2018(colonnes: list[str] | None = None) -> pd.DataFrame:
    return pd.concat(
        [pq.read_table(DOSSIER / f"cic2018_{j}.parquet", columns=colonnes).to_pandas() for j in JOURS_2018],
        ignore_index=True,
    )


ETAPES = {
    "cic2017": preparer_cic2017,
    "nslkdd": preparer_nslkdd,
    "unsw": preparer_unsw,
    "cic2018_14-02": lambda: preparer_cic2018("14-02"),
    "cic2018_15-02": lambda: preparer_cic2018("15-02"),
    "tranche_mardi": preparer_tranche_mardi,
}


def preparer(noms: list[str] | None = None) -> dict:
    """Prépare les jeux demandés et tient `donnees/manifeste.json` : ce qui a été lu, quand, avec quel compte."""
    DOSSIER.mkdir(exist_ok=True)
    chemin = DOSSIER / "manifeste.json"
    for nom in noms or list(ETAPES):
        depart = time.time()
        fait = ETAPES[nom]()
        fait |= {"le": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "secondes": round(time.time() - depart)}
        manifeste = json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}
        manifeste[nom] = fait
        chemin.write_text(json.dumps(manifeste, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{nom} : prêt en {fait['secondes']} s", flush=True)
    return json.loads(chemin.read_text(encoding="utf-8"))


if __name__ == "__main__":
    preparer(sys.argv[1:] or None)

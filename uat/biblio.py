"""Relit chaque DOI de la bibliographie sur Crossref : titre, année, auteurs, volume, numéro, pages ou numéro d'article.

    python uat/biblio.py      écrit resultats/bibliographie.json (code 3 si Crossref ne répond pas)
"""

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
BIB, SORTIE = RACINE / "rapport" / "references.bib", RACINE / "resultats" / "bibliographie.json"


def plat(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()).strip()


def entrees(texte: str) -> list[dict]:
    blocs = [e for e in re.split(r"\n(?=@)", texte.strip()) if e.startswith("@")]
    return [{"cle": re.match(r"@\w+\{(\w+)", e)[1]} | dict(re.findall(r"(\w+)=\{((?:[^{}]|\{[^{}]*\})*)\}", e)) for e in blocs]


def crossref(doi: str) -> dict:
    """Crossref limite le débit : on attend ce qu'il demande, au plus cinq fois."""
    for essai in range(5):
        try:
            r = urllib.request.Request(f"https://api.crossref.org/works/{doi}", headers={"User-Agent": "verif-bibliographie/1.0"})
            with urllib.request.urlopen(r, timeout=30) as reponse:
                return json.load(reponse)["message"]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 2 ** (essai + 1)))
    raise TimeoutError("Crossref limite le débit")


def ecarts(d: dict, m: dict) -> list[str]:
    t, mien = plat(m["title"][0]), plat(d["title"].replace("\\&", "&"))
    annees = {p["date-parts"][0][0] for k, p in m.items() if k in ("published", "published-print", "published-online", "issued")}
    auteurs = [plat(a.get("family", "")) for a in m.get("author", [])]
    r = [] if t.startswith(mien) or mien.startswith(t) else [f"titre : {m['title'][0]}"]
    r += [] if int(d["date"]) in annees else [f"année : {sorted(annees)}"]
    r += [] if auteurs == [plat(a.split(",")[0]) for a in d["author"].split(" and ")] else [f"auteurs : {auteurs}"]
    for cle, eux in (("volume", m.get("volume")), ("number", m.get("issue")), ("pages", m.get("page")), ("eid", m.get("article-number"))):
        if eux and d.get(cle) and plat(d[cle]).replace(" ", "") != plat(eux).replace(" ", ""):
            r.append(f"{cle} : {eux}")
    return r


if __name__ == "__main__":
    bilan = {}
    for d in entrees(BIB.read_text(encoding="utf-8")):
        try:
            m = crossref(d["doi"])
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"mesure impossible : {d['cle']} : {e}")
            sys.exit(3)
        bilan[d["cle"]] = {"doi": d["doi"], "titre_crossref": m["title"][0], "ecarts": ecarts(d, m)}
        print("bon " if not bilan[d["cle"]]["ecarts"] else "VOIR", d["cle"], bilan[d["cle"]]["ecarts"], flush=True)
        time.sleep(0.6)
    SORTIE.write_text(json.dumps({"lu_le": time.strftime("%Y-%m-%d", time.gmtime()), "references": bilan}, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(any(b["ecarts"] for b in bilan.values()))

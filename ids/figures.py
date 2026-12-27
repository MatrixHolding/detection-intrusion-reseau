"""Figures du rapport, dessinées depuis les fichiers de `resultats/`.

    python -m ids.figures               toutes les figures dont les résultats existent
    python -m ids.figures classes       une seule

Une figure = une fonction qui porte son nom de fichier. Bleu : trafic normal, donc aussi les fausses alertes.
Orange : attaque, donc aussi les attaques manquées.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullLocator  # noqa: E402

from ids.chiffres import bornes_un_pour_cent  # noqa: E402
from ids.donnees import RACINE  # noqa: E402
from ids.reglages import NOMS  # noqa: E402
from ids.variables import CLASSES, LIBELLES  # noqa: E402

RESULTATS, SORTIE = RACINE / "resultats", RACINE / "rapport" / "figures"
ENCRE, GRIS, GRILLE, AXE = "#1b1b18", "#6b6b64", "#e6e6df", "#c4c4ba"
BLEU, ORANGE, ORANGE_PALE = "#257de0", "#f47230", "#f9c3a4"
VIOLET, JAUNE, VERT = "#6a4ce2", "#f2a600", "#00b894"  # entraînement, validation, test
BLEUS = ["#cce3fd", "#8fc1f7", "#5a9fee", "#257de0", "#1a5cab", "#0e3d7e"]
LARGEUR = 6.3  # largeur du texte du rapport : 16 cm
HEURE_LABO = timedelta(hours=-3)  # heure d'été du laboratoire d'origine ; les captures sont en temps universel
JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi"]

for f in sorted((RACINE / "rapport" / "polices").glob("*.ttf")):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "Atkinson Rapport", "font.size": 8.5, "text.color": ENCRE, "axes.labelcolor": GRIS, "axes.edgecolor": AXE,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titlelocation": "left",
    "axes.axisbelow": True, "xtick.color": GRIS, "ytick.color": GRIS, "xtick.labelcolor": GRIS, "ytick.labelcolor": ENCRE,
    "xtick.major.width": 0.6, "ytick.major.width": 0, "xtick.major.size": 3, "ytick.major.size": 0, "grid.color": GRILLE,
    "grid.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 8.5, "pdf.fonttype": 42, "lines.linewidth": 2,
    "axes.formatter.use_mathtext": False, "figure.constrained_layout.use": True,
})


def lire(nom: str) -> dict:
    return json.loads((RESULTATS / f"{nom}.json").read_text(encoding="utf-8"))


def milliers(n: float) -> str:
    return f"{int(round(n)):,}".replace(",", "\u00a0")


def virgule(v: float, decimales: int = 2) -> str:
    return f"{v:.{decimales}f}".replace(".", ",")


def puissance(v: float, _=None) -> str:
    """1 000, 0,01 : les axes logarithmiques s'écrivent en clair."""
    return milliers(v) if v >= 1 else f"{v:.10f}".rstrip("0").replace(".", ",")


def axe_log(axe) -> None:
    axe.set_major_formatter(FuncFormatter(puissance))
    axe.set_minor_locator(NullLocator())


def heure(t_us: int) -> datetime:
    return datetime.fromtimestamp(t_us / 1e6, UTC).replace(tzinfo=None) + HEURE_LABO


def decimale(t_us: int) -> float:
    h = heure(t_us)
    return h.hour + h.minute / 60 + h.second / 3600


# ---- Chapitre 1 ----------------------------------------------------------------------------------------------------

def taux_de_base():
    """Part des alertes qui sont de vraies attaques, selon le taux de fausses alertes (rappel fixé à 99 %)."""
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.75))
    x = np.logspace(-6, -1, 300)
    for un_sur, couleur, haut in ((1_000, BLEUS[5], 0.62), (10_000, BLEUS[3], 0.55), (100_000, BLEUS[1], 0.48)):
        p = 1 / un_sur
        y = 0.99 * p / (0.99 * p + x * (1 - p))
        ax.plot(x, y, color=couleur)
        i = np.argmin(np.abs(y - haut))
        ax.annotate(f"1 sur {milliers(un_sur)}", (x[i], y[i]), xytext=(7, 3), textcoords="offset points", va="center")
    ax.set(xscale="log", xlim=(1e-6, 1e-1), ylim=(0, 1), xlabel="Taux de fausses alertes (part des flux normaux signalés)")
    ax.set_title("Part des alertes qui sont de vraies attaques", color=GRIS)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}".replace("%", " %")))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.6f}".rstrip("0").rstrip(".").replace(".", ",") + " %"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y")
    return fig


# ---- Chapitre 3 ----------------------------------------------------------------------------------------------------

def classes():
    """Effectif de chaque étiquette (échelle logarithmique) et nombre de flux différents."""
    e = {k: v for k, v in lire("analyse")["etiquettes"].items() if not k.endswith("Attempted")}
    noms = sorted(e, key=lambda k: e[k]["flux"])
    fig, ax = plt.subplots(figsize=(LARGEUR, 4.1))
    for i, n in enumerate(noms):
        ax.barh(i, e[n]["flux"], height=0.62, color=BLEU if n == "BENIGN" else ORANGE, label=None)
        ax.text(e[n]["flux"] * 1.42, i, milliers(e[n]["flux"]), va="center")
    ax.scatter([e[n]["distincts"] for n in noms], range(len(noms)), s=24, color=ENCRE, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set(xscale="log", xlim=(1, 1.2e7), xticks=[1, 10, 100, 1e3, 1e4, 1e5, 1e6], yticks=range(len(noms)), yticklabels=["Normal" if n == "BENIGN" else n for n in noms], xlabel="Nombre de flux")
    axe_log(ax.xaxis)
    ax.grid(axis="x")
    poignees = [plt.Rectangle((0, 0), 1, 1, color=BLEU), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
                plt.Line2D([], [], marker="o", color=ENCRE, linestyle="", markersize=5)]
    fig.legend(poignees, ["flux normaux", "flux d'attaque", "flux réellement différents"], loc="outside upper left", ncols=3, handlelength=1, columnspacing=1.6)
    return fig


COURTES = {"Infiltration - Portscan": "Balayage interne", "DoS Slowhttptest": "Slowhttptest", "DoS Slowloris": "Slowloris",
           "DoS Hulk": "Hulk", "DoS GoldenEye": "GoldenEye", "Web Attack - Brute Force": "Web : force brute, XSS, SQL",
           "Web Attack - XSS": "", "Web Attack - SQL Injection": ""}


def chronologie():
    """Les cinq journées : flux par tranche de dix minutes et fenêtre de chaque attaque."""
    a = lire("analyse")
    fig, axes = plt.subplots(5, 1, figsize=(LARGEUR, 6.5), sharex=True, sharey=True)
    for ax, jour in zip(axes, JOURS):
        t = {int(k): v for k, v in a["trafic"][jour].items()}
        ax.bar([decimale(k) for k in t], list(t.values()), width=1 / 6 * 0.82, align="edge", color=BLEU, linewidth=0)
        ax.set(yscale="log", ylim=(100, 1e10), yticks=[1e3, 1e5], xlim=(8.6, 17.2))
        axe_log(ax.yaxis)
        ax.tick_params(axis="y", labelcolor=GRIS)
        ax.set_title(jour.capitalize(), pad=2)
        ax.grid(axis="y")
        libre = [0.0, 0.0]
        for nom, (d, f, _) in sorted(a["jours"].get(jour, {}).items(), key=lambda x: x[1][0]):
            if nom.endswith("Attempted"):
                continue
            debut, fin, texte = decimale(d), decimale(f), COURTES.get(nom, nom)
            etage = 0 if not texte or debut >= libre[0] else 1
            y = 2e6 * 200 ** etage
            ax.plot([debut + 0.015, max(fin, debut + 0.03)], [y, y], color=ORANGE, linewidth=3.5, solid_capstyle="butt")
            ax.text(debut, y * 1.9, texte, fontsize=7.5, va="bottom")
            libre[etage] = max(fin, debut + 0.085 * len(texte)) + 0.03
    axes[-1].set(xlabel="Heure locale du laboratoire", xticks=range(9, 18))
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} h"))
    poignees = [plt.Rectangle((0, 0), 1, 1, color=BLEU), plt.Line2D([], [], color=ORANGE, linewidth=3.5)]
    fig.legend(poignees, ["flux par tranche de 10 minutes", "fenêtre d'une attaque"], loc="outside upper left", ncols=2, handlelength=1.4)
    return fig


def profils():
    """Six variables, famille par famille : médiane, moitié centrale et 90 % des flux d'entraînement."""
    f = lire("analyse")["familles"]
    variables = list(f["Normal"])
    titres = {"Flow Duration": "Durée du flux", "Total Fwd Packet": "Paquets à l'aller", "Total Length of Bwd Packet": "Octets au retour",
              "Flow Packets/s": "Paquets par seconde", "Flow IAT Max": "Plus long silence", "FWD Init Win Bytes": "Fenêtre TCP à l'aller (octets)"}
    fig, axes = plt.subplots(2, 3, figsize=(LARGEUR, 4.6), sharey=True)
    for ax, v in zip(axes.flat, variables):
        facteur = 1e-6 if v in ("Flow Duration", "Flow IAT Max") else 1
        seuil = {"Flow Duration": 1e-5, "Flow IAT Max": 1e-5, "Flow Packets/s": 0.1}.get(v, 1)
        for i, c in enumerate(CLASSES):
            q = [x * facteur for x in f[c][v]]
            couleur = BLEU if c == "Normal" else ORANGE
            y = len(CLASSES) - 1 - i
            ax.plot(q[0::4], [y, y], color=couleur, linewidth=1, solid_capstyle="butt")
            ax.plot(q[1:4:2], [y, y], color=couleur, linewidth=4.5, solid_capstyle="butt")
            ax.scatter(q[2], y, s=22, color=ENCRE, edgecolor="white", linewidth=1, zorder=3)
        ax.set_xscale("symlog", linthresh=seuil, linscale=0.35)
        ax.set_title(titres[v], color=GRIS, pad=4)
        reperes = {"Flow Duration": [(1e-3, "1 ms"), (1, "1 s"), (60, "1 min")], "Flow IAT Max": [(1e-3, "1 ms"), (1, "1 s"), (60, "1 min")],
                   "Total Fwd Packet": [(10, "10"), (1000, milliers(1000))], "Total Length of Bwd Packet": [(100, "100"), (1e4, "10 k"), (1e6, "1 M")],
                   "Flow Packets/s": [(10, "10"), (1000, milliers(1000)), (1e5, "100 k")], "FWD Init Win Bytes": [(100, "100"), (1e4, "10 k")]}[v]
        ax.set_xticks([0] + [x for x, _ in reperes], ["0"] + [t for _, t in reperes])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(left=-seuil * 0.25)
        ax.grid(axis="x")
    axes[0, 0].set_yticks(range(len(CLASSES)), CLASSES[::-1])
    return fig


def decoupage():
    """Le mercredi découpé dans l'ordre du temps : chaque fenêtre d'attaque garde ses 60, 20 et 20 %."""
    f = lire("analyse")["frontieres"]["mercredi"]
    ordre = ["BENIGN", "DoS Slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye", "Heartbleed"]
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.3))
    for i, n in enumerate(ordre):
        for (roles, couleur) in zip(f[n], (VIOLET, JAUNE, VERT)):
            if roles:
                d, g = decimale(roles[0]), decimale(roles[1])
                ax.plot([d, max(g, d + 0.02)], [len(ordre) - 1 - i] * 2, color=couleur, linewidth=8, solid_capstyle="butt")
    ax.set(yticks=range(len(ordre)), yticklabels=["Normal" if n == "BENIGN" else n for n in ordre[::-1]], xlim=(8.6, 17.2), xticks=range(9, 18),
           ylim=(-0.6, len(ordre) - 0.4), xlabel="Heure locale du laboratoire, mercredi")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)} h"))
    ax.grid(axis="x")
    fig.legend([plt.Line2D([], [], color=c, linewidth=6) for c in (VIOLET, JAUNE, VERT)], ["entraînement", "validation", "test"],
               loc="outside upper left", ncols=3, handlelength=1.2)
    return fig


# ---- Chapitre 4 ----------------------------------------------------------------------------------------------------

def pour_cent(v: float, _=None) -> str:
    """Une part écrite en pour cent, pour un axe : 0,01 %, 1 %, 100 %."""
    return f"{100 * v:.6f}".rstrip("0").rstrip(".").replace(".", ",") + "\u00a0%"


def essais(ax, y: float, valeurs: list[float], couleur: str, taille: float = 26) -> None:
    """Un point par tirage, reliés par un trait : la dispersion se voit autant que la valeur."""
    ax.plot([min(valeurs), max(valeurs)], [y, y], color=couleur, linewidth=2, solid_capstyle="butt", zorder=2)
    ax.scatter(valeurs, [y] * len(valeurs), s=taille, color=couleur, edgecolor="white", linewidth=0.8, zorder=3)


def part_manquee(e: dict, seuil: str = "budget") -> float:
    return e[seuil]["fn"] / (e[seuil]["fn"] + e[seuil]["vp"])


def comparaison():
    """Attaques manquées quand chaque modèle a droit à une fausse alerte par heure : tirage au hasard contre ordre du temps."""
    a, b = lire("test_A"), lire("test_B")
    noms = [n for n in NOMS if n != "plancher"][::-1]
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.3))
    for i, n in enumerate(noms):
        essais(ax, i + 0.17, [part_manquee(e) for e in a[n]], ORANGE_PALE)
        essais(ax, i - 0.17, [part_manquee(e) for e in b[n]], ORANGE)
    ax.set(xscale="log", xlim=(None, 1.25), yticks=range(len(noms)), yticklabels=[NOMS[n] for n in noms], ylim=(-0.6, len(noms) - 0.4),
           xlabel="Part des attaques manquées (échelle logarithmique)")
    ax.xaxis.set_major_formatter(FuncFormatter(pour_cent))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="x")
    fig.legend([plt.Line2D([], [], color=c, marker="o", linewidth=2, markersize=5) for c in (ORANGE_PALE, ORANGE)],
               ["épreuve A, tirage au hasard", "épreuve B, ordre du temps"], loc="outside upper left", ncols=2, handlelength=1.6)
    return fig


def carte(ax, valeurs: np.ndarray, textes: list[list[str]], lignes: list[str], colonnes: list[str], pente: int = 0, taille: float = 7.5) -> None:
    """Tableau coloré : du bleu pâle (0) au bleu foncé (1), la valeur écrite dans la case."""
    rampe = matplotlib.colors.LinearSegmentedColormap.from_list("bleus", ["#ffffff", *BLEUS])
    ax.imshow(np.where(np.isnan(valeurs), 0, valeurs), cmap=rampe, vmin=0, vmax=1, aspect="auto")
    for i in range(valeurs.shape[0]):
        for j in range(valeurs.shape[1]):
            ax.text(j, i, textes[i][j], ha="center", va="center", fontsize=taille, color="white" if valeurs[i, j] > 0.62 else ENCRE)
    ax.set_xticks(range(len(colonnes)), colonnes, rotation=pente, ha="center" if not pente else "left", rotation_mode="anchor")
    ax.set_yticks(range(len(lignes)), lignes)
    ax.tick_params(length=0, labeltop=True, labelbottom=False, top=False, bottom=False, labelcolor=ENCRE)
    ax.set_xticks(np.arange(len(colonnes) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(lignes) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for cote in ax.spines.values():
        cote.set_visible(False)


def familles():
    """Rappel par famille et par modèle (épreuve B, budget d'une fausse alerte par heure), moyenne des tirages."""
    b = lire("test_B")
    noms = [n for n in NOMS if n != "plancher"]
    presentes = list(b["xgboost"][0]["budget"]["familles"])
    rappel = np.array([[np.mean([e["budget"]["familles"][f][0] / e["budget"]["familles"][f][1] for e in b[n]]) for n in noms] for f in presentes])
    effectif = {f: b["xgboost"][0]["budget"]["familles"][f][1] for f in presentes}

    def texte(v: float) -> str:
        t = 100 * v
        return "100" if v == 1 else virgule(min(t, 99.9), 1) if t > 0.05 else "0" if v == 0 else "< 0,1"
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.1))
    carte(ax, rappel, [[texte(v) for v in ligne] for ligne in rappel], [f"{f} ({milliers(effectif[f])})" for f in presentes],
          ["Régression\nlogistique", "Arbre", "Forêt\naléatoire", "XGBoost", "Réseau de\nneurones", "Isolation\nForest", "Auto-\nencodeur"], taille=8)
    return fig


def courbe():
    """Part d'attaques manquées selon le nombre de fausses alertes par heure (épreuve B, premier tirage) : un cadre par modèle, XGBoost en repère."""
    b = lire("test_B")
    autres = ["foret", "arbre", "neurones", "logistique", "autoencodeur", "isolation"]
    fig, axes = plt.subplots(2, 3, figsize=(LARGEUR, 3.9), sharex=True, sharey=True)
    for ax, n in zip(axes.flat, autres):
        for nom, c, e in (("xgboost", ENCRE, 1.4), (n, ORANGE, 2.2)):
            x, y = np.array(b[nom][0]["courbe"]).T
            garde = (x > 0) & (x <= 2e4) & (y < 1)
            ax.plot(x[garde], 1 - y[garde], color=c, linewidth=e)
        ax.axvline(1, color=GRIS, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.set(xscale="log", yscale="log")
        ax.set_title(NOMS[n], color=ENCRE)
        axe_log(ax.xaxis)
        ax.set_xticks([0.1, 1, 10, 100, 1_000, 10_000])
        ax.yaxis.set_major_formatter(FuncFormatter(pour_cent))
        ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(axis="both")
    fig.supxlabel("Fausses alertes par heure", color=GRIS, fontsize=plt.rcParams["axes.labelsize"])
    fig.supylabel("Part des attaques manquées", color=GRIS, fontsize=plt.rcParams["axes.labelsize"])
    traits = [plt.Line2D([], [], color=ORANGE, linewidth=2.2), plt.Line2D([], [], color=ENCRE, linewidth=1.4), plt.Line2D([], [], color=GRIS, linewidth=0.8, linestyle=(0, (4, 3)))]
    fig.legend(traits, ["modèle du cadre", "XGBoost", "budget d'une fausse alerte par heure"], loc="outside upper left", ncols=3, handlelength=1.6)
    return fig


def confusion():
    """Matrice de confusion de XGBoost (épreuve B, premier tirage) : vraie famille en ligne, famille rendue en colonne."""
    c = np.array(lire("test_B")["xgboost"][0]["confusion"], float)
    part = c / np.maximum(c.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(LARGEUR, 3.5))
    carte(ax, part, [[milliers(v) if v else "" for v in ligne] for ligne in c], CLASSES, CLASSES, pente=35)
    ax.set_ylabel("Vraie famille")
    ax.set_xlabel("Famille annoncée", labelpad=6)
    ax.xaxis.set_label_position("top")
    return fig


ETAPES = {"reference": "Modèle de départ, seuil 0,5", "seuil": "+ seuil choisi par un budget", "difficiles": "+ exemples difficiles plus lourds",
          "avis": "+ deuxième avis", "regroupement": "+ regroupement sur 60 s"}


def leviers():
    """Fausses alertes par heure et attaques manquées, levier après levier."""
    t = lire("test_leviers")
    graines = list(t)
    fig, (g, d) = plt.subplots(1, 2, figsize=(LARGEUR, 2.5), sharey=True, width_ratios=(1.35, 1))
    for i, e in enumerate(ETAPES):
        y = len(ETAPES) - 1 - i
        fausses = [t[k]["avis"]["groupees_par_heure"] if e == "regroupement" else t[k][e]["fausses_par_heure"] for k in graines]
        manquees = [t[k]["avis" if e == "regroupement" else e]["manquees"] for k in graines]
        for ax, v, c, dec in ((g, fausses, BLEU, 2), (d, manquees, ORANGE, 0)):
            ax.barh(y, v[0], height=0.5, color=c)
            ax.scatter(v[1:], [y] * (len(v) - 1), s=20, color=ENCRE, edgecolor="white", linewidth=0.9, zorder=3)
            ax.text(1, y, virgule(v[0], dec) if dec else milliers(v[0]), transform=ax.get_yaxis_transform(), ha="right", va="center")
    g.set_yticks(range(len(ETAPES)), list(ETAPES.values())[::-1])
    for ax, titre in ((g, "Fausses alertes par heure"), (d, "Attaques manquées")):
        ax.set_title(titre, color=GRIS)
        ax.set_xlim(0, ax.get_xlim()[1] * 1.22)
        ax.grid(axis="x")
    g.xaxis.set_major_formatter(FuncFormatter(lambda v, _: virgule(v, 1) if v else "0"))
    d.xaxis.set_major_formatter(FuncFormatter(lambda v, _: milliers(v)))
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=GRIS), plt.Line2D([], [], marker="o", color=ENCRE, linestyle="", markersize=5)],
               ["premier tirage, celui du critère", "deux autres tirages"], loc="outside lower right", ncols=2, handlelength=1)
    return fig


def jamais_vue():
    """Épreuve C : une famille retirée de l'entraînement, puis cherchée."""
    c, b = lire("test_C"), lire("test_B")
    fams = list(c["xgboost"])[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(LARGEUR, 4.1), sharey=True)
    bas, haut = bornes_un_pour_cent(c)
    for ax, point, titre in ((axes[0], "budget", "1 fausse alerte par heure"), (axes[1], "un_pour_cent", f"1 % du trafic normal signalé\n({bas} à {haut} fausses alertes par heure)")):
        for i, f in enumerate(fams):
            if point == "budget":
                k, n = b["xgboost"][0]["budget"]["familles"][f][:2]
                ax.scatter(k / n, i + 0.3, s=26, facecolor="white", edgecolor=ENCRE, linewidth=1.3, zorder=3)
            for nom, couleur, dy in (("xgboost", ORANGE, 0.1), ("foret", JAUNE, -0.1), ("autoencodeur", VIOLET, -0.3)):
                p = c[nom][f][point]
                ax.scatter(p["trouvees"] / p["n"], i + dy, s=26, color=couleur, edgecolor="white", linewidth=0.8, zorder=3)
        ax.set(xlim=(-0.04, 1.04), xticks=[0, 0.25, 0.5, 0.75, 1])
        ax.set_title(titre, color=GRIS)
        ax.xaxis.set_major_formatter(FuncFormatter(pour_cent))
        ax.grid(axis="x")
        ax.grid(visible=False, axis="y")
        for i in range(len(fams) - 1):  # un trait entre deux familles, les quatre points d'une famille se lisent ensemble
            ax.axhline(i + 0.5, color=GRILLE, linewidth=0.6, zorder=1)
        ax.set_ylim(-0.6, len(fams) - 0.4)
    n = {f: c["xgboost"][f]["budget"]["n"] for f in fams}
    axes[0].set_yticks(range(len(fams)), [f"{f} ({milliers(n[f])})" for f in fams])
    fig.supxlabel("Part des flux de la famille signalés", color=GRIS, fontsize=plt.rcParams["axes.labelsize"])
    poignees = [plt.Line2D([], [], marker="o", linestyle="", markersize=5, markerfacecolor="white", markeredgecolor=ENCRE)]
    poignees += [plt.Line2D([], [], marker="o", linestyle="", markersize=5, color=x) for x in (ORANGE, JAUNE, VIOLET)]
    fig.legend(poignees, ["XGBoost, famille apprise", "XGBoost, jamais vue", "forêt, jamais vue", "auto-encodeur"], loc="outside upper left", ncols=4, handlelength=0.8, columnspacing=1.3)
    return fig


def importance():
    """Les dix variables qui pèsent le plus dans les décisions de XGBoost."""
    m = lire("importance")["moyenne"]
    noms = sorted(m, key=m.get)[-10:]
    fig, ax = plt.subplots(figsize=(LARGEUR, 2.7))
    ax.barh(range(len(noms)), [m[n] for n in noms], height=0.6, color=BLEU)
    for i, n in enumerate(noms):
        ax.annotate(pour_cent(round(m[n], 3)), (m[n], i), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(noms)), [LIBELLES[n][0] for n in noms])
    ax.set_xlim(0, max(m.values()) * 1.12)
    ax.xaxis.set_major_formatter(FuncFormatter(pour_cent))
    ax.set_title("Part moyenne dans la décision", color=GRIS)
    ax.grid(axis="x")
    return fig


FIGURES = [taux_de_base, classes, chronologie, profils, decoupage, comparaison, familles, courbe, confusion, leviers, jamais_vue, importance]


def main(argv: list[str]) -> None:
    SORTIE.mkdir(parents=True, exist_ok=True)
    for f in FIGURES:
        if argv and f.__name__ not in argv:
            continue
        try:
            fig = f()
        except FileNotFoundError as e:
            print(f"{f.__name__} : pas encore de {e.filename}")
            continue
        fig.savefig(SORTIE / f"{f.__name__}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"{f.__name__}.pdf")


if __name__ == "__main__":
    main(sys.argv[1:])

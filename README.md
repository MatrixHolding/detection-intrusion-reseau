# Détection d'intrusion réseau par Machine Learning

Sujet 8. Une capture réseau entre, une liste d'alertes expliquées sort. L'application tourne sur la machine et n'envoie rien ailleurs.

## Ouvrir le projet

Il marche sous Windows, sous Linux et sur les Mac à puce Apple (macOS 14 ou plus récent). Il n'y a que `uv` à installer : il s'occupe de Python et des bibliothèques.

**1. Installer [uv](https://docs.astral.sh/uv/)**, puis fermer et rouvrir le terminal.

Windows, dans PowerShell :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Mac ou Linux :

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Prendre le projet.**

```sh
git clone https://github.com/MatrixHolding/detection-intrusion-reseau.git
cd detection-intrusion-reseau
```

Sans git : bouton vert « Code », puis « Download ZIP ». Déplier le fichier et ouvrir un terminal dans le dossier (sous Windows, clic droit puis « Ouvrir dans le terminal »).

**3. Lancer.**

```sh
uv run --frozen ids servir
```

La première fois, il faut télécharger environ 400 Mo (2 Go une fois installés), puis attendre jusqu'à une minute. Quand « La page est prête » s'affiche, ouvrir http://127.0.0.1:8808 et choisir une capture, par exemple « Balayage ». Ctrl + C arrête l'application.

![La page après l'analyse de la capture « Balayage »](docs/page.png)

Pour recevoir une version plus récente : `git pull` dans le dossier, puis la même commande.

La page propose cinq captures prêtes à analyser, enregistrées dans le labo du projet. On peut aussi y déposer un fichier pcap ou pcapng. Les cinq journées de test, elles, attendent les jeux publics (`make donnees`, plus bas).

La même analyse en ligne de commande :

```sh
uv run --frozen ids detecter labo/captures/balayage.pcap          # code 0 rien à signaler, 1 alertes, 3 capture illisible
sudo tcpdump -i en0 -U -w - | uv run --frozen ids ecouter -       # trafic en direct, Mac et Linux ; seul tcpdump a les droits
```

La page prend un fichier de 1 Go au plus. `ids detecter` accepte plus gros, jusqu'à 600 000 flux. Au-delà il refuse le fichier, et `ids ecouter grosse.pcap` le lit petit à petit, sans remplir la mémoire.

Les tests, dont ceux dans un vrai navigateur :

```sh
uv run --frozen playwright install chromium
uv run --frozen pytest
```

Sous Linux, ajouter `--with-deps` à la première commande ; un système réduit au minimum demande aussi le paquet `libatomic1`.

## Refaire les calculs

Avec `make`, sous Mac ou Linux. Sous Windows, les commandes sont écrites dans le `Makefile` ; y remplacer `.venv/bin/python` par `uv run --frozen python`.

```sh
make installer     # l'environnement et le navigateur des tests
make donnees       # télécharge les jeux publics (1 Go sur le disque) et contrôle empreintes et effectifs
make tests         # tous les tests, dont ceux dans un vrai navigateur
make uat           # les contrôles d'acceptation U1 à U10
make entrainer     # refait tous les modèles, plusieurs heures
make evaluer       # ouvre le test et le relit une seconde fois
make labo          # rejoue les essais dans un réseau Docker fermé
make captures      # refait les images de la page pour le rapport
```

Ces commandes réécrivent des fichiers de `resultats/`. Avant un `git pull`, `git checkout -- resultats` remet ceux du dépôt.

`resultats/ouvertures.json` garde l'empreinte des modèles et du critère de réussite au moment où le test a été ouvert. Après `make entrainer`, l'évaluation refuse donc les nouveaux modèles. Pour les juger quand même, effacer ce fichier : on repart alors d'un test déjà vu.

Sur une même machine, deux entraînements de même tirage donnent les mêmes chiffres. Un autre processeur arrondit autrement et rend des modèles un peu différents.

Le rapport est à part. Avec ses sources dans un dossier `rapport/`, `make rapport` le régénère (il faut [Tectonic](https://tectonic-typesetting.github.io)). Sans ce dossier, les contrôles U1 et U8 rendent « non mesuré ».

## Ce qu'il y a dans le dossier

| Dossier | Contenu |
|---|---|
| `ids/` | le programme : lecture des captures, flux, variables, modèles, mesures, application |
| `web/` | la page |
| `labo/` | le réseau d'essai Docker et ses captures |
| `modele/` | le modèle de l'application et son réglage |
| `modeles/` | tous les modèles évalués |
| `resultats/` | les mesures, dont celles du rapport (`resultats.json`) |
| `tests/`, `uat/` | les tests, les erreurs injectées exprès, les contrôles d'acceptation |

## Données

CIC-IDS2017 et CSE-CIC-IDS2018 dans la version corrigée de Liu et al. (2022), NSL-KDD, UNSW-NB15. Elles ne sont pas dans le projet : leurs conditions n'autorisent pas clairement une redistribution. `ids/donnees.py` donne les adresses et les empreintes attendues.

## Limites

Le modèle a appris sur un seul réseau, celui de CIC-IDS2017. Sur un autre, il manque des attaques qu'il trouve d'habitude ; les captures du labo le montrent. C'est un travail d'étude, pas un produit de sécurité.

# Sujet 8 : détection d'intrusion réseau par Machine Learning
PY := .venv/bin/python -W ignore
SUPERVISES := logistique arbre foret xgboost neurones
TOUS := plancher $(SUPERVISES) isolation autoencodeur
PARTIES := A B leviers C D variantes

.PHONY: aide installer donnees entrainer evaluer tests demo labo uat captures rapport livrer

aide:
	@echo "make installer   crée l'environnement Python et installe le navigateur des tests"
	@echo "make donnees     télécharge et contrôle les jeux (1 Go sur le disque)"
	@echo "make tests       lance tous les tests"
	@echo "make demo        ouvre l'application sur http://127.0.0.1:8808"
	@echo "make uat         passe les dix contrôles d'acceptation"
	@echo "make captures    refait les images de la page pour le rapport (après « make donnees »)"
	@echo "make rapport     recalcule les chiffres et les figures, puis compile le PDF"
	@echo "make entrainer   refait tous les modèles (plusieurs heures), puis « make evaluer »"
	@echo "make labo        rejoue les essais dans le labo Docker"

installer:
	uv sync --frozen
	.venv/bin/playwright install chromium

donnees:
	$(PY) -m ids.donnees
	$(PY) -m ids.rejeu

# Réglage sur la validation de l'épreuve B, puis les trois tirages, l'épreuve A et les modèles des épreuves C et des variantes.
entrainer:
	$(PY) -m ids.entrainer regler B $(TOUS)
	$(PY) -m ids.entrainer graines B $(TOUS)
	$(PY) -m ids.entrainer toutes A $(TOUS)
	$(PY) -m ids.leviers difficiles
	$(PY) -m ids.leviers regler
	$(PY) -m ids.epreuves variantes
	$(PY) -m ids.epreuves jamais-vue xgboost foret

# Le test s'ouvre ici. La seconde passe relit tout et compte les écarts : zéro attendu.
evaluer:
	$(PY) -m ids.evaluer $(PARTIES)
	$(PY) -m ids.evaluer verifier $(PARTIES)
	$(PY) -m ids.bancs
	$(PY) -m ids.analyse
	$(PY) -m ids.importance
	$(PY) -m ids.erreurs
	$(PY) -m ids.transfert
	$(PY) -m ids.assembler
	$(PY) -m ids.rejeu
	$(PY) labo/mesurer.py

tests:
	$(PY) -m pytest

demo:
	.venv/bin/ids servir

labo:
	$(PY) labo/capturer.py
	$(PY) labo/mesurer.py

uat:
	$(PY) uat/uat.py

captures:
	$(PY) uat/captures.py

rapport:
	$(PY) -m ids.chiffres
	$(PY) -m ids.figures
	cd rapport && tectonic -X compile main.tex
	mv rapport/main.pdf rapport/rapport.pdf

livrer:
	$(PY) uat/livrer.py

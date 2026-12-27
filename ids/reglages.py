"""Les huit modèles comparés et leurs réglages essayés. Sans bibliothèque lourde : tout le projet peut le lire vite."""

NOMS = {
    "plancher": "Classe majoritaire", "logistique": "Régression logistique", "arbre": "Arbre de décision",
    "foret": "Forêt aléatoire", "xgboost": "XGBoost", "neurones": "Réseau de neurones",
    "isolation": "Isolation Forest", "autoencodeur": "Auto-encodeur",
}

# Grilles volontairement courtes : le réglage se fait sur la validation, jamais sur le test.
GRILLES = {
    "logistique": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
    "arbre": [{"max_depth": 10}, {"max_depth": 20}, {"max_depth": None}],
    "foret": [{"min_samples_leaf": 1}, {"min_samples_leaf": 5}],
    "xgboost": [{"profondeur": 6}, {"profondeur": 10}],
    "neurones": [{"couches": (128, 64)}, {"couches": (256, 128, 64)}],
    "isolation": [{"echantillon": 256}, {"echantillon": 4096}],
    "autoencodeur": [{"goulot": 8}, {"goulot": 16}],
}

GRAINES = (0, 1, 2)

# Leviers contre les fausses alertes
BUDGET = 1.0            # fausses alertes par heure laissées à l'analyste, avant regroupement
SCORE_DIFFICILE = 0.05  # un normal noté au-dessus par un modèle qui ne l'a jamais vu est « difficile »
POIDS = (5, 20)
PLIS = 3

"""Les nombres du rapport : leur écriture ne doit jamais embellir une mesure."""

import copy
import os

import pytest

from ids import chiffres
from ids.chiffres import nombre, pourcent, proche


@pytest.mark.parametrize("v, ecrit", [(0, "0"), (2, "2"), (0.6, "0,60"), (58.44, "58,4"), (377.2, "377"), (316515, r"316\,515"), (-1.5, r"\ensuremath{-}1,50")])
def test_un_nombre_s_ecrit_a_la_francaise(v, ecrit):
    assert nombre(v) == ecrit


def test_cent_et_zero_ne_s_ecrivent_que_s_ils_sont_exacts():
    assert pourcent(1) == "100" and pourcent(0) == "0"
    assert pourcent(0.99998) == "99,998" and pourcent(0.00001) == "0,001"
    assert pourcent(0.9973) == "99,73" and pourcent(0.5) == "50,00"


def test_un_f1_presque_parfait_garde_ses_decimales():
    assert proche(1, 4) == "1,0000" and proche(0.99995, 4) == "0,99995" and proche(0.99858, 4) == "0,9986"


def test_un_tableau_trace_un_filet_pour_une_ligne_vide(tmp_path, monkeypatch):
    (tmp_path / "tableaux").mkdir()
    monkeypatch.setattr(chiffres, "RAPPORT", tmp_path)
    chiffres.tableau("t", "Lr", ["A", "B"], [["a", "1"], [], ["b", "2"]])
    lignes = (tmp_path / "tableaux" / "t.tex").read_text(encoding="utf-8").split("\n")
    assert lignes[lignes.index(r"a & 1 \\") + 1] == r"\midrule" and r"\begin{tabularx}{\linewidth}{@{}Lr@{}}" in lignes


def test_un_fichier_du_rapport_n_est_reecrit_que_s_il_change(tmp_path):
    """Sa date dit alors quand un chiffre a changé, et le contrôle du rapport peut la comparer à celle du PDF."""
    f = tmp_path / "chiffres.tex"
    chiffres.ecrire(f, "a")
    os.utime(f, (1, 1))
    chiffres.ecrire(f, "a")
    assert f.stat().st_mtime == 1
    chiffres.ecrire(f, "b")
    assert f.read_text(encoding="utf-8") == "b" and f.stat().st_mtime > 1


@pytest.fixture
def essais():
    """Un système qui tient les quatre conditions : 20 fausses alertes deviennent 8, 5 attaques perdues sur 1 000."""
    familles = {"DoS": [900, 1000], "Web": [5, 10]}
    avant = {"rappel": 0.99, "rappel_par_famille": familles}
    apres = {"rappel": 0.985, "rappel_par_famille": {"DoS": [895, 1000], "Web": [0, 10]}, "rapport_groupes": [2.4, 1.2, 5.0]}
    critere = {"graine_jugee": 0, "rapport_min": 2, "borne_basse_95_min": 1, "perte_de_rappel_max": 0.01, "famille_effectif_min": 100, "famille_perte_max": 0.05}
    return {"0": {"reference": avant, "avis": apres}}, critere


def test_le_critere_tenu_puis_chaque_condition_manquee(essais):
    t, c = essais
    assert [x[3] for x in chiffres.juger_critere(t, c)] == [True] * 4
    for rang, change in enumerate((lambda a: a.update(rapport_groupes=[1.99, 1.2, 5]), lambda a: a.update(rapport_groupes=[2.4, 1.0, 5]),
                                   lambda a: a.update(rappel=0.979), lambda a: a["rappel_par_famille"].update(DoS=[840, 1000]))):
        u = copy.deepcopy(t)
        change(u["0"]["avis"])
        assert [x[3] for x in chiffres.juger_critere(u, c)] == [i != rang for i in range(4)]


def test_une_famille_trop_petite_ne_compte_pas_dans_le_critere(essais):
    assert set(chiffres.pertes_par_famille(essais[0]["0"]["reference"], essais[0]["0"]["avis"], 100)) == {"DoS"}


def test_les_bornes_du_un_pour_cent_encadrent_tous_les_modeles():
    c = {"xgboost": {"DoS": {"un_pour_cent": {"fausses_par_heure": 191}}, "Web": {"un_pour_cent": {"fausses_par_heure": 402.5}}}}
    assert chiffres.bornes_un_pour_cent(c) == (190, 410)


def test_les_nombres_du_resume_anglais(monkeypatch):
    monkeypatch.setattr(chiffres, "valeurs", {k: v for k, v in zip(
        ("variablesRetenues", "B-xgboost-rappel", "B-xgboost-fausses", "B-logistique-fausses", "faussesAvant", "faussesApres", "testBheures"),
        ("72", "99,73", "0,60", r"1\,068,5", "3", "2", "8,4"))})
    chiffres.anglais()
    assert chiffres.valeurs["en-B-xgboost-rappel"] == "99.73" and chiffres.valeurs["en-B-logistique-fausses"] == "1,068.5"


def test_le_controle_du_rapport_voit_un_chiffre_tape(tmp_path, monkeypatch):
    """Un nombre mesuré passe par \\val ; une année ou le nom d'un jeu s'écrivent tels quels."""
    monkeypatch.syspath_prepend(str(chiffres.RACINE / "uat"))
    import rapport
    (tmp_path / "sections").mkdir()
    (tmp_path / "sections" / "x.tex").write_text("En 2017, CIC-IDS2017 compte \\val{flux}~flux.\nOn en trouve 97,3~\\% (% 12 en commentaire)\nsoit \\src{12} de plus, \\val[lettres]{absente1}.\n", encoding="utf-8")
    (tmp_path / "resultats").mkdir()
    (tmp_path / "resultats" / "resultats.json").write_text('{"flux": {}}', encoding="utf-8")  # une copie neuve n'a pas encore de résultats
    monkeypatch.setattr(rapport, "RAPPORT", tmp_path)
    monkeypatch.setattr(rapport, "RACINE", tmp_path)
    assert [t.split(" ")[0] for t in rapport.chiffres_tapes()] == ["x.tex:2"]
    assert "absente1" in rapport.cles_inconnues()

"""Figures du rapport : l'écriture des axes, et chaque figure citée a sa fonction."""

import re

import pytest

from ids.donnees import RACINE

if not (RACINE / "rapport" / "polices").exists():
    pytest.skip("le dossier du rapport est livré à part", allow_module_level=True)

from ids import figures  # noqa: E402


def test_les_axes_logarithmiques_s_ecrivent_en_clair():
    assert [figures.puissance(v) for v in (10_000, 1, 0.1, 0.001)] == ["10\u00a0000", "1", "0,1", "0,001"]


def test_l_heure_est_celle_du_laboratoire_d_origine():
    h = figures.heure(1_499_083_200_000_000)  # lundi 3 juillet 2017, 12 h en temps universel
    assert (h.year, h.month, h.day, h.hour) == (2017, 7, 3, 9)


def test_chaque_figure_citee_est_dessinee_par_le_projet():
    texte = "".join(f.read_text(encoding="utf-8") for f in (RACINE / "rapport" / "sections").glob("*.tex"))
    citees = set(re.findall(r"figures/([a-z_]+)\.pdf", texte))
    assert citees and citees <= {f.__name__ for f in figures.FIGURES}
    assert all((figures.SORTIE / f"{n}.pdf").exists() for n in citees)


@pytest.mark.parametrize("nom", ["taux_de_base", "confusion", "leviers", "jamais_vue"])
def test_une_figure_se_dessine_depuis_les_resultats(nom):
    fig = getattr(figures, nom)()
    assert fig.axes
    figures.plt.close(fig)

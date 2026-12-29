"""Figures in a brief must be in the source. See regwatch.agent.figures."""

from __future__ import annotations

import pytest

from regwatch.agent.figures import article_sections, figures, spelled, ungrounded_figures

ANNEX = "Frigoristas navales. Maquinistas navales. Plazo de quince días. 1 de marzo de 2027."


def test_a_count_the_model_made_is_caught():
    """The first real run: a catalogue of 27 occupations became '29', then '24'."""
    assert ungrounded_figures("It lists 29 occupations [BOE-A-2026-25347].", ANNEX) == ["29"]


def test_a_figure_the_source_states_passes():
    assert ungrounded_figures("Effective 1 March 2027 [BOE-A-2026-25445].", ANNEX) == []


def test_a_number_the_source_spells_out_passes_in_digits():
    """'quince días' is rightly '15 days' in an English brief."""
    assert ungrounded_figures("Clients have 15 days to reply.", ANNEX) == []


def test_the_citation_in_brackets_is_not_a_figure():
    assert ungrounded_figures("A change [BOE-A-2026-25445].", "A change.") == []


@pytest.mark.parametrize(
    ("brief", "source"),
    [
        ("EUR 8,280.23 is transferred.", "se transfiere la cantidad de 8.280,23 euros"),
        ("From 5 December.", "desde el 05/12/2026"),
        ("For Q4 2026.", "4.º trimestre 2026"),
        ("In the fourth quarter.", "cuarto trimestre"),
    ],
)
def test_the_same_figure_written_another_way_passes(brief, source):
    assert ungrounded_figures(brief, source) == []


def test_figures_and_spelled_numbers_are_read_as_digits():
    assert figures("8.280,23 and 05 and 2027") == {"828023", "5", "2027"}
    assert spelled("En el plazo de Quince días, el segundo") == {"15", "2"}


# Real wording from BOE-A-2026-5121. Its briefs wrote "article 5.1", rightly, and
# were dropped on 2026-12-26 for a figure of 51 the source does not have.
DELEGATION = "las situaciones previstas en el apartado 1 del artículo 5 del citado reglamento"


@pytest.mark.parametrize(
    ("brief", "source"),
    [
        ("Return permits under article 5.1.", DELEGATION),
        ("Return permits under Article 5.1 [BOE-A-2026-5121].", DELEGATION),
        ("Under article 5.1.", "conforme al artículo 5.1 del reglamento"),
        ("Under article 107.1.", "el artículo 107, apartado 1, del Tratado"),
        ("Under article 21.2.", "Having regard to Article 21(2) thereof"),
        ("Under articles 5.1 and 5.2.", "los apartados 1 y 2 del artículo 5"),
        ("Under article 94.1.", "el apartado primero del artículo 94"),
        ("Under articles 5.1, 23.1 and 246.", f"{DELEGATION}, el artículo 23.1 y el artículo 246"),
    ],
)
def test_an_article_section_the_source_names_passes(brief, source):
    assert ungrounded_figures(brief, source) == []


@pytest.mark.parametrize(
    ("brief", "wrong"),
    [
        ("Under article 5.2.", ["5.2"]),  # the wrong section
        ("Under article 6.1.", ["6.1"]),  # the wrong article
        ("Under article 1.5.", ["1.5"]),  # the two swapped
        ("It lists 51 occupations.", ["51"]),  # a count is not article 5.1
        ("Under article 5.1, within 30 days.", ["30"]),  # the rest is still read
        ("Under articles 5.1 and 23.1.", ["23.1"]),
        ("A fee of 5.10 euros.", ["510"]),
    ],
)
def test_an_article_section_or_figure_the_source_does_not_have_is_caught(brief, wrong):
    assert ungrounded_figures(brief, DELEGATION) == wrong


def test_article_sections_are_read_in_every_form():
    assert article_sections("artículo 5.1; Article 21(2); apartados 1 y 3 del artículo 7") == {
        "5.1",
        "21.2",
        "7.1",
        "7.3",
    }

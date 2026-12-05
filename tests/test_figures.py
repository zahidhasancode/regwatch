"""Figures in a brief must be in the source. See regwatch.agent.figures."""

from __future__ import annotations

import pytest

from regwatch.agent.figures import figures, spelled, ungrounded_figures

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

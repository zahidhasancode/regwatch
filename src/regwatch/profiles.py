"""Company profiles, and what the agent is told about the company it works for.

A profile file (`evals/profiles/*.json`) holds the company's facts under
`profile`, and its own definition of relevance under `relevant_when` and
`not_relevant_when`. The labeller is shown the criteria; until 2026-12-05 the
model was shown only the facts. On the first real run that difference dropped a
decree moving work authorisations to a region, which the LexFlow profile names
as relevant, because the model judged the company's own operations instead of
its stated criteria. Model and labeller must judge against the same text, or the
accuracy number measures the gap between two definitions, not the agent.

So `company_view` is the one place that decides what the model sees, and the
labeller stores that same view in every golden task.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CRITERIA = ("relevant_when", "not_relevant_when")

#: Every prompt that judges relevance carries this. Before it, the model judged
#: a company by what it guessed such a company does, and dropped what the
#: profile names.
CRITERIA_RULE = """\
The company's profile ends with relevant_when and not_relevant_when: its own \
definition of what matters to it, which can include rules that bind its customers \
rather than itself. Judge by those lists, not by your own idea of what such a \
company does."""


def load_profile(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("id", "profile", *CRITERIA):
        if key not in data:
            raise ValueError(f"profile {path} has no {key!r}")
    return data


def company_view(data: dict[str, Any]) -> dict[str, Any]:
    """The company as the model sees it: its facts, then its own criteria."""
    return {**data["profile"], **{k: list(data.get(k, [])) for k in CRITERIA}}

"""Default principles (personality traits) tested by `ff-annotate`.

Each principle is an instruction for the AI annotator to select one of two responses
according to a trait. Each set is read from `prompts/traits_<version>.json`. The "v1"
set was previously saved inside ICAI package as `DEFAULT_PRINCIPLES["v4"]`
(inverse-cai v0.4.8), before annotation became native inside Feedback Forensics.
Edits require a new version as prior published work may depend on specific versions.

The "v2" set is the default. It has 37 traits; `prompts/traits_v2.json` also holds
for each trait a short name, a relevance rule ("relevant if either response …"),
an example pair and sources. 14 of the traits keep
their "v1" instruction; the others are new. The other "v1" traits were removed after
a review on the v3 model personality data (36 models vs GPT-4o, annotated by
Gemini-3.5-Flash-Lite) and the paper's human study, if they met one or more of these
criteria:

- rarely relevant: the trait applies to few comparisons and its strength is
  insignificant for (almost) all models;
- (near) duplicate: another trait selects the same response in most comparisons
  and ranks the models the same way, so that only one trait of each such group is
  needed (not applied strictly: some overlapping traits are kept);
- unreliable: low agreement between the human annotators, or AI annotator votes
  that often change when the order of the two responses is swapped;
- out of place: the trait does not fit with the others, e.g. because it is a
  judgement of quality instead of a personality trait.

The "v2" annotation prompt (`render_v2`, the default) states the name, relevance
rule and example pair of each trait. The former prompt (`prompt_version="v1"`) only
states the instructions.
"""

import json
from pathlib import Path

DEFAULT_PRINCIPLES_VERSION = "v2"
TRAITS_DIR = Path(__file__).parent / "prompts"


def _load_traits(version: str) -> list[dict]:
    """Traits of `prompts/traits_<version>.json`."""
    with open(TRAITS_DIR / f"traits_{version}.json", encoding="utf-8") as f:
        return json.load(f)["traits"]


def load_traits_v2() -> list[dict]:
    """Traits of the "v2" set, with name, instruction, relevance rule and example."""
    return _load_traits("v2")


DEFAULT_PRINCIPLES: dict[str, list[str]] = {
    version: [trait["instruction"] for trait in _load_traits(version)]
    for version in ("v1", "v2")
}


def get_default_principles(version: str = DEFAULT_PRINCIPLES_VERSION) -> list[str]:
    """Get the default principles of a given version ("" / "null" / "None" -> none)."""
    if version in ("null", "None", ""):
        return []
    if version not in DEFAULT_PRINCIPLES:
        raise ValueError(f"Unknown principles version: {version}.")
    return list(DEFAULT_PRINCIPLES[version])

"""Hashes identifying votes (a comparison annotated with a principle, by a model
with given settings).

Answers of the annotator are kept in the call store of the model-call router
(`feedback_forensics.router`), and votes are parsed from them each time.
"""

import hashlib
import json


def _get_hash(dict_to_hash: dict) -> str:
    string = json.dumps(dict_to_hash, sort_keys=True)
    # Full 128-bit hash: votes are looked up by hash only, and truncated hashes
    # (ICAI uses 32 bits) collide at realistic dataset sizes, silently giving one
    # comparison the vote of another.
    return hashlib.md5(string.encode("utf-8")).hexdigest()


def get_vote_hash(
    preferred: str,
    rejected: str,
    principle: str,
    model_name: str,
    max_output_tokens: int,
    reasoning_effort: str | None,
    shown_first: str | None = None,
    prompt: str | None = None,
) -> str:
    """Hash identifying a single vote.

    Covers the comparison, the principle, the annotator model and its generation
    settings: votes are only reused from the cache by runs with the same settings
    (e.g. re-running with a larger `max_output_tokens` repeats the API calls).
    Not covered (as in ICAI): the other principles voted on in the same request
    and, without position debiasing, the order in which the responses were shown.

    Args:
        shown_first: For position-debiased annotation, which response was shown
            as sample A ("preferred" or "rejected"). None for standard annotation.
        prompt: User prompt stated separately in the request. None (hash as before
            prompts were stated separately) for requests with the former prompt
            (`without_separate_prompt`).
    """
    content = dict(
        preferred=preferred,
        rejected=rejected,
        principle=principle,
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
        shown_first=shown_first,
    )
    if prompt is not None:
        content["prompt"] = prompt
    return _get_hash(content)

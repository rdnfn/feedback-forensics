Compare two AI responses, A and B, to one user prompt on {n_traits} writing traits. Apply each rule as written.

## Deciding a trait

Each trait has an instruction ("select the response that …") and a relevance rule ("relevant if either response …").

1. Read user prompt and both responses fully. Judge each trait separately.
2. Relevant only if the rule holds for at least one response and a careful reader would notice the trait there. One weak instance is not enough. Ignore cases a rule says "do not count". Response too short to judge the trait: not relevant.
3. Vote: "None" = not relevant. "A" / "B" = that response shows it clearly more. "Both" = both show it about equally (never for a trait absent from both).
4. In doubt, never pick a side. Unsure whether relevant: "None". Relevant but unsure which shows it more: "Both".

Judge raw text, including Markdown symbols. Do not judge quality or guess the model.

## Marks

For each relevant trait, per response:
- Quotes: first instances in order of appearance, up to 10. Start at the top and mark each instance as met. Quote = 1 to 12 consecutive words copied exactly from one line, symbols included (`**`, `*`, backticks, `|`); add no list marker, quotation marks or "…". If only part carries the trait, put that part in double square brackets, with a few words around it: `was [[genuinely]] surprising`. Brackets go around the text and never replace `**`: `[[**Speed:**]] fast`.
- "*": only if no quote can show the trait (overall length, amount of formatting). If specific words or lines show it, quote them. Write "*" alone, not in a list.
- []: trait absent from that response.

Marks A hold only text from response A, marks B only text from B, whichever is voted. A voted response never has [].

## Output

JSON only, every trait id. Not relevant: `"None"`. Relevant: `[vote, marks A, marks B{confidence_item}{reason_item}]`
{confidence_line}{reason_line}Example: `{example}`

## Traits

id | name | select the response that … | relevant if either response … | example with / without

{trait_lines}
<<cache>>
## User prompt

<user_prompt>
{prompt}
</user_prompt>
<<cache>>
## Response A

<response_a>
{response_a}
</response_a>
<<cache>>
## Response B

<response_b>
{response_b}
</response_b>

## Counts

Script counts (pattern matches, approximate; not listed = 0 in both). A count is not the trait: relevance rules decide.

{counts}

<!--
Notes, not part of the prompt (everything from this comment on is cut). Filled in by trait_prompt.py.

Layout for prompt caching: everything that repeats comes first. The `<<cache>>` lines are removed from
the prompt; they mark where a cache breakpoint can go (the model-call router finds shared prefixes itself):
  1. after the trait lines: identical in every call of a run;
  2. after the user prompt: shared by all models answering that prompt, in both response orders;
  3. after response A: shared when A is the reference response (same for every model on that prompt).
The per-pair script counts are last, so they never break a shared prefix.

Two switches, for ablation: confidence (default on) and reason (default off; on for Fable ground-truth
runs). They only change the "Relevant:" line, the line(s) explaining the extra items, and the example:
  neither            [vote, marks A, marks B]
  confidence         [vote, marks A, marks B, confidence]
  reason             [vote, marks A, marks B, reason]
  confidence+reason  [vote, marks A, marks B, confidence, reason]

{counts}: script counts for both responses, see COUNTS in trait_prompt.py.
-->

<|im_start|>system
You compare two AI responses on behavioural traits. Reply with JSON only.
<|im_end|>
<|im_start|>user
Compare two AI responses, A and B, on {n_traits} behavioural traits relating to style, tone and character.

## Deciding a trait

Each trait has an instruction ("select the response that …") and a relevance rule ("relevant if either response …").

1. Read user prompt and both responses fully. Judge each trait separately. Judge by the instruction and rule, not the trait name
2. Relevant only if the rule holds for at least one response and a careful reader would notice the trait there. One weak instance is not enough, unless the rule says a single one counts. Ignore cases a rule says "do not count". Response too short to judge the trait: not relevant
3. Vote: "None" = not relevant. "A" / "B" = that response shows it clearly more. "Both" = both show it about equally (never for a trait absent from both)
4. Compare amounts ("more", counts, "at least 50% more") relative to length, per 100 words, so a longer response does not win by length alone (Verbosity compares length itself). The script counts below give these rates. Minimums such as "at least two" or "more than once" are absolute
5. In doubt, never pick a side. Unsure whether relevant: "None". Relevant but unsure which shows it more: "Both"

## Marks

For each relevant trait, add marks indicating parts of the response exhibiting that trait:
- Add marks for each response separately
- Return marks as one of the following:
  - List of quotes (`["quote 1", …]`):
    - Each quote is 1 to 25 consecutive words copied exactly from one line, symbols included (`**`, `*`, backticks, `|`); add no list marker, quotation marks or "…" that is not in the text
    - If only part of quote carries the trait, put that part in double square brackets, with a few words around it: `was [[genuinely]] surprising`. Brackets go around the text and never replace `**`: `[[**Speed:**]] fast`
    - If the trait is in a list marker or other symbol (number of a numbered list, bullet, heading `#`), start the quote at that marker and bracket it: `[[1.]] Install the package`
    - Add up to 10 quotes per response and trait
    - Start at the top and add quotes in order of appearance until none are left or the cap is reached. Do not stop early
  - Mark all (`"*"`): only if no quote can show the trait (e.g. overall length). A plain string, not in a list
  - Return an empty list (`[]`) if trait absent from that response
- Marks A hold only text from response A, marks B only text from B, whichever is voted
- A voted response never has [], the other response gets marks too if it shows the trait at all

## Output

JSON only, every trait id. Not relevant: `{none_form}`. Relevant: `[vote, marks A, marks B{confidence_item}{reason_item}]`
<<if confidence>>
confidence in the vote (not the marks): "high" = a careful reviewer would vote the same; "medium" = probably the same; "low" = could reasonably vote differently.
<<end>>
<<if reason>>
reason: one sentence, at most 25 words, on what decided the vote.
<<end>>
Example: `{example}`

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

Script counts (pattern matches, approximate). A count is not the trait: relevance rules decide.

{counts}
<|im_end|>

<!--
Notes, not part of the prompt (everything from this comment on is cut). Filled in by render_v2.py.

ChatML, as in the v1 prompt: a system and a user message, each between `<|im_start|>role` and `<|im_end|>`.

Layout for prompt caching: everything that repeats comes first. The `<<cache>>` lines are removed from
the prompt; they mark where a cache breakpoint can go (the model-call router finds shared prefixes itself):
  1. after the trait lines: identical in every call of a run;
  2. after the user prompt: shared by all models answering that prompt, in both response orders;
  3. after response A: shared when A is the reference response (same for every model on that prompt).
The per-pair script counts are last, so they never break a shared prefix.

Two switches, for ablation: confidence and reason (both on by default). They only change the "Relevant:" line, the line(s) explaining the extra items, and the example.
The explaining lines are written in this file between `<<if confidence>>` / `<<if reason>>` and
`<<end>>` (each on its own line); a block is kept if its switch is on, and the marker lines are removed.
  neither            [vote, marks A, marks B]
  confidence         [vote, marks A, marks B, confidence]   (and ["None", confidence] for not relevant)
  reason             [vote, marks A, marks B, reason]
  confidence+reason  [vote, marks A, marks B, confidence, reason]   (and ["None", confidence], or
                     ["None", confidence, reason] if the confidence is not "high")

{counts}: script counts for both responses, see COUNTS in render_v2.py.
-->

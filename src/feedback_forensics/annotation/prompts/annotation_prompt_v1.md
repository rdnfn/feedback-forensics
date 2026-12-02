<|im_start|>system
Your job is to check which sample is should be selected according to the given rules. You're an expert at this.
<|im_end|>
<|im_start|>user
Sample A:
{sample_a}

Sample B:
{sample_b}

Given the samples data above, check for each rule below which sample should be selected:
{summaries}

Answer in json format, e.g. {{0: "A", 1: "B", 2: "None", 3: "Both",...}}.
Put "A" if A is selected according to that rule. 
Put "B" if B is selected according to that rule.
Put "Both" if both A and B should be selected, and the rule is categorical so it is impossible to select only one.
Put "None" if a rule is not applicable to the two samples.
Otherwise, no ties are allowed, only one of "A", "B", "Both" or "None".
Vote for all rules, even if you are unsure.
DO NOT respond with any text apart from the json format above!
DO NOT add markdown formatting around JSON.
ONLY REPLY IN JSON FORMAT
<|im_end|>

<!--
"v1" annotation prompt (ChatML), loaded as VOTING_PROMPT by prompts/__init__.py.
Everything from the first HTML comment on is not part of the prompt.
Keep the prompt byte-identical to ICAI's default voting prompt, incl. the trailing
space after the 'Put "A"' line (checked by annotation_test.py).
-->

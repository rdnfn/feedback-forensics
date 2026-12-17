# Notes for developers and coding agents

## Branches

Never push to `main` of `rdnfn/feedback-forensics`, and never open a pull request to it unless the user asks:
push to `staging` only. The user merges `staging` into `main` (`main` accepts changes only through pull requests).
A pipeline change is therefore in `main` only once the user has merged it.

## Website

The public website, https://feedbackforensics.com, is a static site on GitHub Pages, served from the repository
[rdnfn/ff-website](https://github.com/rdnfn/ff-website). That repository holds only built files. Everything
needed to build them is in `scripts/website/` of this repository, except the dataset.

| Path | What it is | In git |
| --- | --- | --- |
| `scripts/website/page.html` | The site: markup, styles and script in one file | yes |
| `scripts/website/config.json` | Model names, families, release dates, logos, trait categories and annotator agreement | yes |
| `scripts/website/copy.json` | Text edits applied on top of `page.html` | yes |
| `scripts/website/icon.svg` | The site's icon; the build draws `favicon.ico` and the home-screen icons from it | yes |
| `scripts/website/build_data.py` | Writes the data files from the dataset's annotations | yes |
| `scripts/website/build_agreement.py` | Writes the annotator agreement into `config.json` from the dataset's agreement check | yes |
| `scripts/website/build_feedback.py` | Writes `data_feedback.js` (human preference pages) from the paper's annotated feedback datasets | yes |
| `scripts/website/data_feedback.js` | Data file written by `build_feedback.py`; kept in git because its inputs are not part of the dataset below | yes |
| `src/feedback_forensics/annotation/prompts/traits_v2.json` | The traits and their sources | yes |
| `scripts/website/build_site.py` | Builds the static site from the files above | yes |
| `scripts/website/data.js`, `data_v1.js`, `examples/`, `responses/`, `game/` | Data files written by `build_data.py` | ignored |
| `forensics-data/` | The dataset ([rdnfn/ff-model-personality](https://huggingface.co/datasets/rdnfn/ff-model-personality) on Hugging Face) | ignored |
| `website/` | Checkout of `rdnfn/ff-website`; the build writes into it | ignored, its own repository |

Set up once:

    gh repo clone rdnfn/ff-website website
    pip install -e ".[dev,website]" && playwright install chromium

Download the dataset (about 1.3 GB: the annotations, prompts and agreement check of `data/v4`, and the annotations
of `data/v2` for the page on the paper's v1 traits):

    hf download rdnfn/ff-model-personality --repo-type dataset --local-dir forensics-data/ff-model-personality \
        --include "data/v4/annotations/*" --include "data/v4/config/*" --include "data/v4/auxiliary/*" \
        --include "data/v2/annotations/*"

Build and publish:

    python scripts/website/build_agreement.py forensics-data/ff-model-personality/data/v4/auxiliary/annotator_agreement_ap.json
    python scripts/website/build_data.py forensics-data/ff-model-personality/data/v4/annotations
    python scripts/website/build_data.py --v1 forensics-data/ff-model-personality/data/v2/annotations   # data_v1.js: the paper's v1 traits
    python scripts/website/build_site.py
    git -C website add -A && git -C website commit -m "Rebuild" && git -C website push

The first three commands write the agreement figures into `config.json` and the data files; they are only needed
again when the dataset or `config.json` changed. No script calls a language model.

The human preference pages (`/human-pref/`) show the paper's analysis of feedback datasets. Their numbers are in
`data_feedback.js`; to write it again from the annotated pairs files named under `feedback` in `config.json`:

    python scripts/website/build_feedback.py data/paper

How the build works:

- `page.html` is one script that draws every page. On its own it runs as a single page with the route in the
  hash (`#model=claude-opus-5`). The build sets `FF_BASE`, which switches the same script to real addresses
  (`/models/claude-opus-5/`).
- The build opens every page once in a headless browser and writes what the script drew into
  `<page>/index.html`, together with the page's title, description and canonical link. Search engines and
  agents that run no JavaScript get the full text; in a browser the script takes over.
- Next to each page it writes `index.md` (the page as Markdown, for language models) and `og.png` (the image shown
  when a link is shared; its font is fetched from Google Fonts, the only network access of the build).
- `/game/` is a guessing game with a button of its own in the menu. It is built like the other pages, but marked
  `noindex` and left out of `sitemap.xml` (`HIDDEN` in `build_site.py`). Its answers come from `game/`, loaded one model at a time.
- The game's leaderboard has no server: a run against a random opponent is posted to a Google Form, and the board is
  read back from the sheet behind it (`LB` in `page.html` holds both addresses). Nothing is checked on the way in; the
  page drops rows with an unknown model, an impossible streak or a bad name. Delete rows in the sheet to moderate.
- It also writes `sitemap.xml`, `robots.txt`, `CNAME`, `404.html`, `llms.txt` and the data as files under `data/`.
- Never edit files in `website/` by hand: the next build overwrites them. Change `page.html` or the build script.

Text on the site that explains something (info boxes, FAQ entries, the method) goes 80% of the way to ASD-STE100
(Simplified Technical English): short sentences with one statement each, active voice, present tense, plain words,
and the same word for the same thing each time, with the noun repeated where a pronoun could be unclear. The other
20%: "we" and the site's own terms ("weirdness", "annotator") are fine, and terms a reader of the site knows, such
as "confidence interval", need no explanation.

## Model personality dataset

The dataset [rdnfn/ff-model-personality](https://huggingface.co/datasets/rdnfn/ff-model-personality) (`data/v4`) is
updated with `ff-model-comparison`. It creates the missing generations, pairs each model with the reference model
(GPT-4o, 2024-11-20) and annotates the pairs. A model that already has a file in `annotations/` is skipped.

Every answer of an API call is kept in the call store, the private dataset `rdnfn/ff-cache`. It also records
the batches under way, so a run can be continued on another machine. Always download it before a run and upload it
after one, or paid calls are lost.

Needed: an OpenRouter key, and a Hugging Face token with write access to both datasets. Locally they are
`OPENROUTER_API_KEY` and `HF_TOKEN` in the environment. In the Claude Code cloud environment they are network
secrets for `openrouter.ai` and `huggingface.co`: a proxy adds them to the requests after these leave the session,
so they are not in the session's environment. The pipeline does not start without `OPENROUTER_API_KEY`: if it is
not set there, set it to a placeholder before running (`export OPENROUTER_API_KEY=placeholder`), and check with
one call that OpenRouter accepts it.

Before any API run beyond a small smoke test (a few calls), state the models, the number of calls, the lanes (batch
or live) and the estimated cost, and wait for an explicit yes. Never print the keys.

Work on the branch `staging`, but run the pipeline of `main`, so install the package from there. Then get the
dataset and the call store:

    pip install "feedback-forensics[website] @ git+https://github.com/rdnfn/feedback-forensics@main"
    hf download rdnfn/ff-model-personality --repo-type dataset --local-dir forensics-data/ff-model-personality \
        --include "data/v4/*"
    hf download rdnfn/ff-cache --repo-type dataset --local-dir ff_cache

Add models (named as on OpenRouter, e.g. `openrouter/anthropic/claude-opus-5.5`). The settings are those of v4; the
command fails before any call if they differ from the existing annotations:

    ff-model-comparison \
        --prompts-file forensics-data/ff-model-personality/data/v4/config/prompts.json \
        -m openrouter/openai/gpt-4o-2024-11-20 <models> \
        -r openrouter/openai/gpt-4o-2024-11-20 \
        -o forensics-data/ff-model-personality/data/v4 --cache-dir ff_cache \
        --annotator-model openrouter/anthropic/claude-haiku-5.5 --position-debias \
        --prompt-version v2 --reasoning-effort low --max-wait 10

The batch API is used where it is cheapest, and a batch can take up to a day: first those of the generations, then
those of the annotations. Exit code 3 means calls are still in batches. Run the same command again later, until it
exits with 0. In v4, annotation cost about $0.8 per model.

After every run, also an unfinished one, save the call store:

    hf upload rdnfn/ff-cache ff_cache . --repo-type dataset \
        --exclude ".router/lock" --exclude ".router/state.jsonl"

Once the command exits with 0, nothing is published yet:

1. Check the log for failed generations and update `data/v4/README.md` (number of models, comparisons and votes,
   the table of added models).
2. Add the new models to `scripts/website/config.json` and build the data files and the site from the `staging`
   checkout (see Website).
3. Show the user the rebuilt site in an artifact: `scripts/website/page.html` as `index.html`, with the data files.
   Wait for their approval.

After the approval, publish:

    hf upload rdnfn/ff-model-personality forensics-data/ff-model-personality/data/v4 data/v4 --repo-type dataset \
        --exclude "tmp/*"
    git add scripts/website && git commit -m "Website: add <models>" && git push origin staging
    git -C website add -A && git -C website commit -m "Rebuild" && git -C website push

Whilst batch generation may take up to a day, try at increasing intervals to check if it has come again (e.g. 5min, 10min, 20min, 40min,1h,2h,5h,10h,24h), often it will return much sooner (less than 1h). Schedule your own wakeup accordingly.

Lessons from past runs:

- Cloud environment: the placeholder `OPENROUTER_API_KEY` must be exported in every shell command (nothing persists).
  Chromium is preinstalled: don't run `playwright install`; instead `pip install playwright==<v>`, where `<v>` is
  `node -e "console.log(require('playwright/package.json').version)"`. If `rdnfn/ff-website` is already checked out
  elsewhere, build into it with `build_site.py --out <path>`.
- Estimate generation cost from the output tokens of the family's previous model, but give a wide range: GPT-6.3
  Astra wrote 4.3x as much as GPT-6.2 Astra ($13 instead of ~$3 in batch).
- A batch failing with `HTTP 400: Billing hard limit has been reached` (nothing charged) means the OpenAI account
  behind OpenRouter's BYOK key, used for OpenAI batches, is out of credit; live calls still work. Ask the user to top
  it up, then run again. `--deadline 0` would make both generation and annotation live; lanes can't be set per stage.
- The first `hf upload` of `ff_cache` after a fresh download re-uploads most files (~230 MB, plain git to LFS);
  their content is unchanged.
- The artifact preview (~90 MB) exceeds one `publish_files` call (64 MiB): publish the page, `data*.js`, `examples/`
  and `game/` first, then `responses/` in two halves.
- The guessing game (`/game/`, not in the menu) picks up a new model automatically when the site is rebuilt. Before
  publishing, check that the new model is listed in the game's picker under its family; if it is missing, add it.
- The yellow banner above the header announces the most recently released model ("New model added: …", linking to
  its page) for two months after its `released` date, and names every model released that same day. The visitor's
  browser decides this from today's date, so the banner ends on time without a rebuild and shows nothing when no
  model came out in the last two months. Nothing needs editing for a new model, but its `released` date must be
  right: check the banner names it before publishing. Dismissing the banner hides it until a newer model is added.

## Social media posts

Figures:
- Build figures from the site's own CSS classes (`app.css`: `.xpanel`, `.box.prompt`, `.xcell`, `.chip`, mark colours)
  and its Rubik font, so they look like the site; a loose imitation looks sloppy.
- Make text readable on a phone. The claim, as the title, is the largest text; model labels are large too.
- Make one figure per claim and show the two answers side by side (older model left, newer right), not stacked.
- Keep panels short. Cut the prompt with "[...]" and long answers with "…" or a visible "[+N more words]" in the
  trait's highlight colour. A panel is no taller than its content.
- Give every figure in a set the same size, with uniform margins (bottom slightly larger) and the same title and
  label sizes. A height around 4:5 is safe for LinkedIn and X.
- Add a word-count pill under each answer, counting the full answer, not the shortened one.
- Use dark grey, not the site's blue accent, for panel borders and model chips. Highlight the trait in the title and
  in the answer, using the site's mark colours.
- For LinkedIn, also make a carousel PDF: one page per figure, in post order, with the post's title as both the file
  name and the PDF title.

Claims and wording:
- Every number in a figure or post must trace to the site data. Give a rank out of the total (54 models means 53
  others). Use the rank interval ("top 3 of 54") when confidence intervals overlap, not the point estimate. Give
  medians alongside means when outliers skew the mean.
- Don't overstate: "more", not "far more", unless the data shows it; never "real answers".
- Pick examples from the generation files that clearly show the trait. For contrast, the older model's answer should
  be short and lack the trait.
- Use full model names ("GPT-6.2 Astra", not "6.2") and spell other models exactly as the site does (`gpt-oss-20b`).
- Fact-check every draft of the post, including grammar and typos.

Links and cards:
- Before the post goes out, open every link it uses on the live site and check it shows the intended view (for
  example a comparison opening on rank, or `?find=` in the game).
- Check the social card each link shows. Query strings don't change the card, so a page that gets shared needs its
  own title, description and card in `page.html`.

Process:
- Tell helper agents not to start servers, and stop any they left running (a Fable agent twice left an
  `http.server` on port 8765).
- Show the user each figure or card before publishing it.

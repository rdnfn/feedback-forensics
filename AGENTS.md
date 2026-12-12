# Notes for developers and coding agents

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

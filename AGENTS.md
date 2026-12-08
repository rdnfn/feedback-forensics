# Notes for developers and coding agents

## Website

The public website is a static site on GitHub Pages, served from the repository
[rdnfn/ff-website](https://github.com/rdnfn/ff-website). That repository holds only built files.

| Folder | What it is | In git |
| --- | --- | --- |
| `personality-site/` | Source of the site: `page.html` (markup, styles and script in one file), `config.json`, `copy.json` (text edits), the data files and `build_data.py` | ignored here |
| `scripts/build_site.py` | Builds the static site from `personality-site/` | this repository |
| `website/` | Checkout of `rdnfn/ff-website`; the build writes into it | ignored here, its own repository |

Set up once:

    gh repo clone rdnfn/ff-website website
    pip install playwright && playwright install chromium

Update the site:

    python personality-site/build_data.py forensics-data/ff-model-personality-v4/annotations   # only when the annotations changed
    python scripts/build_site.py
    git -C website add -A && git -C website commit -m "Rebuild" && git -C website push

Neither script calls a language model.

How the build works:

- `page.html` is one script that draws every page. As a draft it runs as a single page with the route in the
  hash (`#model=claude-opus-5`). The build sets `FF_BASE`, which switches the same script to real addresses
  (`/model/claude-opus-5/`).
- The build opens every page once in a headless browser and writes what the script drew into
  `<page>/index.html`, together with the page's title, description and canonical link. Search engines and
  agents that run no JavaScript get the full text; in a browser the script takes over.
- It also writes `sitemap.xml`, `robots.txt`, `404.html`, `llms.txt` and the data as files under `data/`.
- Never edit files in `website/` by hand: the next build overwrites them. Change `page.html` or the build script.
- The address of the site is set by `--base` and `--site-url` of `build_site.py`. Change their defaults when
  the site moves to its own domain.

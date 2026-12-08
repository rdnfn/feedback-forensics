"""Build the static website (GitHub Pages) from this folder into website/, a checkout of rdnfn/ff-website.

    python scripts/website/build_site.py

The site is served at https://feedbackforensics.com (`--site-url`, used for canonical links, the sitemap and the
CNAME file GitHub Pages needs). `--base` is the path under it, for a preview somewhere else ("/repo/").

Every model and trait gets a page of its own (models/<id>/, how/traits/<id>/) with its content in the HTML: each page
is opened once in a headless browser (playwright, chromium) and what it draws is written into the file, so the
pages never differ from what the script in page.html draws. The same script takes over when a page is opened.
Also written: sitemap.xml, robots.txt, 404.html, llms.txt and the data as files (data/). No LLM is used.

Text edits made on the published artifact are read from copy.json.
"""

import argparse
import html
import json
import mimetypes
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent  # the source: page.html, copy.json and the data files of build_data.py
ROOT = HERE.parent.parent
ORIGIN = "http://site.local"  # only used inside the headless browser
PAGES = ["models", "models/time", "models/weirdness", "how", "how/annotator", "how/traits"]  # besides the home page, models and traits
# what the artifact host adds around page.html
RESET = (":root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}"
         "body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}")
BRAND = '<a class="brand" href="#"'  # the logo links to the home page
PLACEHOLDERS = {
    "nav": '<nav class="nav" id="nav"></nav>',
    "subnav": '<nav class="sub" id="subnav" aria-label="Models"></nav>',
    "view": '<main id="view" class="sec" style="gap:28px"></main>',
    "foot": '<footer id="foot"></footer>',
}


def split_page(base, out):
    """page.html as (head lines, body), with its styles and script moved to app.css and app.js, which all pages share."""
    text = (HERE / "page.html").read_text()
    head, body = text.split("</style>\n", 1)
    head, css = head.replace("<title>Model Personalities</title>\n", "").split("<style>\n", 1)
    body, js = body.split("\n<script>\n", 1)
    js, tail = js.rsplit("</script>", 1)
    assert "<title>" not in head and not tail.strip() and "<script>" not in body and all(p in body for p in PLACEHOLDERS.values()) and BRAND in body, "page.html no longer has the expected skeleton"
    (out / "app.css").write_text(css)
    (out / "app.js").write_text(js)
    for name in ("data.js", "data_v1.js"):
        assert f'<script src="{name}">' in body, name
        body = body.replace(f'<script src="{name}">', f'<script src="{base}{name}">')
    body = body.replace(BRAND, BRAND.replace("#", base)) + f'\n<script src="{base}app.js"></script>\n'
    return head + f'<link rel="stylesheet" href="{base}app.css">', body


def document(head, body, base, copy, title="", description="", url=None, drawn=None, extra=""):
    """One page of the site: `drawn` holds the nav, view and footer as the browser drew them."""
    for key, element in (drawn or {}).items():
        body = body.replace(PLACEHOLDERS[key], element)
    t, d = html.escape(title), html.escape(description)
    link = f'<link rel="canonical" href="{url}"><meta property="og:url" content="{url}">' if url else ""
    setup = json.dumps({"base": base, "copy": copy}).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{t}</title>
<meta name="description" content="{d}">
{link}<meta property="og:type" content="website"><meta property="og:site_name" content="Feedback Forensics">
<meta property="og:title" content="{t}"><meta property="og:description" content="{d}"><meta name="twitter:card" content="summary">
<style>{RESET}</style>
<script>(s => {{ window.FF_BASE = s.base; window.FF_COPY = s.copy; }})({setup})</script>
{extra}{head}
<script>window.goatcounter = {{ path: () => location.host + location.pathname + location.search }}</script>
<script data-goatcounter="https://feefoo.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>
</head>
<body>
{body}</body>
</html>
"""


def serve(out, base):
    """Answer the headless browser from the output folder; paths without a file get the empty page."""
    def handle(route):
        path = route.request.url[len(ORIGIN):].split("?")[0].split("#")[0]
        file = out / path[len(base):] if path.startswith(base) else None
        if file and file.is_dir():
            file = file / "index.html"
        if not file or not file.is_file():
            file = out / "404.html" if "." not in path.rsplit("/", 1)[-1] else None
        if not file:
            return route.fulfill(status=404, body="")
        route.fulfill(body=file.read_bytes(), content_type=mimetypes.guess_type(file.name)[0] or "application/octet-stream")
    return handle


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "website")
    ap.add_argument("--base", default="/", help='path the site is served under, e.g. "/ff-website/" for a preview')
    ap.add_argument("--site-url", default="https://feedbackforensics.com", help='origin of the site; "" leaves out canonical links, the sitemap and CNAME')
    args = ap.parse_args()
    base = "/" + args.base.strip("/") + "/" if args.base.strip("/") else "/"
    origin = args.site_url.rstrip("/") if args.site_url else None
    out = args.out
    copy = json.loads((HERE / "copy.json").read_text())

    out.mkdir(parents=True, exist_ok=True)
    for name in ("models", "how", "examples", "responses"):  # pages and files of models and traits that no longer exist must not stay
        shutil.rmtree(out / name, ignore_errors=True)
    for name in ("data.js", "data_v1.js"):
        shutil.copy2(HERE / name, out / name)
    for name in ("examples", "responses"):
        shutil.copytree(HERE / name, out / name, dirs_exist_ok=True)
    (out / ".nojekyll").write_text("")

    head, body = split_page(base, out)
    page = lambda **kw: document(head, body, base, copy, **kw)
    # the empty page: what unknown addresses get, and what the browser below starts every page from
    (out / "404.html").write_text(page(title="Feedback Forensics", extra='<meta name="robots" content="noindex">\n'))

    written = []  # (path under the site, title)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        tab = browser.new_page(viewport={"width": 1200, "height": 900})
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.add_init_script("window.FF_PRERENDER = true")
        tab.route(ORIGIN + "/**", serve(out, base))
        tab.route(lambda url: not url.startswith(ORIGIN), lambda route: route.abort())  # fonts and the like are not needed

        tab.goto(ORIGIN + base + "404.html")
        data = tab.evaluate("window.FF_EXPORT()")
        paths = [""] + [p + "/" for p in PAGES] + [f"models/{m['id']}/" for m in data["models"]] + [f"how/traits/{t['id']}/" for t in data["traits"]]
        for path in paths:
            tab.goto("about:blank")
            tab.goto(ORIGIN + base + path)
            tab.wait_for_load_state("networkidle")  # a model's page loads its examples and draws again
            drawn = tab.evaluate("Object.fromEntries(['nav', 'subnav', 'view', 'foot'].map(id => [id, document.getElementById(id).outerHTML]))")
            title, description = tab.title(), tab.get_attribute('meta[name="description"]', "content")
            assert not errors, (path, errors)
            assert len(drawn["view"]) > 500 and description, path
            extra = ""
            if not path:  # the home page describes the data for dataset search
                extra = '<script type="application/ld+json">' + json.dumps({
                    "@context": "https://schema.org", "@type": "Dataset", "name": "Feedback Forensics: personality traits of AI models",
                    "description": description, **({"url": origin + base} if origin else {}),
                    "citation": "https://arxiv.org/abs/2509.26305", "variableMeasured": [t["name"] for t in data["traits"]],
                    **({"distribution": [{"@type": "DataDownload", "encodingFormat": "text/csv", "contentUrl": origin + base + "data/model-personalities.csv"}]} if origin else {}),
                }).replace("</", "<\\/") + "</script>\n"
            file = out / path / "index.html"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(page(title=title, description=description, url=origin + base + path if origin else None, drawn=drawn, extra=extra))
            written.append((path, title))
        browser.close()

    (out / "data").mkdir(exist_ok=True)
    (out / "data/model-personalities.csv").write_text(data["csv"])
    (out / "data/models.json").write_text(json.dumps([{**m, "page": base + f"models/{m['id']}/"} for m in data["models"]], indent=1))
    (out / "data/traits.json").write_text(json.dumps([{**t, "page": base + f"how/traits/{t['id']}/"} for t in data["traits"]], indent=1))
    (out / "llms.txt").write_text(llms_txt(data, base, origin or ""))
    if origin:
        urls = "".join(f"<url><loc>{html.escape(origin + base + path)}</loc></url>\n" for path, _ in written)
        (out / "sitemap.xml").write_text(f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}</urlset>\n')
        (out / "CNAME").write_text(origin.split("//", 1)[1] + "\n")  # the custom domain of GitHub Pages
        (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {origin + base}sitemap.xml\n")
    print(f"{len(written)} pages written to {out}" + ("" if origin else " (no --site-url: no canonical links, sitemap.xml, robots.txt or CNAME)"))


def llms_txt(data, base, origin):
    """A short guide to the site for language models ."""
    models = [m for m in data["models"] if not m["reference"]]
    at = lambda path: origin + base + path
    return f"""# Feedback Forensics: personality traits of AI models

> How {len(models)} AI models differ in style, tone and character. Every model answers the same prompts, and an AI
> annotator compares each answer with {data["reference"]}'s answer on {len(data["traits"])} traits.

A trait's strength for a model is the share of prompts where the model showed the trait more than {data["reference"]},
minus the share where {data["reference"]} showed it more. It runs from -1 to +1, and 0 means no difference from
{data["reference"]}. Method: [paper](https://arxiv.org/abs/2509.26305), [how it works]({at("how/")}).

## Data

- [All models and traits (CSV)]({at("data/model-personalities.csv")}): one row per model and trait, with vote counts, strength, 95% intervals and p-value
- [Models (JSON)]({at("data/models.json")}): id, name, lab, family, release date and page of each model
- [Traits (JSON)]({at("data/traits.json")}): id, name, category, definition and page of each trait

## Pages

- [Models overview]({at("models/")})
- [Models over time]({at("models/time/")})
- [Weirdness ranking]({at("models/weirdness/")}): which models' traits sit furthest from other models'
- [Traits]({at("how/traits/")})
- One page per model: {at("models/<id>/")}, for example [{models[-1]["name"]}]({at("models/" + models[-1]["id"] + "/")})
- One page per trait: {at("how/traits/<id>/")}, for example [{data["traits"][0]["name"]}]({at("how/traits/" + data["traits"][0]["id"] + "/")})
"""


if __name__ == "__main__":
    main()

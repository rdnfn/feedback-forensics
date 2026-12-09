"""Build the static website (GitHub Pages) from this folder into website/, a checkout of rdnfn/ff-website.

    python scripts/website/build_site.py

The site is served at https://feedbackforensics.com (`--site-url`, used for canonical links, the sitemap and the
CNAME file GitHub Pages needs). `--base` is the path under it, for a preview somewhere else ("/repo/").

Every model and trait gets a page of its own (models/<id>/, how/traits/<id>/) with its content in the HTML: each page
is opened once in a headless browser (playwright, chromium) and what it draws is written into the file, so the
pages never differ from what the script in page.html draws. The same script takes over when a page is opened.
Also written: sitemap.xml, robots.txt, 404.html, llms.txt, the data as files (data/) and the site's icons, drawn from
icon.svg. No LLM is used.

Text edits made on the published artifact are read from copy.json.
"""

import argparse
import base64
import html
import json
import mimetypes
import re
import shutil
import struct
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


def document(head, body, base, copy, title="", description="", url=None, drawn=None, extra="", image=None):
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
<meta property="og:title" content="{t}"><meta property="og:description" content="{d}"><meta name="twitter:card" content="{"summary_large_image" if image else "summary"}">
<link rel="icon" href="{base}favicon.ico" sizes="32x32"><link rel="icon" href="{base}icon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="{base}apple-touch-icon.png"><link rel="manifest" href="{base}manifest.webmanifest">
{card_meta(*image) if image else ""}<style>{RESET}</style>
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


# the link-preview image (og.png beside each page): what FF_CARD in page.html draws, at 1200x630 in the light theme
CARD = {"width": 1200, "height": 630}
CARD_CSS = """html,body{margin:0;padding:0;overflow:hidden;background:var(--bg)}
.og{width:1200px;height:630px;padding:36px 60px 0;display:flex;flex-direction:column;gap:22px;border-top:12px solid var(--brand);background:radial-gradient(900px 520px at 100% 0,color-mix(in srgb,var(--brand) 11%,transparent),transparent 70%)}
.ogfoot{display:flex;justify-content:space-between;align-items:center;gap:30px;margin:0 -60px;padding:15px 60px 17px;border-top:2px solid var(--rule);background:var(--soft);font-size:25px;font-weight:500;color:var(--ink2);white-space:nowrap} .ogurl{font-weight:600;color:var(--brand-ink)}
.ogtop{display:flex;align-items:center;gap:16px} .ogtop .logo{width:68px;height:51px} .ogtop .wordmark{font-size:28px}
.ogtop>.ptype{margin-left:auto;font-size:21px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;border-width:2.5px;padding:2px 16px}
.ogbody{flex:1;min-height:0;display:flex;flex-direction:column;justify-content:center;gap:.6em;font-size:32px;line-height:1.3}
.ogbody h1{font-size:72px;line-height:1.08;font-weight:700;letter-spacing:-.015em;text-wrap:balance;margin:0}
.ogbody .phead{font-size:.8em;gap:14px;justify-content:flex-start;margin-bottom:-.2em} .ogbody .phead .ptype{border-width:2.5px;padding:1px 14px}
.ogbody .plogo{width:1.25em;height:1.25em} .ogbody .plogo.mono{font-size:1.15em} .ogbody .low{font-size:1em;border-width:2.5px;padding:1px 12px}
.ogbody .plabel{font-size:.85em;margin:.3em 0 -.2em} .ogline{color:var(--ink2);margin:0;text-wrap:balance;max-width:32em}
.ogstats{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:auto auto minmax(190px,1fr) auto;gap:.45em .7em;align-items:center} .ogstats li{display:contents}
.ogstats .pdir{font-size:.8em;text-align:center;border-width:2.5px;border-radius:8px;padding:0 .4em} .ogstats .prank{font-size:1em;text-align:left}
.ogstats .ppos{height:16px;border-radius:8px;margin-left:.6em} .ogstats .ppos i{border-radius:7px;min-width:12px} .ppos.up i{background:var(--blue-line)} .ppos.down i{background:var(--red-line)}
.ogcols{display:grid;grid-template-columns:1fr 1fr;gap:48px;margin-top:.2em} .ogcol{display:flex;flex-direction:column;gap:.35em;min-width:0}
.ogrow{display:flex;align-items:center;gap:.5em;min-width:0} .ogrow .rname{gap:.4em} .ogrow .rname b{white-space:nowrap} .ogrow .rname .plogo{width:1.1em;height:1.1em}
.ogrow .rank{font-size:.75em;border:2.5px solid var(--c);background:var(--b);color:var(--i);border-radius:8px;padding:0 .35em;min-width:5.6em;text-align:center}
.ogcol.up{--c:var(--blue-line);--b:var(--blue-bg);--i:var(--blue-ink)} .ogcol.down{--c:var(--red-line);--b:var(--red-bg);--i:var(--red-ink)}
.ogweird .ppos i{background:var(--brand)} .ogweird .rname{gap:.4em} .ogweird .rname .plogo{width:1.1em;height:1.1em}
.ogrow .i,.ogstats .i{display:inline-block;min-width:1.5em;line-height:1.5em;border-radius:8px;text-align:center;font-weight:700}
.og .i.p1{background:#e8b923;color:#2b2000} .og .i.p2{background:#c4c8cf;color:#22252a} .og .i.p3{background:#cd8a52;color:#2a1605}
.ogsc{color:var(--ink2);font-weight:600;margin-left:.2em}
.ogflow{display:flex;align-items:center;gap:.4em;margin-top:.4em;color:var(--arrow);font-weight:600} .ogflow .box{font-size:.8em;color:var(--ink);padding:.25em .6em;border-radius:10px;white-space:nowrap}
.oglogos{display:flex;gap:30px;margin-top:.4em;color:var(--ink2)} .oglogos .plogo{width:46px;height:46px;color:var(--ink2)}
.ogchips{display:flex;flex-wrap:wrap;gap:12px;margin-top:.3em} .ogchips .ptype{font-size:.85em;border-width:2.5px;padding:1px 14px}
.ogf{color:var(--c);background:linear-gradient(101deg,transparent .2em,var(--t) .2em) no-repeat 0 60%/100% 70%;border-radius:4px;padding:0 .08em}"""
# make the title fit in two lines and the whole card in its frame, without breaking words; true once the page's font is in
FIT = """html => { document.body.innerHTML = '<div class="og">' + html + '</div>';
  return document.fonts.ready.then(() => {
    const og = document.querySelector('.og'), body = og.querySelector('.ogbody'), h = body.querySelector('h1');
    for (let s = 72; s > 40 && (h.offsetHeight > 2.3 * s || h.scrollWidth > h.clientWidth); s -= 2) h.style.fontSize = s + 'px';
    const over = () => body.scrollHeight > body.clientHeight || og.scrollHeight > og.clientHeight || [...og.querySelectorAll('.ogcol,.ogrow,.rname')].some(e => e.scrollWidth > e.clientWidth);
    for (let s = 32; s > 20 && over(); s -= 1) body.style.fontSize = s + 'px';
    return [...document.fonts].some(f => f.family.replace(/"/g, '') === 'Rubik' && f.weight === '700' && f.status === 'loaded');
  }); }"""


def write_icons(browser, out, base):
    """The site's icons, all drawn from icon.svg: favicon.ico for browsers without SVG icons, and on a white tile with a
    margin, the home-screen icons of iOS (apple-touch-icon.png) and Android (the manifest's, within the maskable safe zone)."""
    svg = (HERE / "icon.svg").read_bytes()
    (out / "icon.svg").write_bytes(svg)
    tab = browser.new_page(color_scheme="light")
    src = "data:image/svg+xml;base64," + base64.b64encode(svg).decode()

    def png(size, margin=0.0):
        tab.set_viewport_size({"width": size, "height": size})
        tab.set_content(f'<body style="margin:0;background:{"#fff" if margin else "none"}"><img src="{src}" style="display:block;'
                        f'width:{size * (1 - 2 * margin)}px;margin:{size * margin}px"></body>')
        return tab.screenshot(omit_background=not margin)

    ico = [png(s) for s in (16, 32, 48)]  # an ICO file of PNG images
    offsets = [6 + 16 * len(ico) + sum(map(len, ico[:k])) for k in range(len(ico))]
    (out / "favicon.ico").write_bytes(struct.pack("<3H", 0, 1, len(ico)) + b"".join(
        struct.pack("<4B2H2I", s, s, 0, 0, 1, 32, len(d), o) for s, d, o in zip((16, 32, 48), ico, offsets)) + b"".join(ico))
    (out / "apple-touch-icon.png").write_bytes(png(180, 0.12))
    for size in (192, 512):
        (out / f"icon-{size}.png").write_bytes(png(size, 0.2))
    tab.close()
    (out / "manifest.webmanifest").write_text(json.dumps({
        "name": "Feedback Forensics", "start_url": base, "display": "browser", "background_color": "#ffffff",
        "icons": [{"src": f"{base}icon-{s}.png", "sizes": f"{s}x{s}", "type": "image/png", "purpose": "any maskable"} for s in (192, 512)],
    }, indent=1))


def card_tab(browser, out, head):
    """A tab for drawing link-preview images: the site's styles, and its web font (the one request let out)."""
    font = re.search(r'<link [^>]*href="(https://fonts\.googleapis\.com/[^"]+)"[^>]*>', head)
    tab = browser.new_page(viewport=CARD, color_scheme="light")
    tab.route("**", lambda route: route.continue_() if font and route.request.url.startswith(("https://fonts.googleapis.com/", "https://fonts.gstatic.com/")) else route.abort())
    tab.set_content(f"<!doctype html><html><head>{font.group(0) if font else ''}<style>{RESET}{(out / 'app.css').read_text()}{CARD_CSS}</style></head><body></body></html>", wait_until="networkidle")
    return tab


def card_meta(url, alt):
    """The head tags of a page's link-preview image."""
    a = html.escape(alt)
    return (f'<meta property="og:image" content="{html.escape(url)}"><meta property="og:image:width" content="{CARD["width"]}"><meta property="og:image:height" content="{CARD["height"]}">'
            f'<meta property="og:image:alt" content="{a}"><meta name="twitter:image:alt" content="{a}">\n')


def draw_card(tab, card, file):
    """Save the card as file; returns whether it is drawn in the site's font."""
    font = tab.evaluate(FIT, card["html"])
    file.parent.mkdir(parents=True, exist_ok=True)
    tab.screenshot(path=file, clip={"x": 0, "y": 0, **CARD})
    return font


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
        write_icons(browser, out, base)
        tab = browser.new_page(viewport={"width": 1200, "height": 900})
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.add_init_script("window.FF_PRERENDER = true")
        tab.route(ORIGIN + "/**", serve(out, base))
        tab.route(lambda url: not url.startswith(ORIGIN), lambda route: route.abort())  # fonts and the like are not needed
        cards, plain = card_tab(browser, out, head), []  # plain: pages whose image lacks the site's font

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
            # every page also as Markdown, for language models: index.md next to index.html
            (out / path).mkdir(parents=True, exist_ok=True)
            (out / path / "index.md").write_text(tab.evaluate("root => window.FF_MARKDOWN(root)", (origin or "") + base))
            extra += f'<link rel="alternate" type="text/markdown" href="{(origin or "") + base + path}index.md">\n'
            file = out / path / "index.html"
            file.parent.mkdir(parents=True, exist_ok=True)
            card = tab.evaluate("window.FF_CARD()")
            if not draw_card(cards, card, out / path / "og.png"):
                plain.append(path)
            file.write_text(page(title=title, description=description, url=origin + base + path if origin else None, drawn=drawn, extra=extra,
                                 image=(origin + base + path + "og.png", card["alt"]) if origin else None))
            written.append((path, title))
        browser.close()
    js, n = re.subn(r"// BUILD ONLY.*?// END BUILD ONLY\n", "", (out / "app.js").read_text(), flags=re.S)  # visitors need no build code
    assert n == 1, "page.html no longer marks its build-only code"
    (out / "app.js").write_text(js)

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
    if plain:
        print(f"Warning: the web font of page.html could not be loaded (no network?): {len(plain)} link-preview images (og.png) use a fallback font")


def llms_txt(data, base, origin):
    """A short guide to the site for language models ."""
    models = [m for m in data["models"] if not m["reference"]]
    at = lambda path: origin + base + path
    return f"""# Feedback Forensics: personality traits of AI models

> How {len(models)} AI models differ in style, tone and character. Every model answers the same prompts, and an AI
> annotator compares each answer with {data["reference"]}'s answer on {len(data["traits"])} traits.

A trait's strength for a model is the share of prompts where the model showed the trait more than {data["reference"]},
minus the share where {data["reference"]} showed it more. It runs from -1 to +1, and 0 means no difference from
{data["reference"]}. Method: [paper](https://arxiv.org/abs/2509.26305), [how it works]({at("how/index.md")}).

## Data

- [All models and traits (CSV)]({at("data/model-personalities.csv")}): one row per model and trait, with vote counts, strength, 95% intervals and p-value
- [Models (JSON)]({at("data/models.json")}): id, name, lab, family, release date and page of each model
- [Traits (JSON)]({at("data/traits.json")}): id, name, category, definition and page of each trait

## Pages

Every page has a Markdown version: add index.md to its address ({at("models/")} → {at("models/index.md")}). Each HTML
page also links to it with <link rel="alternate" type="text/markdown">. The links below go to the Markdown.

- [Home]({at("index.md")})
- [Models overview]({at("models/index.md")})
- [Models over time]({at("models/time/index.md")})
- [Weirdness ranking]({at("models/weirdness/index.md")}): which models' traits sit furthest from other models'
- [How it works]({at("how/index.md")}) and [the AI annotator]({at("how/annotator/index.md")})
- [Traits]({at("how/traits/index.md")})
- One page per model: {at("models/<id>/index.md")}, for example [{models[-1]["name"]}]({at("models/" + models[-1]["id"] + "/index.md")})
- One page per trait: {at("how/traits/<id>/index.md")}, for example [{data["traits"][0]["name"]}]({at("how/traits/" + data["traits"][0]["id"] + "/index.md")})
"""


if __name__ == "__main__":
    main()

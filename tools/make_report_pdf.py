"""Render SUBMISSION_report.md to PDF with the figures embedded.

The existing PDF was produced by a toolchain that dropped the images and left the captions
stranded. This renders through headless Chromium instead, with every PNG inlined as a
base64 data URI, so the output is a single self-contained file and the figures cannot go
missing in transit.

    python tools/make_report_pdf.py

Deliberately hand-rolled rather than pulling in a markdown library: this machine has no
pandoc, no LaTeX and no `markdown` package, and the report uses a small, known subset --
headings, tables, bold/italic/code, blockquotes, images, rules, links, lists.
"""
import base64
import html
import mimetypes
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC_MD = ROOT / "SUBMISSION_report.md"
OUT_PDF = ROOT / "A_Perfectly_Predictive_Loyalty_Direction_That_Does_Nothing.pdf"


# --------------------------------------------------------------------------- inline
def inline(text: str) -> str:
    """Bold, italic, inline code, links. Code is protected from the other rules."""
    stash: list = []

    def keep(m):
        stash.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(stash) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep, text)
    text = html.escape(text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    text = text.replace("--", "&ndash;")
    return re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], text)


def data_uri(path: pathlib.Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


# --------------------------------------------------------------------------- blocks
def convert(md: str) -> str:
    out, lines, i = [], md.split("\n"), 0
    fig_no = 0

    while i < len(lines):
        ln = lines[i]

        # image  ->  <figure>, caption absorbed from a following "**Figure N.** ..." line
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", ln.strip())
        if m:
            p = (ROOT / m.group(2)).resolve()
            if not p.exists():
                print(f"  MISSING IMAGE: {m.group(2)}", file=sys.stderr)
                i += 1
                continue
            fig_no += 1
            cap = ""
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("**Figure"):
                cap = inline(re.sub(r"^\*\*Figure \d+\.\*\*\s*", "", lines[j].strip()))
                i = j
            out.append(
                f'<figure><img src="{data_uri(p)}" alt="{html.escape(m.group(1))}">'
                f"<figcaption><b>Figure {fig_no}.</b> {cap}</figcaption></figure>"
            )
            i += 1
            continue

        # table
        if ln.strip().startswith("|") and i + 1 < len(lines) and re.match(
            r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]
        ):
            head = [c.strip() for c in ln.strip().strip("|").split("|")]
            i += 2
            body = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                body.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            th = "".join(f"<th>{inline(c)}</th>" for c in head)
            tr = "".join(
                "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>"
                for row in body
            )
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>")
            continue

        # heading
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>")
            i += 1
            continue

        if re.match(r"^---+\s*$", ln):
            out.append("<hr>")
            i += 1
            continue

        if ln.strip().startswith(">"):
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{inline(' '.join(quote))}</blockquote>")
            continue

        if ln.strip().startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            out.append(f"<pre>{html.escape(chr(10).join(code))}</pre>")
            continue

        if re.match(r"^\s*[-*]\s+", ln) or re.match(r"^\s*\d+\.\s+", ln):
            ordered = bool(re.match(r"^\s*\d+\.\s+", ln))
            items = []
            while i < len(lines) and (
                re.match(r"^\s*[-*]\s+", lines[i]) or re.match(r"^\s*\d+\.\s+", lines[i])
            ):
                items.append(inline(re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", lines[i])))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{t}</li>" for t in items) + f"</{tag}>")
            continue

        if ln.strip():
            para = []
            while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#{1,4}\s|\||>|```|---+\s*$|!\[)", lines[i].strip()
            ) and not re.match(r"^\s*(?:[-*]|\d+\.)\s+", lines[i]):
                para.append(lines[i].strip())
                i += 1
            if para:
                out.append(f"<p>{inline(' '.join(para))}</p>")
            continue
        i += 1

    return "\n".join(out)


CSS = """
@page { size: A4; margin: 20mm 18mm; }
body { font-family: "Charter","Georgia","Times New Roman",serif; font-size: 10.5pt;
       line-height: 1.5; color: #111; }
h1 { font-size: 19pt; line-height: 1.25; margin: 0 0 2mm; }
h2 { font-size: 13pt; margin: 7mm 0 2mm; border-bottom: 1px solid #ccc; padding-bottom: 1mm;
     page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 5mm 0 1.5mm; page-break-after: avoid; }
h4 { font-size: 10.5pt; margin: 4mm 0 1mm; page-break-after: avoid; }
p { margin: 0 0 2.5mm; text-align: justify; }
hr { border: 0; border-top: 1px solid #ddd; margin: 5mm 0; }
table { border-collapse: collapse; width: 100%; margin: 3mm 0 4mm; font-size: 9pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 1.4mm 2mm; text-align: left; vertical-align: top; }
th { background: #f2f2f2; font-weight: 600; }
code { font-family: "Consolas","Menlo",monospace; font-size: 9pt; background: #f5f5f5;
       padding: 0 1mm; border-radius: 2px; }
pre { font-family: "Consolas","Menlo",monospace; font-size: 8.5pt; background: #f7f7f7;
      border: 1px solid #e0e0e0; border-radius: 3px; padding: 2.5mm; overflow-x: auto;
      page-break-inside: avoid; line-height: 1.35; }
pre code { background: none; padding: 0; }
blockquote { margin: 3mm 0 3mm 4mm; padding-left: 3mm; border-left: 2px solid #bbb;
             color: #333; font-style: italic; }
figure { margin: 4mm 0 5mm; text-align: center; page-break-inside: avoid; }
figure img { max-width: 92%; height: auto; }
figcaption { font-size: 8.8pt; color: #333; margin-top: 1.5mm; text-align: left;
             line-height: 1.4; }
ul, ol { margin: 0 0 3mm; padding-left: 6mm; }
li { margin-bottom: 1mm; }
a { color: #14539a; text-decoration: none; }
strong { font-weight: 600; }
h1 + p em, body > p:first-of-type { color: #333; }
"""


def main() -> int:
    md = SRC_MD.read_text(encoding="utf-8")
    body = convert(md)
    page = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style>" \
           f"</head><body>{body}</body></html>"

    tmp = ROOT / "_report_render.html"
    tmp.write_text(page, encoding="utf-8")

    n_imgs = body.count("<figure>")
    print(f"  markdown : {len(md.split())} words")
    print(f"  figures  : {n_imgs} embedded as base64")

    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        pg = browser.new_page()
        pg.goto(tmp.as_uri(), wait_until="networkidle")
        pg.pdf(path=str(OUT_PDF), format="A4", print_background=True,
               margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
               display_header_footer=True,
               header_template="<div></div>",
               footer_template="<div style='width:100%;font-size:8pt;color:#666;"
                               "text-align:center;font-family:Georgia,serif;'>"
                               "<span class='pageNumber'></span></div>")
        browser.close()
    tmp.unlink()

    print(f"  wrote    : {OUT_PDF.name}  ({OUT_PDF.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

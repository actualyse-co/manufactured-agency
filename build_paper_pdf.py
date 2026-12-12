#!/usr/bin/env python3
"""Build the print PDF of the Manufactured Agency working paper.

Pipeline (reconstructed from the published v1.0 PDF):
  manuscript Markdown -> print HTML (paper-print.css, inlined) -> headless Chrome
  --print-to-pdf -> add /Author to the document information dictionary.

Standard library only. Needs Google Chrome on macOS (v1.0 was printed, and this
script validated, with Chrome 158). Nothing is fetched from the network: figures
are read from the figures directory and all fonts are macOS system fonts.
"""

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MD = HERE / "paper" / "manufactured-agency-working-paper.md"
DEFAULT_FIGS = HERE / "figures"
DEFAULT_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS_FILE = HERE / "paper-print.css"

AUTHOR = "Galav Bhushan"
SHORT_TITLE = "Manufactured Agency"
BYLINE_ROLE = "Independent Researcher; Founder, Actualyse Co. Ltd. · London, United Kingdom"
ORCID = "https://orcid.org/0009-0009-9350-4972"
HTML_URL = "https://galavbhushan.com/papers/manufactured-agency/"
CODE_URL = "https://github.com/actualyse-co/manufactured-agency"

# Vector diagrams are not referenced in the Markdown; they are placed directly
# after the heading whose text starts with the given prefix (as on the site).
DIAGRAMS = [
    ("2. Exploratory Theoretical Framework", "fig0_five_filters_architecture.svg", "Diagram 1",
     "Context supply-chain subsidies and intent laundering in autonomous AI agents, paired with calibrated five-filter scope",
     "Context supply-chain subsidy and proposed intent-laundering mechanism across autonomous AI agent pipelines, "
     "paired with the calibrated evidentiary scope of Herman and Chomsky's five filters."),
    ("4.2 Findings", "fig0b_study1_mcp_funnel.svg", "Diagram 2",
     "Study 1 exploratory marketplace MCP surface audit across four independent probe designs",
     "Study 1 exploratory public MCP audit (3,176 logged calls across four runs): four independent probe "
     "designs with outcome-specific sample denominators."),
    ("6.2 Structural Safeguards", "fig4_safeguards_architecture.svg", "Diagram 3",
     "Experimental context-stream vulnerability surface versus a proposed four-layer safeguard architecture",
     "Experimental vulnerability surface under tested context injections versus a four-layer defense-in-depth "
     "architecture, separating tested unsigned YAML disclosure from proposed cryptographic provenance."),
]

WIDE_TABLE_COLUMNS = 8  # tables with this many columns or more get the compact style


# --------------------------------------------------------------------------
# Inline Markdown
# --------------------------------------------------------------------------

MATH_SYMBOLS = {r"\le": "≤", r"\ge": "≥", r"\times": "×", r"\Delta": "Δ", r"\in": "∈",
                r"\{": "{", r"\}": "}"}


def math_to_html(src):
    out = src
    for k, v in MATH_SYMBOLS.items():
        out = out.replace(k, v)
    out = html.escape(out, quote=False)
    out = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", out)
    out = re.sub(r"\^(\w)", r"<sup>\1</sup>", out)
    out = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", out)
    out = re.sub(r"_(\w)", r"<sub>\1</sub>", out)
    out = re.sub(r"\s+", " ", out)
    return '<span class="math">%s</span>' % out


def link(url):
    return '<a href="%s">%s</a>' % (url, url)


def autolink(text):
    def repl(m):
        url = m.group(0)
        tail = ""
        while url and url[-1] in ".,;:":
            tail = url[-1] + tail
            url = url[:-1]
        while url.endswith(")") and url.count("(") < url.count(")"):
            tail = ")" + tail
            url = url[:-1]
        return link(url) + tail
    return re.sub(r"https?://[^\s<>*\"]+", repl, text)


def inline(src):
    slots = []

    def keep(fragment):
        slots.append(fragment)
        return "\x00%d\x00" % (len(slots) - 1)

    text = re.sub(r"`([^`]+)`", lambda m: keep("<code>%s</code>" % html.escape(m.group(1), quote=True)), src)
    text = re.sub(r"\$(?=\S)([^$\n]*?\S)\$(?!\d)", lambda m: keep(math_to_html(m.group(1))), text)
    text = text.replace("\\|", "|")
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*\*(?=\S)(.+?)(?<=\S)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", text)
    text = autolink(text)
    return re.sub("\x00(\\d+)\x00", lambda m: slots[int(m.group(1))], text)


# --------------------------------------------------------------------------
# Block Markdown
# --------------------------------------------------------------------------

def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    cells, cur, in_code, i = [], "", False, 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += "\\|"
            i += 2
            continue
        if c == "`":
            in_code = not in_code
        if c == "|" and not in_code:
            cells.append(cur.strip())
            cur = ""
        else:
            cur += c
        i += 1
    cells.append(cur.strip())
    return cells


def table_html(lines):
    head = split_row(lines[0])
    rows = [split_row(l) for l in lines[2:]]
    cls = ' class="table-wide"' if len(head) >= WIDE_TABLE_COLUMNS else ""
    out = ['<div class="table-scroll" role="region" aria-label="Data table" tabindex="0"><table%s>' % cls, "<thead><tr>"]
    out += ["<th>%s</th>" % inline(c) for c in head]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>%s</tr>" % "".join("<td>%s</td>" % inline(c) for c in r))
    out.append("</tbody></table></div>")
    return "\n".join(out)


# --------------------------------------------------------------------------
# Release placeholders ({{RELEASE_DATE_US}}, {{VERSION_DOI}}, ...)
# --------------------------------------------------------------------------

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def placeholder_values(date, doi):
    """All date and DOI forms used in the release files.

    date is ISO (2026-12-20), US ("December 20, 2026") or free text (a draft label,
    used verbatim for every date form)."""
    doi = re.sub(r"^https?://doi\.org/", "", doi)
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})$", date) or None
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = re.match(r"([A-Z][a-z]+) (\d{1,2}), (\d{4})$", date)
        y, mo, d = (int(m.group(3)), MONTHS.index(m.group(1)) + 1, int(m.group(2))) if m else (None, None, None)
    if y is None:
        forms = dict.fromkeys(["RELEASE_DATE", "RELEASE_DATE_US", "RELEASE_DATE_LONG",
                               "RELEASE_DATE_SHORT", "RELEASE_DATE_SLASH"], date)
    else:
        name = MONTHS[mo - 1]
        forms = {"RELEASE_DATE": "%04d-%02d-%02d" % (y, mo, d),
                 "RELEASE_DATE_US": "%s %d, %d" % (name, d, y),
                 "RELEASE_DATE_LONG": "%d %s %d" % (d, name, y),
                 "RELEASE_DATE_SHORT": "%d %s %d" % (d, name[:3], y),
                 "RELEASE_DATE_SLASH": "%04d/%02d/%02d" % (y, mo, d)}
    forms["VERSION_DOI"] = doi
    return forms


def fill_placeholders(text, values, what):
    out = re.sub(r"\{\{([A-Z][A-Z_]*)\}\}", lambda m: values.get(m.group(1), m.group(0)), text)
    left = sorted(set(re.findall(r"\{\{[A-Z][A-Z_]*\}\}", out)))
    if left:
        raise SystemExit("unfilled placeholder(s) in %s: %s" % (what, ", ".join(left)))
    return out


def figure_html(src, alt, figures_dir):
    m = re.match(r"((?:Figure|Diagram) \d+):\s*(.*)", alt)
    label, rest = (m.group(1), m.group(2)) if m else (None, alt)
    path = (Path(figures_dir) / Path(src).name).resolve()
    kind = "fig-svg" if path.suffix == ".svg" else "fig-chart"
    cap = "<strong>%s.</strong> %s" % (label, inline(rest)) if label else inline(rest)
    return ('<figure class="fig %s"><img src="%s" alt="%s"><figcaption>%s</figcaption></figure>'
            % (kind, path.as_uri(), html.escape(alt, quote=True), cap))


def diagram_html(entry, figures_dir):
    _, fname, label, alt, caption = entry
    path = (Path(figures_dir) / fname).resolve()
    return ('<figure class="fig fig-svg"><img src="%s" alt="%s"><figcaption><strong>%s.</strong> %s</figcaption></figure>'
            % (path.as_uri(), html.escape("%s: %s" % (label, alt), quote=True), label, html.escape(caption, quote=False)))


def paragraph_html(lines):
    parts = []
    for i, l in enumerate(lines):
        hard = l.endswith("  ") and i < len(lines) - 1
        parts.append(inline(l.strip()) + ("<br>" if hard else ""))
    body = "\n".join(parts)
    first = lines[0].lstrip()
    if first.startswith("*Notes:*") or first.startswith("*("):
        return '<p class="note">%s</p>' % body
    if first.startswith("**Keywords:**"):
        return '<p class="keywords">%s</p>' % body
    return "<p>%s</p>" % body


def body_html(lines, figures_dir):
    out, i, in_refs = [], 0, False
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1
            continue
        m = re.match(r"(#{2,4}) (.*)", s)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            cls = ' class="table-heading"' if re.match(r"Table [A-Z0-9.]+\.", text) else ""
            out.append("<h%d%s>%s</h%d>" % (level, cls, inline(text), level))
            in_refs = level == 2 and text == "References"
            for entry in DIAGRAMS:
                if text.startswith(entry[0]):
                    out.append(diagram_html(entry, figures_dir))
            i += 1
            continue
        if s == "---":
            out.append("<hr>")
            i += 1
            continue
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m:
            out.append(figure_html(m.group(2), m.group(1), figures_dir))
            i += 1
            continue
        if s.startswith(">"):
            block = []
            while i < n and lines[i].strip().startswith(">"):
                block.append(lines[i].strip()[1:].strip())
                i += 1
            cls = "def-box" if block[0].startswith("***Definition") else "quote"
            out.append('<blockquote class="%s">%s</blockquote>' % (cls, paragraph_html(block)))
            continue
        if s.startswith("|"):
            block = []
            while i < n and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(table_html(block))
            continue
        if s.startswith("- "):
            items = []
            while i < n and lines[i].strip().startswith("- "):
                items.append("<li>%s</li>" % inline(lines[i].strip()[2:].strip()))
                i += 1
            cls = ' class="refs"' if in_refs else ""
            out.append("<ul%s>\n%s\n</ul>" % (cls, "\n".join(items)))
            continue
        block = []
        while i < n and lines[i].strip() and not re.match(r"(#{1,4} |---$|>|\||- |!\[)", lines[i].strip()):
            block.append(lines[i].rstrip("\n"))
            i += 1
        out.append(paragraph_html(block))
    return "\n\n".join(out)


def build_html(md_text, figures_dir, date, doi, kicker, version, year=None):
    values = placeholder_values(date, doi)
    md_text = fill_placeholders(md_text, values, "manuscript")
    lines = md_text.splitlines()
    assert lines[0].startswith("# "), "manuscript must start with the H1 title"
    title = lines[0][2:].strip()
    end = lines.index("---")  # front matter ends at the first rule
    front = lines[1:end]
    disclosure = next((l.strip() for l in front if l.strip().startswith("*Disclosure:")), None)
    assert disclosure, "front matter must contain the *Disclosure: ...* line"
    disclosure = disclosure.strip("*").strip()
    if year is None:
        found = re.search(r"(\d{4})", date)
        if not found:
            raise SystemExit("--date has no year; pass --year for the running head")
        year = found.group(1)
    surname = AUTHOR.split()[-1]
    doi_url = "https://doi.org/" + values["VERSION_DOI"]

    css = CSS_FILE.read_text(encoding="utf-8")
    css = css.replace("__RUNNING_HEAD__", "%s (%s) · %s (Working Paper)" % (surname, year, SHORT_TITLE))
    head = "\n".join([
        '<div class="paper-head">',
        '<p class="kicker">%s</p>' % html.escape(kicker.format(date=values["RELEASE_DATE_US"], version=version),
                                                  quote=False),
        "<h1>%s</h1>" % inline(title),
        '<p class="byline"><strong>%s</strong> · %s</p>' % (AUTHOR, html.escape(BYLINE_ROLE, quote=False)),
        '<p class="ids">%s</p>' % " &nbsp;·&nbsp; ".join(
            ["ORCID: " + ORCID, "DOI: " + doi_url, "HTML: " + HTML_URL, "Code &amp; Data: " + CODE_URL]),
        '<p class="disclosure">Competing Interests %s</p>' % inline(disclosure),
        "</div>",
    ])
    body = body_html(lines[end + 1:], figures_dir)
    return "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en-GB">',
        "<head>",
        '<meta charset="utf-8">',
        "<title>%s</title>" % html.escape(title, quote=False),
        "<style>\n%s</style>" % css,
        "</head>",
        "<body>",
        head,
        body,
        "</body>",
        "</html>",
        "",
    ])


# --------------------------------------------------------------------------
# Printing and metadata
# --------------------------------------------------------------------------

def print_pdf(chrome, html_path, pdf_path, profile):
    """Print with Chrome's own CLI printer: A4 and margins come from @page in the CSS,
    the running head and page numbers from @page margin boxes."""
    cmd = [chrome, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           "--disable-extensions", "--disable-background-networking", "--disable-sync",
           "--disable-component-update", "--host-resolver-rules=MAP * ~NOTFOUND",
           "--user-data-dir=" + str(profile), "--no-pdf-header-footer",
           "--print-to-pdf=" + str(pdf_path), Path(html_path).resolve().as_uri()]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0 or not Path(pdf_path).exists():
        sys.stderr.write(r.stderr)
        raise SystemExit("Chrome failed to print the PDF")


def pdf_string(s):
    return "(" + s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ")"


def add_author(pdf_path, author, epoch=None):
    """Append an incremental update whose Info dictionary is Chrome's plus /Author.

    Everything Chrome wrote (Title, Creator, Producer, structure tree, annotations)
    is left byte-for-byte as it was. If epoch (SOURCE_DATE_EPOCH) is given, the
    creation and modification dates are set to it, which makes rebuilds byte-identical.
    """
    data = Path(pdf_path).read_bytes()
    if epoch is not None:
        # same-length, in-place replacement, so Chrome's xref offsets stay valid
        stamp = time.strftime("D:%Y%m%d%H%M%S+00'00'", time.gmtime(int(epoch))).encode()
        data = re.sub(rb"/(CreationDate|ModDate) \(D:\d{14}\+00'00'\)",
                      lambda m: b"/%s (%s)" % (m.group(1), stamp), data)
    sx = data.rindex(b"startxref")
    prev = int(data[sx + 9:].split()[0])
    trailer = data[data.rindex(b"trailer", 0, sx):sx]
    size = int(re.search(rb"/Size (\d+)", trailer).group(1))
    root = re.search(rb"/Root (\d+ \d+ R)", trailer).group(1)
    info_ref = re.search(rb"/Info (\d+) (\d+) R", trailer)
    info_num = int(info_ref.group(1))
    m = re.search(rb"(?<!\d)%d 0 obj\s*<<(.*?)>>\s*endobj" % info_num, data, re.S)
    info = m.group(1).rstrip()
    info = re.sub(rb"\s*/Author \((?:\\.|[^\\)])*\)", b"", info)
    new_info = b"<<" + info + b"\n/Author " + pdf_string(author).encode("latin-1") + b">>"
    if not data.endswith(b"\n"):
        data += b"\n"
    off = len(data)
    obj = b"%d 0 obj\n%s\nendobj\n" % (info_num, new_info)
    xref_off = off + len(obj)
    xref = b"xref\n%d 1\n%010d 00000 n \n" % (info_num, off)
    tr = b"trailer\n<</Size %d /Root %s /Info %d 0 R /Prev %d>>\nstartxref\n%d\n%%%%EOF\n" % (
        size, root, info_num, prev, xref_off)
    Path(pdf_path).write_bytes(data + obj + xref + tr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manuscript", default=str(DEFAULT_MD), help="manuscript Markdown (default: repo copy)")
    ap.add_argument("--figures", default=str(DEFAULT_FIGS), help="figures directory (default: repo/figures)")
    ap.add_argument("--version", default="1.0.0", help="release version, usable as {version} in --kicker")
    ap.add_argument("--date", default="December 10, 2026",
                    help='release date: ISO "2026-12-20" or "December 20, 2026"; any other text (a draft label) is '
                         'printed verbatim for every date placeholder')
    ap.add_argument("--year", help="year in the running head (default: the year in --date)")
    ap.add_argument("--doi", default="10.5281/zenodo.25071153",
                    help="version DOI (bare or https://doi.org/ URL); fills {{VERSION_DOI}}")
    ap.add_argument("--kicker", default="Independent Working Paper · {date}",
                    help="first-page kicker line; {date} and {version} are substituted (printed in capitals)")
    ap.add_argument("--chrome", default=os.environ.get("CHROME", DEFAULT_CHROME), help="Chrome binary")
    ap.add_argument("--keep-html", metavar="PATH", help="also write the print HTML to PATH")
    ap.add_argument("-o", "--output", required=True, help="output PDF path")
    a = ap.parse_args(argv)

    md = Path(a.manuscript).read_text(encoding="utf-8")
    out = Path(a.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Work files (print HTML, filled-in figures, throwaway Chrome profile) live next to the
    # output and are removed afterwards.
    with tempfile.TemporaryDirectory(prefix=".paper-build-", dir=out.parent) as tmp:
        figs = Path(tmp) / "figures"
        figs.mkdir()
        values = placeholder_values(a.date, a.doi)
        for f in sorted(Path(a.figures).iterdir()):
            if f.suffix == ".svg":
                (figs / f.name).write_text(fill_placeholders(f.read_text(encoding="utf-8"), values, f.name),
                                           encoding="utf-8")
            elif f.is_file():
                shutil.copyfile(f, figs / f.name)
        page = build_html(md, figs, a.date, a.doi, a.kicker, a.version, a.year)
        html_path = Path(tmp) / "paper.html"
        html_path.write_text(page, encoding="utf-8")
        if a.keep_html:
            shutil.copyfile(html_path, a.keep_html)
        tmp_pdf = Path(tmp) / "paper.pdf"
        print_pdf(a.chrome, html_path, tmp_pdf, Path(tmp) / "chrome-profile")
        add_author(tmp_pdf, AUTHOR, os.environ.get("SOURCE_DATE_EPOCH"))
        shutil.copyfile(tmp_pdf, out)
    print("wrote", out)


if __name__ == "__main__":
    main()

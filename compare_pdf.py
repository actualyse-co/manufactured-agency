#!/usr/bin/env python3
"""Compare two PDFs and print a readable report.

Checks: page count, per-page extracted text (whitespace and line-end hyphenation
normalised), reading order over the whole document, link targets, embedded
fonts, image count per page, metadata. Uses poppler (pdftotext, pdfinfo,
pdffonts, pdfimages) plus a small built-in reader for link annotations.

Exit status: 0 if no differences were found, 1 otherwise.
"""

import argparse
import difflib
import re
import subprocess
import sys
import zlib
from collections import Counter


def run(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


# ---------------------------------------------------------------- text

def normalise(text):
    text = text.replace("­", "")
    text = re.sub("‐[ \t]*\n\\s*", "", text)                # hyphen inserted by line breaking
    text = re.sub(r"(?<=\w)-[ \t]*\n\s*(?=\w)", "-", text)     # real hyphen at a line end
    text = text.replace("‐", "-")
    return re.sub(r"\s+", " ", text).strip()


def page_texts(pdf):
    # -raw keeps content-stream (reading) order and does not merge hyphenated lines,
    # so it is not affected by pdftotext's block detection.
    raw = run("pdftotext", "-raw", "-enc", "UTF-8", pdf, "-")
    pages = raw.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return [normalise(p) for p in pages]


def word_diff(a, b, context=6, limit=12):
    """Return (changed_word_count, [hunk strings])."""
    wa, wb = a.split(), b.split()
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    changed, hunks = 0, []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        changed += max(i2 - i1, j2 - j1)
        if len(hunks) < limit:
            pre = " ".join(wa[max(0, i1 - context):i1])
            hunks.append("    ...%s [-%s-] {+%s+} %s..." % (
                pre, " ".join(wa[i1:i2])[:300], " ".join(wb[j1:j2])[:300], " ".join(wa[i2:i2 + context])))
    return changed, hunks


# ---------------------------------------------------------------- PDF objects (links)

def pdf_objects(path):
    data = open(path, "rb").read()
    objs = {}
    for m in re.finditer(rb"(?<![\d])(\d+)\s+(\d+)\s+obj\b(.*?)endobj", data, re.S):
        objs[int(m.group(1))] = m.group(3)
    # objects stored inside object streams
    for num, body in list(objs.items()):
        if b"/ObjStm" not in body:
            continue
        sm = re.search(rb"stream\r?\n", body)
        try:
            raw = zlib.decompress(body[sm.end():])
        except Exception:
            continue
        n = int(re.search(rb"/N (\d+)", body).group(1))
        first = int(re.search(rb"/First (\d+)", body).group(1))
        nums = list(map(int, raw[:first].split()))
        pairs = list(zip(nums[0::2], nums[1::2]))
        for k, (onum, off) in enumerate(pairs[:n]):
            end = pairs[k + 1][1] if k + 1 < len(pairs) else len(raw) - first
            objs.setdefault(onum, raw[first + off:first + end])
    return data, objs


def page_order(data, objs):
    root = int(re.findall(rb"/Root (\d+) \d+ R", data)[-1])
    pages = []

    def walk(o):
        b = objs[o]
        if re.search(rb"/Type\s*/Pages", b):
            kids = re.search(rb"/Kids\s*\[(.*?)\]", b, re.S).group(1)
            for k in re.findall(rb"(\d+) \d+ R", kids):
                walk(int(k))
        else:
            pages.append(o)
    walk(int(re.search(rb"/Pages (\d+) \d+ R", objs[root]).group(1)))
    return pages


def pdf_unescape(s):
    s = re.sub(rb"\\([()\\])", rb"\1", s)
    return s.decode("latin-1")


def links(path):
    """Per page list of link targets (URI or internal destination), in annotation order."""
    data, objs = pdf_objects(path)
    out = []
    for p in page_order(data, objs):
        b = objs[p]
        m = re.search(rb"/Annots\s*(\[.*?\]|\d+ \d+ R)", b, re.S)
        targets = []
        if m:
            arr = m.group(1)
            if not arr.startswith(b"["):
                arr = objs[int(arr.split()[0])]
            for r in re.findall(rb"(\d+) \d+ R", arr):
                a = objs.get(int(r), b"")
                if b"/Link" not in a:
                    continue
                u = re.search(rb"/URI\s*\(((?:\\.|[^\\)])*)\)", a, re.S)
                if u:
                    targets.append(pdf_unescape(u.group(1)))
                else:
                    d = re.search(rb"/Dest\s*(\[[^\]]*\]|/\S+|\((?:\\.|[^\\)])*\))", a)
                    targets.append("internal:" + (d.group(1).decode("latin-1") if d else "?"))
        out.append(targets)
    return out


def struct_summary(path):
    data, objs = pdf_objects(path)
    tags = Counter()
    for b in objs.values():
        if b"/StructElem" in b or (b"/S /" in b and b"/P " in b):
            m = re.search(rb"/S\s*/(\w+)", b)
            if m:
                tags[m.group(1).decode()] += 1
    return tags


# ---------------------------------------------------------------- fonts, images, metadata

def fonts(pdf):
    rows = run("pdffonts", pdf).splitlines()[2:]
    c = Counter()
    for r in rows:
        parts = r.split()
        name = re.sub(r"^[A-Z]{6}\+", "", parts[0])
        ftype = " ".join(parts[1:-5]) if len(parts) > 6 else parts[1]
        ftype = re.sub(r"\s+(Custom|Identity-H|Builtin|WinAnsi|MacRoman|Standard)$", "", ftype)
        c[(name, ftype)] += 1
    return c


def images_per_page(pdf, npages):
    counts = [0] * npages
    for r in run("pdfimages", "-list", pdf).splitlines()[2:]:
        parts = r.split()
        if len(parts) > 2 and parts[2] == "image":
            counts[int(parts[0]) - 1] += 1
    return counts


def metadata(pdf):
    info = {}
    for line in run("pdfinfo", pdf).splitlines():
        k, _, v = line.partition(":")
        info[k.strip()] = v.strip()
    keys = ["Title", "Author", "Subject", "Keywords", "Creator", "Producer", "Tagged", "Pages",
            "Page size", "PDF version"]
    return {k: info.get(k, "(none)") for k in keys}


# ---------------------------------------------------------------- report

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference PDF (e.g. the published one)")
    ap.add_argument("b", help="candidate PDF (e.g. the rebuild)")
    ap.add_argument("--hunks", type=int, default=12, help="max text hunks shown per page")
    args = ap.parse_args()
    A, B = args.a, args.b
    problems = 0

    print("A:", A)
    print("B:", B)

    print("\n== Metadata")
    ma, mb = metadata(A), metadata(B)
    for k in ma:
        flag = "  " if ma[k] == mb[k] else "!="
        print("%s %-12s A: %s" % (flag, k, ma[k]))
        if ma[k] != mb[k]:
            print("   %-12s B: %s" % ("", mb[k]))
            problems += 1

    ta, tb = page_texts(A), page_texts(B)
    print("\n== Pages: A=%d B=%d %s" % (len(ta), len(tb), "(same)" if len(ta) == len(tb) else "(DIFFERENT)"))
    if len(ta) != len(tb):
        problems += 1

    print("\n== Text, whole document in reading order (pagination ignored)")
    n, hunks = word_diff(" ".join(ta), " ".join(tb), limit=args.hunks)
    print("   words A=%d B=%d, differing words=%d" % (len(" ".join(ta).split()), len(" ".join(tb).split()), n))
    for h in hunks:
        print(h)
    problems += bool(n)

    print("\n== Text per page (same page number)")
    same_pages = 0
    for i in range(max(len(ta), len(tb))):
        a = ta[i] if i < len(ta) else ""
        b = tb[i] if i < len(tb) else ""
        if a == b:
            same_pages += 1
            continue
        n, hunks = word_diff(a, b, limit=args.hunks)
        print("   page %d: %d differing words" % (i + 1, n))
        for h in hunks:
            print(h)
    print("   identical pages: %d of %d" % (same_pages, max(len(ta), len(tb))))
    nows = lambda s: re.sub(r"\s+", "", s)
    same_chars = sum(1 for i in range(min(len(ta), len(tb))) if nows(ta[i]) == nows(tb[i]))
    print("   identical pages ignoring all whitespace (inter-word spacing as guessed by pdftotext): %d of %d"
          % (same_chars, max(len(ta), len(tb))))
    problems += same_pages != max(len(ta), len(tb))

    print("\n== Links")
    la, lb = links(A), links(B)
    fa, fb = [u for p in la for u in p], [u for p in lb for u in p]
    print("   annotations A=%d B=%d; distinct targets A=%d B=%d" % (len(fa), len(fb), len(set(fa)), len(set(fb))))
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    for u in only_a:
        print("   only in A:", u)
    for u in only_b:
        print("   only in B:", u)
    for i in range(max(len(la), len(lb))):
        pa = la[i] if i < len(la) else []
        pb = lb[i] if i < len(lb) else []
        if pa != pb:
            print("   page %d: A has %d, B has %d annotations%s" % (
                i + 1, len(pa), len(pb), "" if sorted(set(pa)) != sorted(set(pb)) else " (same targets)"))
    problems += bool(only_a or only_b) + (fa != fb)

    print("\n== Embedded fonts (name, type: count of font objects)")
    ca, cb = fonts(A), fonts(B)
    for key in sorted(set(ca) | set(cb)):
        flag = "  " if ca[key] == cb[key] else "!="
        print("%s %-28s %-14s A=%-3d B=%d" % (flag, key[0], key[1], ca[key], cb[key]))
    if set(ca) != set(cb):
        problems += 1
        print("   font set differs")
    else:
        print("   same set of font names and types")

    print("\n== Images per page")
    ia, ib = images_per_page(A, len(ta)), images_per_page(B, len(tb))
    print("   A:", {i + 1: n for i, n in enumerate(ia) if n})
    print("   B:", {i + 1: n for i, n in enumerate(ib) if n})
    if ia != ib:
        problems += 1

    print("\n== Tagged structure (structure element types: A / B)")
    sa, sb = struct_summary(A), struct_summary(B)
    diffs = ["%s %d/%d" % (k, sa[k], sb[k]) for k in sorted(set(sa) | set(sb)) if sa[k] != sb[k]]
    print("   " + ("identical counts" if not diffs else "differs: " + ", ".join(diffs)))

    print("\n== Result:", "no differences" if not problems else "%d difference group(s)" % problems)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()

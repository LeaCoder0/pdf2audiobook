#!/usr/bin/env python3
"""pdf2audiobook — turn a PDF or EPUB you own into one MP3 per chapter with an offline voice (Kokoro, CPU).

Chapters come from the PDF's bookmarks (any nesting depth), the chapter headings at the top of pages, or the
table of contents matched to page tops (--split auto picks whichever finds the most chapters). Text is
extracted with pdftotext and cleaned: running headers/footers and page numbers removed, line wraps joined,
drop-cap glitches ("Iwalked") fixed. It is spoken paragraph by paragraph and written as tagged MP3s.

  pdf2audiobook BOOK.pdf --list                       # the track plan
  pdf2audiobook BOOK.pdf --sample OUT.mp3             # ~60s of the first track
  pdf2audiobook BOOK.pdf -o DIR [--voice am_echo] [--speed 1.0] [--only 1,3-5] [--jobs 4 --threads 3]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
MODEL, VOICES = HERE / "models/kokoro-v1.0.onnx", HERE / "models/voices-v1.0.bin"
SKIP_DEFAULT = (r"^(endnotes|notes|footnotes|acknowledg|publishing details|copyright|contents|index|about the "
                r"author|title( page)?$|cover|description$|dedication|untitled|bibliography|references|also by|end user licen|table of contents)")
WORDS_FILE = Path("/usr/share/dict/words")
SR = 24000
MIN_WORDS = 300

# a page whose first real line looks like this starts a section (headings mode); end-matter starts a skipped one
HEAD_RX = re.compile(
    r"^(chapter\s+([0-9]+|[ivxlc]+|[a-z]+(-[a-z]+)?)\b.*|commentary on (the )?(chapter\s+\d+|introduction).*"
    r"|introduction\b.*|preface\b.*|foreword\b.*|prologue\b.*|epilogue\b.*|afterword\b.*|postscript\b.*"
    r"|conclusions?\b.*|appendix(es)?\b.*|part\s+([0-9]+|[ivx]+|one|two|three|four|five|six|seven)\b.*"
    r"|notes|endnotes|index|acknowledg\w*|bibliography|references)$", re.I)
PAGE_NUM_RX = re.compile(r"^[\[(]?([0-9]{1,4}|[ivxlcdm]{1,7})[\])]?$|^[•·*]+$", re.I)


@dataclass
class Track:
    title: str
    first: int          # 1-based page numbers, inclusive
    last: int
    paras: list[str]

    @property
    def words(self) -> int:
        return sum(len(p.split()) for p in self.paras)


# ----------------------------------------------------------------------------- pages

class Book:
    """All pages' lines (pdftotext, reading order), with running headers/footers detected."""

    def __init__(self, pdf: Path):
        self.pdf = pdf
        raw = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        self.pages = [[ln.strip() for ln in pg.splitlines()] for pg in raw.split("\f")]
        if self.pages and not any(self.pages[-1]):
            self.pages.pop()
        self.n = len(self.pages)
        self._furniture = self._find_furniture()

    @staticmethod
    def _key(line: str) -> str:
        return re.sub(r"[^a-z]+", " ", line.lower()).strip()

    def _find_furniture(self) -> set[str]:
        """Keys of lines that repeat in the top/bottom 3 lines of many pages: running heads, book title, etc."""
        cnt: Counter = Counter()
        for pg in self.pages:
            real = [ln for ln in pg if ln]
            for ln in set(real[:3] + real[-3:]):
                k = self._key(ln)
                if k and len(ln) <= 70:
                    cnt[k] += 1
        need = max(4, int(0.02 * self.n))
        return {k for k, c in cnt.items() if c >= need}

    def head(self, i: int, k: int = 1) -> list[str]:
        """First k meaningful lines of page i (0-based): page numbers and bullets skipped."""
        out = []
        for ln in self.pages[i]:
            if ln and not PAGE_NUM_RX.match(ln):
                out.append(ln)
                if len(out) == k:
                    break
        return out

    def body(self, first: int, last: int) -> list[str]:
        """Clean lines of pages first..last (1-based), blank lines kept as paragraph breaks."""
        out: list[str] = []
        for i in range(first - 1, last):
            pg = self.pages[i]
            real_idx = [j for j, ln in enumerate(pg) if ln]
            edge = set(real_idx[:3] + real_idx[-3:])
            for j, ln in enumerate(pg):
                if not ln:
                    out.append("")
                    continue
                if PAGE_NUM_RX.match(ln):
                    continue
                if j in edge and self._key(ln) in self._furniture:
                    continue
                if len(re.findall(r"\b[A-Z]\b", ln)) >= 4 and re.search(r"(\b[A-Z] ){3,}", ln):
                    continue                       # letter-spaced display heads: "T H E  H A R D E R ..."
                out.append(ln)
            out.append("\x00")                     # page break marker
        return out


def strip_heading(lines: list[str], title: str) -> list[str]:
    """Drop the chapter heading printed at the top of the first page (the title is announced separately):
    leading lines whose words all occur in the title, and decorative fragments like 'ap t er T wo'."""
    tw = set(Book._key(title).split()) | {"chapter", "part", "one", "two", "three", "four", "five", "six",
                                           "seven", "eight", "nine", "ten"}
    out, i, dropped = list(lines), 0, 0
    while i < len(out) and dropped < 8 and out[i] != "\x00":
        ln = out[i]
        if not ln:
            i += 1
            continue
        words = Book._key(ln).split()
        toks = ln.split()
        garbled = len(ln) <= 24 and toks and sum(len(t) for t in toks) / len(toks) < 2.6
        if (words and set(words) <= tw) or garbled or not words:
            out.pop(i)
            dropped += 1
            continue
        break
    return out


def decap(p: str) -> str:
    """'THE VERY LONG STORY about a lighthouse' -> 'The very long story about a lighthouse' (runs of 3+
    capitalised words; single acronyms like S&P or IBM stay)."""
    def fix(m: re.Match) -> str:
        t = m.group(0).lower()
        return t[:1].upper() + t[1:] if m.start() == 0 else t
    return re.sub(r"\b[A-Z][A-Z’']+(?:\s+[A-Z][A-Z’']+){2,}\b", fix, p)


def paragraphs(lines: list[str]) -> list[str]:
    """Lines -> paragraphs: wraps joined, hyphen line-ends kept, paragraphs split by a page break re-joined."""
    paras, cur = [], ""
    for ln in lines:
        if ln == "\x00":
            if cur:
                paras.append(cur)
                cur = ""
            paras.append("\x00")
            continue
        if not ln:
            if cur:
                paras.append(cur)
                cur = ""
            continue
        if cur.endswith("-") and re.search(r"[a-z]-$", cur):
            cur += ln
        else:
            cur = f"{cur} {ln}" if cur else ln
    if cur:
        paras.append(cur)
    merged: list[str] = []
    after_break = False
    for p in paras:
        if p == "\x00":
            after_break = True
            continue
        if merged and after_break and not re.search(r"[.!?:”\"’)]$", merged[-1]) and p[:1].islower():
            merged[-1] += " " + p
        elif merged and after_break and merged[-1].endswith("-") and re.search(r"[a-z]-$", merged[-1]):
            merged[-1] += p
        else:
            merged.append(p)
        after_break = False
    out = []
    for p in merged:
        p = re.sub(r"[*†‡]+", "", p)               # footnote marks
        p = re.sub(r"\s+", " ", p).strip()
        if p:
            out.append(decap(fix_dropcap(p)))
    return out


# ----------------------------------------------------------------------------- chapter splitting

def _ranges(n_pages: int, marks: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
    marks = sorted({(p, t) for t, p in marks})
    marks = [(t, p) for p, t in marks]
    out = []
    for i, (t, p) in enumerate(marks):
        end = marks[i + 1][1] - 1 if i + 1 < len(marks) else n_pages
        if end >= p:
            out.append((t, p, end))
    return out


CHAPTERISH = re.compile(r"^(chapter\s+\S+|\d{1,2}\s*[.:]\s+\S)", re.I)


def split_outline(book: Book, reader: PdfReader) -> list[tuple[str, int, int]]:
    """Bookmarks at the depth that holds the chapters (most 'Chapter N' / 'N. Title' entries), plus everything
    shallower (front matter, parts)."""
    flat: list[tuple[int, str, int]] = []

    def walk(o, d):
        for x in o:
            if isinstance(x, list):
                walk(x, d + 1)
            else:
                try:
                    flat.append((d, x.title.strip(), reader.get_destination_page_number(x) + 1))
                except Exception:
                    pass
    walk(reader.outline, 0)
    if not flat:
        return []
    by_depth = Counter(d for d, t, _ in flat if CHAPTERISH.match(t))
    # the shallowest depth with real chapters; deeper numbered entries are sections inside them
    level = min((d for d, c in by_depth.items() if c >= 3), default=0)
    return _ranges(book.n, [(t, p) for d, t, p in flat if d <= level])


def split_headings(book: Book) -> list[tuple[str, int, int]]:
    """A page whose first real line is a chapter-like heading starts a section, unless it repeats the
    current section's heading (a running head)."""
    marks, cur = [], None
    for i in range(book.n):
        top = book.head(i, 3)
        if not top or not HEAD_RX.match(top[0]):
            continue
        key = Book._key(top[0])
        if key == cur:
            continue
        cur = key
        title = top[0].rstrip(":")
        if re.fullmatch(r"(chapter|part)\s+\S+", title, re.I) and len(top) > 1:
            title += ". " + top[1]                 # "CHAPTER 1" + "The Lighthouse Keeper: ..."
        marks.append((title, i + 1))
    return _ranges(book.n, marks)


def _toc_pages(book: Book) -> list[int]:
    start = next((i for i in range(min(30, book.n)) if any(Book._key(l) in ("contents", "table of contents")
                                                           for l in book.head(i, 3))), None)
    if start is None:
        return []
    pages = [start]
    for i in range(start + 1, min(book.n, start + 12)):      # following pages that still look like a contents list
        lines = [l for l in book.pages[i] if l]
        nums = sum(1 for l in lines if re.search(r"(^|\s)\d{1,3}$", l) or re.match(r"\d{1,2}\.\s+\S", l))
        if lines and nums >= max(3, len(lines) // 5):
            pages.append(i)
        else:
            break
    return pages


def _roman(s: str) -> int | None:
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    s = s.lower()
    if not s or any(ch not in vals for ch in s):
        return None
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = vals[a]
        total += -v if b in vals and vals[b] > v else v
    return total


def _page_offset(book: Book, roman: bool = False) -> int | None:
    """PDF page index minus printed page number, voted from the numbers printed at page tops/bottoms
    (roman=True: front-matter numerals like [XII])."""
    votes: Counter = Counter()
    for i, pg in enumerate(book.pages):
        real = [l for l in pg if l]
        for l in real[:2] + real[-2:]:
            m = re.fullmatch(r"[\[(]?([ivxlc]{1,7})[\])]?" if roman else r"[\[(]?(\d{1,4})[\])]?", l, re.I)
            if m:
                n = _roman(m.group(1)) if roman else int(m.group(1))
                if n:
                    votes[(i + 1) - n] += 1
    if not votes:
        return None
    off, c = votes.most_common(1)[0]
    return off if c >= (3 if roman else 10) else None


def split_toc(book: Book) -> list[tuple[str, int, int]]:
    """From the contents pages. With printed page numbers ('Chapter Two / A Quiet Harbour / 9') they map to PDF
    pages via the printed-number offset; without them, entries are matched to the page whose top starts with the
    title ('7. The Storm Arrives')."""
    toc = _toc_pages(book)
    if not toc:
        return []
    lines = [l for i in toc for l in book.pages[i] if l]
    entries: list[tuple[str, int | None]] = []
    acc: list[str] = []
    for l in lines:
        if Book._key(l) in ("contents", "table of contents") or re.fullmatch(r"[\[(][ivxlcdm]+[\])]", l, re.I) \
                or re.search(r"(\b[A-Z] ){3,}", l):
            continue
        m = re.fullmatch(r"(.*?)\s*\.*\s*(\d{1,3}|[ivxlc]{1,6})", l)
        if m and (m.group(1) or acc) and (m.group(2).isdigit() or not m.group(1) or m.group(1).endswith(" ")):
            title = " ".join(acc + ([m.group(1)] if m.group(1) else []))
            num = int(m.group(2)) if m.group(2).isdigit() else -(_roman(m.group(2)) or 0)
            entries.append((title, num))        # negative = roman (front matter)
            acc = []
        elif re.fullmatch(r"\d{1,2}\.\s+.{4,}", l):
            if acc:
                entries.append((" ".join(acc), None))
            acc = [l]
        else:
            acc.append(l)
    if acc:
        entries.append((" ".join(acc), None))
    nice = lambda t: re.sub(r"^((chapter|part)\s+\S+)\s+", r"\1. ", t, flags=re.I)  # noqa: E731
    numbered = [(t, n) for t, n in entries if n is not None]
    off, roff = _page_offset(book), _page_offset(book, roman=True)
    if len(numbered) >= 5 and off is not None:
        marks = []
        for t, n in numbered:
            pg = (-n + roff) if n < 0 and roff is not None else (n + off if n > 0 else None)
            if pg and 1 <= pg <= book.n:
                marks.append((nice(t), pg))
        return _ranges(book.n, marks)
    # no page numbers: every contents line is its own entry, matched to page tops in order
    entries = [(l, None) for l in lines if Book._key(l) not in ("contents", "table of contents")
               and not PAGE_NUM_RX.match(l) and not re.fullmatch(r"<\d+>", l)]
    marks, start = [], toc[-1] + 1
    for e, _ in entries:
        k = Book._key(re.sub(r"^\d{1,2}\.\s+", "", e))[:40]
        for p in range(start, book.n):
            if k and Book._key(" ".join(book.head(p, 2))).startswith(k):
                marks.append((e, p + 1))
                start = p + 1
                break
    return _ranges(book.n, marks)


# ----------------------------------------------------------------------------- EPUB

from html import unescape
from html.parser import HTMLParser
import posixpath
import zipfile

SKIP_TAGS = {"sup", "script", "style", "table", "figure", "img", "svg", "nav"}
SKIP_TYPES = ("rearnote", "footnote", "endnote", "noteref", "pagebreak", "toc", "index")
BLOCKS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "div", "section", "tr", "br", "header",
          "aside", "dd", "dt", "figcaption"}


class _Text(HTMLParser):
    """XHTML -> paragraphs. Skips footnote refs/notes, page-break anchors, tables, figures, the chapter's <h1>
    (announced separately) and bold-only pull-quotes (they repeat the text)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.paras: list[str] = []
        self.cur: list[str] = []
        self.skip = 0                    # depth inside skipped elements
        self.stack: list[tuple[str, bool]] = []
        self.quote: list[list] = []      # per open blockquote: [all text, bold text, paragraphs before]
        self.bold = 0

    def _flush(self):
        t = re.sub(r"\s+", " ", "".join(self.cur)).strip()
        if t:
            self.paras.append(t)
        self.cur = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        typ = (a.get("epub:type") or "") + " " + (a.get("role") or "")
        skipped = self.skip > 0 or tag in SKIP_TAGS or tag == "h1" or any(t in typ for t in SKIP_TYPES)
        if tag in ("br", "img", "hr", "meta", "link"):       # void elements: never pushed
            if tag == "br" and not self.skip:
                self.cur.append(" ")
            return
        if tag in BLOCKS and not self.skip:
            self._flush()
        if tag == "blockquote":
            self._flush()
            self.quote.append(["", "", len(self.paras)])   # text, bold text, paragraphs before the quote
        if tag in ("b", "strong"):
            self.bold += 1
        self.stack.append((tag, skipped and self.skip == 0))
        if skipped and self.skip == 0:
            self.skip = 1
        elif self.skip:
            self.skip += 1

    def handle_endtag(self, tag):
        if not self.stack or tag in ("br", "img", "hr", "meta", "link"):
            return
        while self.stack:                                    # tolerate unclosed tags
            t, opened_skip = self.stack.pop()
            if self.skip:
                self.skip -= 1
            if tag in ("b", "strong") and t == tag:
                self.bold = max(0, self.bold - 1)
            if t == "blockquote" and self.quote:
                allt, boldt, before = self.quote.pop()
                if allt.strip() and re.sub(r"\s+", "", allt) == re.sub(r"\s+", "", boldt):
                    self.cur = []                            # bold-only pull-quote: drop exactly its own text
                    del self.paras[before:]
            if t == tag:
                break
        if tag in BLOCKS and not self.skip:
            self._flush()

    def handle_data(self, data):
        if self.skip:
            return
        self.cur.append(data)
        for q in self.quote:
            q[0] += data
            if self.bold:
                q[1] += data


def epub_tracks(path: Path, skip: str) -> tuple[list[Track], dict]:
    """Chapters = the navigation's top-level entries; each runs through the spine to the next entry's file."""
    z = zipfile.ZipFile(path)
    container = z.read("META-INF/container.xml").decode("utf-8", "replace")
    opf_path = re.search(r'full-path="([^"]+)"', container).group(1)
    base = posixpath.dirname(opf_path)
    opf = z.read(opf_path).decode("utf-8", "replace")
    j = lambda h: posixpath.normpath(posixpath.join(base, unescape(h).split("#")[0]))  # noqa: E731
    items = {}
    for m in re.finditer(r"<item\b[^>]*>", opf):
        tag = m.group(0)
        iid, href = re.search(r'\bid="([^"]+)"', tag), re.search(r'\bhref="([^"]+)"', tag)
        if iid and href:
            items[iid.group(1)] = j(href.group(1))
    spine = [items[i] for i in re.findall(r'<itemref\b[^>]*idref="([^"]+)"', opf) if i in items]
    meta = {k: unescape(m.group(1).strip()) for k in ("title", "creator")
            if (m := re.search(rf"<dc:{k}[^>]*>(.*?)</dc:{k}>", opf, re.S))}
    nav: list[tuple[str, str]] = []
    ncx_id = re.search(r'<spine\b[^>]*toc="([^"]+)"', opf)
    if ncx_id and ncx_id.group(1) in items:
        ncx = z.read(items[ncx_id.group(1)]).decode("utf-8", "replace")
        navmap = re.search(r"<navMap>(.*)</navMap>", ncx, re.S).group(1)
        depth = 0
        for m in re.finditer(r"<navPoint\b|</navPoint>|<text>(.*?)</text>.*?<content src=\"([^\"]+)\"", navmap, re.S):
            tok = m.group(0)
            if tok.startswith("<navPoint"):
                depth += 1
            elif tok == "</navPoint>":
                depth -= 1
            elif depth == 1:
                ncx_dir = posixpath.dirname(items[ncx_id.group(1)])
                src = posixpath.normpath(posixpath.join(ncx_dir, unescape(m.group(2)).split("#")[0]))
                nav.append((re.sub(r"\s*-\s+", "-", unescape(m.group(1)).strip()), src))
    if not nav:                                              # no NCX: one track per spine file
        nav = [(posixpath.basename(f), f) for f in spine]
    starts = {src: t for t, src in reversed(nav)}
    rx = re.compile(skip, re.I)
    tracks, cur = [], None
    for idx, f in enumerate(spine, 1):
        if f in starts:
            cur = Track(starts[f], idx, idx, [])
            tracks.append(cur)
        if cur is None:
            continue
        cur.last = idx
        parser = _Text()
        parser.feed(z.read(f).decode("utf-8", "replace"))
        parser._flush()
        cur.paras += [decap(fix_dropcap(p)) for p in parser.paras]
    tracks = [t for t in tracks if not rx.search(t.title) and t.words >= MIN_WORDS]
    return tracks, meta


def plan_tracks(pdf: Path, mode: str, skip: str) -> tuple[list[Track], str]:
    if pdf.suffix.lower() == ".epub":
        return epub_tracks(pdf, skip)[0], "epub navigation"
    book, reader = Book(pdf), PdfReader(str(pdf))
    finders = {"outline": lambda: split_outline(book, reader), "headings": lambda: split_headings(book),
               "toc": lambda: split_toc(book)}
    rx = re.compile(skip, re.I)

    def build(ranges):
        tracks = [Track(t, f, l, paragraphs(strip_heading(book.body(f, l), t))) for t, f, l in ranges
                  if not rx.search(t)]
        return [t for t in tracks if t.words >= MIN_WORDS]
    if mode != "auto":
        return build(finders[mode]()), mode
    best: tuple[list[Track], str] = ([], "outline")
    for name, f in finders.items():
        tr = build(f())
        if len(tr) > len(best[0]):
            best = (tr, name)
    return best


# ----------------------------------------------------------------------------- text helpers

_words: set[str] | None = None


def _is_word(w: str) -> bool:
    global _words
    if _words is None:
        _words = set(WORDS_FILE.read_text(errors="ignore").lower().split()) if WORDS_FILE.exists() else set()
    return w.lower() in _words


def fix_dropcap(text: str) -> str:
    """'Iwalked to the harbour' -> 'I walked ...': a glued capital 'I'/'A' at the start of a paragraph,
    only when the glued form isn't a word and the remainder is."""
    def fix(m: re.Match) -> str:
        cap, rest = m.group(1), m.group(2)
        if WORDS_FILE.exists() and not _is_word(cap + rest) and _is_word(rest):
            return f"{cap} {rest}"
        return m.group(0)
    return re.sub(r"^([IA])([a-z]+)\b", fix, text)


def speakable(title: str) -> str:
    """'1. The First Morning' -> 'Chapter 1. The First Morning.'; '>' etc. read as words."""
    m = re.match(r"^(\d+)\.\s*(.+)$", title)
    t = f"Chapter {m.group(1)}. {m.group(2)}" if m else title
    if t.isupper():
        t = t.title()
    t = t.replace(">", " is greater than ").replace("&", " and ")
    return re.sub(r"\s+", " ", t).strip().rstrip(".") + "."


# ----------------------------------------------------------------------------- audio

def load_kokoro(threads: int = 0):
    from kokoro_onnx import Kokoro
    if not threads:
        return Kokoro(str(MODEL), str(VOICES))
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL), sess_options=so, providers=["CPUExecutionProvider"])
    return Kokoro.from_session(sess, str(VOICES))


def speak(k, text: str, voice, speed: float, lang: str) -> np.ndarray | None:
    """One paragraph -> audio; None for text with nothing to say (a lone dash, a symbol): the engine raises on it."""
    text = text.replace("&", " and ")
    if not re.search(r"[A-Za-z0-9]", text):
        return None
    try:
        a, _ = k.create(text, voice=voice, speed=speed, lang=lang)
    except ValueError as e:
        if "no phonemes" in str(e) or "Nothing to synthesize" in str(e):
            return None
        raise
    return a.astype(np.float32)


def synth(k, paras: list[str], voice, speed: float, lang: str, title: str | None, limit_s: float = 0) -> np.ndarray:
    gap, head = np.zeros(int(0.45 * SR), np.float32), np.zeros(int(1.0 * SR), np.float32)
    parts: list[np.ndarray] = []
    if title:
        a, _ = k.create(speakable(title), voice=voice, speed=speed, lang=lang)
        parts += [a.astype(np.float32), head]
    total = 0.0
    for p in paras:
        a = speak(k, p, voice, speed, lang)
        if a is None:
            continue
        parts += [a, gap]
        total += len(a) / SR
        if limit_s and total >= limit_s:
            break
    out = np.concatenate(parts) if parts else np.zeros(1, np.float32)
    if limit_s:                                   # samples: cut at the limit, with a short fade-out
        n = min(len(out), int((limit_s + 8) * SR))
        out = out[:n].copy()
        f = min(n, SR // 2)
        out[n - f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return out


def synth_to_wav(k, paras: list[str], voice, speed: float, lang: str, title: str | None, wav: Path) -> float:
    """Like synth(), but each paragraph's audio goes straight to a WAV file, so memory doesn't grow with the
    chapter's length. Returns the duration in seconds."""
    gap, head = np.zeros(int(0.45 * SR), np.float32), np.zeros(int(1.0 * SR), np.float32)
    n = 0
    with sf.SoundFile(str(wav), "w", samplerate=SR, channels=1, subtype="PCM_16") as f:
        if title:
            a, _ = k.create(speakable(title), voice=voice, speed=speed, lang=lang)
            f.write(a.astype(np.float32)); f.write(head)
            n += len(a) + len(head)
        for p in paras:
            a = speak(k, p, voice, speed, lang)
            if a is None:
                continue
            f.write(a); f.write(gap)
            n += len(a) + len(gap)
    return n / SR


def wav_to_mp3(wav: Path, out: Path, tags: dict[str, str]) -> None:
    meta = sum((["-metadata", f"{k}={v}"] for k, v in tags.items()), [])
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(wav), "-codec:a", "libmp3lame", "-q:a", "5",
                    *meta, str(out)], check=True)


def ffmpeg() -> str:
    """System ffmpeg, else the static one from the imageio-ffmpeg wheel (hosts without ffmpeg/sudo)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("pdf2audiobook: no ffmpeg; install it or `pip install imageio-ffmpeg` into the tool's venv")


def to_mp3(audio: np.ndarray, out: Path, tags: dict[str, str]) -> None:
    with tempfile.NamedTemporaryFile(suffix=".wav") as w:
        sf.write(w.name, audio, SR)
        meta = sum((["-metadata", f"{k}={v}"] for k, v in tags.items()), [])
        subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", w.name, "-codec:a", "libmp3lame", "-q:a", "5",
                        *meta, str(out)], check=True)


def resolve_voice(k, spec: str):
    """'am_michael' -> that voice; 'am_michael:0.5,am_fenrir:0.5' -> a weighted blend (weights normalised)."""
    if ":" not in spec and "," not in spec:
        return spec
    parts = []
    for item in spec.split(","):
        name, _, w = item.partition(":")
        parts.append((name.strip(), float(w or 1)))
    total = sum(w for _, w in parts)
    return sum(k.get_voice_style(n) * (w / total) for n, w in parts)


def parse_only(spec: str, n: int) -> set[int]:
    keep: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        keep.update(range(int(a), int(b or a) + 1))
    return {i for i in keep if 1 <= i <= n}


# ----------------------------------------------------------------------------- workers

_K = None
_CFG: dict = {}


def _init_worker(threads: int, cfg: dict) -> None:
    global _K, _CFG
    _K, _CFG = load_kokoro(threads), cfg


def _render(job: tuple[int, int, Track, str]) -> str:
    try:
        return _render_one(job)
    except Exception as e:                       # report and carry on with the other tracks
        return f"FAILED track {job[0]} ({job[2].title[:50]}): {type(e).__name__}: {e}"


def _render_one(job: tuple[int, int, Track, str]) -> str:
    i, n, t, out = job
    c = _CFG
    voice = resolve_voice(_K, c["voice"])
    out_p = Path(out)
    part = out_p.with_suffix(".part.mp3")
    with tempfile.TemporaryDirectory(dir=out_p.parent) as td:
        wav = Path(td) / "track.wav"
        secs = synth_to_wav(_K, t.paras, voice, c["speed"], c["lang"], t.title, wav)
        wav_to_mp3(wav, part, {"title": t.title, "album": c["album"], "artist": c["author"],
                               "album_artist": c["author"], "track": f"{i}/{n}", "genre": "Audiobook"})
    part.rename(out_p)
    return f"{out_p.name}  {secs / 60:5.1f} min"


def main() -> int:
    ap = argparse.ArgumentParser(prog="pdf2audiobook", description=__doc__.split("\n\n")[0])
    ap.add_argument("pdf", type=Path)
    ap.add_argument("-o", "--out", type=Path, help="output folder for the MP3s")
    ap.add_argument("--voice", default="af_heart",
                    help="Kokoro voice, or a blend like am_michael:0.5,am_fenrir:0.5 (default af_heart); --voices lists them")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lang", default=None, help="en-us (default) or en-gb (default for bf_/bm_ voices)")
    ap.add_argument("--split", default="auto", choices=["auto", "outline", "headings", "toc"],
                    help="how chapters are found (default auto: whichever finds the most)")
    ap.add_argument("--only", help="track numbers, e.g. 1,3-5")
    ap.add_argument("--skip", default=SKIP_DEFAULT, help="regex of section titles to leave out")
    ap.add_argument("--title", help="album title (default: PDF metadata title)")
    ap.add_argument("--author", help="artist tag (default: PDF metadata author)")
    ap.add_argument("--jobs", type=int, default=1, help="tracks rendered in parallel (default 1)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads per job (default: onnxruntime's choice)")
    ap.add_argument("--list", action="store_true", help="print the track plan and exit")
    ap.add_argument("--sample", type=Path, help="write ~60s of the first track to this MP3 and exit")
    ap.add_argument("--voices", action="store_true", help="list voices and exit")
    a = ap.parse_args()

    if a.voices:
        print(" ".join(load_kokoro().get_voices()))
        return 0
    if a.pdf.suffix.lower() == ".epub":
        em = epub_tracks(a.pdf, a.skip)[1]
        meta = {"/Title": em.get("title"), "/Author": em.get("creator")}
    else:
        meta = PdfReader(str(a.pdf)).metadata or {}
    album = a.title or re.sub(r"\s*-\s*(www\.)?[\w-]+\.(com|net|org)$", "", (meta.get("/Title") or a.pdf.stem)).split(":")[0].strip()
    author = a.author or meta.get("/Author") or ""
    lang = a.lang or ("en-gb" if a.voice.split(":")[0][:2] in ("bf", "bm") else "en-us")
    plan, how = plan_tracks(a.pdf, a.split, a.skip)
    if not plan:
        sys.exit("pdf2audiobook: no chapters found; try --split outline|headings|toc or check the PDF has text")
    if a.list or not (a.out or a.sample):
        print(f"{album} — {author}  (chapters from: {how})")
        for i, t in enumerate(plan, 1):
            print(f"{i:2d}. {t.title[:62]:62} p{t.first}-{t.last}  {t.words:6,} words  ~{t.words / 190:4.0f} min")
        tot = sum(t.words for t in plan)
        print(f"    {len(plan)} tracks, {tot:,} words, ~{tot / 190 / 60:.1f} h at speed 1.0")
        return 0
    if a.sample:
        k = load_kokoro(a.threads)
        t = plan[0]
        to_mp3(synth(k, t.paras, resolve_voice(k, a.voice), a.speed, lang, t.title, limit_s=55), a.sample,
               {"title": f"Sample ({a.voice})", "album": album, "artist": author})
        print(a.sample)
        return 0
    a.out.mkdir(parents=True, exist_ok=True)
    keep = parse_only(a.only, len(plan)) if a.only else set(range(1, len(plan) + 1))
    jobs = []
    for i, t in enumerate(plan, 1):
        if i not in keep:
            continue
        name = re.sub(r"[^\w .&'-]+", "", t.title)[:70].strip()
        out = a.out / f"{i:02d} - {name}.mp3"
        if out.exists():
            print(f"skip (exists) {out.name}", flush=True)
            continue
        jobs.append((i, len(plan), t, str(out)))
    jobs.sort(key=lambda j: -j[2].words)                  # longest first: better packing across workers
    cfg = {"voice": a.voice, "speed": a.speed, "lang": lang, "album": album, "author": author}
    if a.jobs <= 1:
        _init_worker(a.threads, cfg)
        for j in jobs:
            print(_render(j), flush=True)
        return 0
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.jobs, initializer=_init_worker, initargs=(a.threads, cfg)) as pool:
        for line in pool.imap_unordered(_render, jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

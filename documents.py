"""Read PDF and EPUB books into passages that keep their section and page."""

import bisect
import posixpath
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from pypdf import PdfReader

from evidence import NAME
from retrieval import _is_evidence, _split_long_text, mark_quotations


PARSER_VERSION = 5  # Raise this when changes here should re-read every book.
PASSAGE_CHARS = 1200
MIN_CHARS_PER_PAGE = 40  # Below this average, a PDF is probably a scan.
SUPPORTED = {".pdf", ".epub"}


class DocumentError(Exception):
    """A file that cannot be read, with an explanation for the user."""


def read_document(path):
    """Return {title, author, file_date, passages} for a PDF or EPUB."""
    reader = {".pdf": _read_pdf, ".epub": _read_epub}[path.suffix.lower()]
    try:
        metadata, blocks = reader(path)
        passages = build_passages(blocks)
    except DocumentError:
        raise
    except Exception as error:
        raise DocumentError(f"could not be read ({type(error).__name__}: {error})") from error

    if not passages:
        raise DocumentError("contains no readable text")
    metadata["title"] = metadata.get("title") or _title_from_name(path.stem)
    return {**metadata, "passages": passages}


def _title_from_name(name):
    # Book tools often add the author, or "Unknown", after a dash.
    name = re.sub(r"\s+-\s+Unknown$", "", name, flags=re.IGNORECASE)
    return re.sub(r"[\s_-]+", " ", name).strip()


def _clean(text):
    return re.sub(r"\s+", " ", (text or "").replace("\u00ad", "")).strip()


# =============================================
# PASSAGES
# =============================================

def _page_range(first, last):
    if first == last or not (first and last):
        return first or last
    prefix, start = first.rsplit(" ", 1)
    return f"{prefix.replace('p.', 'pp.')} {start}–{last.rsplit(' ', 1)[1]}"


# Contents pages, publishers' notices and catalogues are not evidence.
CONTENTS = re.compile(
    r"^(?:table of )?contents$|^table des mati[èe]res$|^sommaire$|^index$"
    r"|^copyright(?: page)?$|^(?:list of )?titles by ", re.IGNORECASE
)


MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|"
    r"December|janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|"
    r"novembre|décembre)"
)
WRITER_IN_HEADING = re.compile(
    rf"(?:\b[Bb]y|\b[Pp]ar)\s+(?P<by>{NAME})$|^(?P<name>{NAME},\s*\d{{4}})$"
)
SIGN_OFF = re.compile(rf"({NAME}),?\s+(?:\d{{1,2}}\s+)?({MONTH}),?\s+(\d{{4}})\W*$")
ADDED_PART = re.compile(
    r"^(?:introduct\w+|foreword|afterword|appendix|avant-propos|postface|annexe)\b",
    re.IGNORECASE,
)
UNKNOWN_WRITER = "not stated; possibly not the book's author"


def mark_writers(passages):
    """Record who wrote each part, when the book says so.

    Editions of older works often open with a modern introduction, which must
    not be attributed to the author on the cover.
    """
    parts = {}
    for passage in passages:
        parts.setdefault(passage["section"].split(" > ")[0], []).append(passage)

    for part, members in parts.items():
        writer = ""
        headings = {h for p in members for h in p["section"].split(" > ")} if part else set()
        found = [m for m in map(WRITER_IN_HEADING.search, sorted(headings)) if m]
        signed = SIGN_OFF.search(members[-1]["text"]) if part else None
        if len(found) == 1:
            writer = found[0].group("by") or found[0].group("name")
        elif not found and signed and not signed.group(1).startswith("The Author"):
            writer = f"{signed.group(1)}, {signed.group(3)}"
        elif ADDED_PART.match(part) and " — " not in part:
            writer = UNKNOWN_WRITER
        for passage in members:
            passage["writer"] = writer
    return passages


def build_passages(blocks):
    """Group (section, page, text) blocks into passages within one section.

    A passage may continue over a page break and then carries both pages.
    """
    groups = []
    for section, page, text in blocks:
        text = _clean(text)
        if not text or any(CONTENTS.match(part) for part in section.split(" > ")):
            continue
        if not groups or groups[-1][0] != section:
            groups.append((section, []))
        groups[-1][1].append((page, text))

    passages = []
    for section, parts in groups:
        starts, pages, offset = [], [], 0
        for page, text in parts:
            starts.append(offset)
            pages.append(page)
            offset += len(text) + 1
        whole = " ".join(text for _, text in parts)

        position = 0
        for piece in _split_long_text(whole, PASSAGE_CHARS):
            start = whole.index(piece, position)
            position = start + len(piece)
            first = pages[bisect.bisect_right(starts, start) - 1]
            last = pages[bisect.bisect_right(starts, position - 1) - 1]
            passages.append({
                "section": section,
                "page": _page_range(first, last),
                "text": piece,
            })
    # Fragments are dropped only now, since they may open a quotation.
    mark_writers(mark_quotations(passages))
    return [p for p in passages if _is_evidence(p["text"])]


# =============================================
# PDF
# =============================================

def _edge_key(line):
    """Make running headers comparable by ignoring their page numbers."""
    return re.sub(r"\d+", "#", _clean(line)).casefold()


def _strip_running_lines(pages, edge=3):
    """Remove headers, footers and page numbers repeated across pages."""
    counts = Counter()
    for lines in pages:
        counts.update({_edge_key(line) for line in lines[:edge] + lines[-edge:]})
    threshold = max(3, len(pages) * 0.2)

    result = []
    for lines in pages:
        kept = []
        for index, line in enumerate(lines):
            at_edge = index < edge or index >= len(lines) - edge
            key = _edge_key(line)
            if at_edge and (key in ("", "#") or counts[key] >= threshold):
                continue
            kept.append(line)
        result.append(kept)
    return result


def _join_lines(lines, vocabulary):
    """Join lines, undoing hyphenation only when the whole word is known."""
    text = "\n".join(line.strip() for line in lines)

    def join(match):
        whole = match.group(1) + match.group(2)
        return whole if whole.casefold() in vocabulary else f"{match.group(1)}-{match.group(2)}"

    return _clean(re.sub(r"(\w+)[-\u00ad]\n(\w+)", join, text))


def _outline_entries(reader):
    """Return (page index, section path) for each bookmark, in page order."""
    entries = []

    def walk(items, parents):
        path = parents
        for item in items:
            if isinstance(item, list):
                walk(item, path)
                continue
            path = [*parents, _clean(item.title)]
            try:
                page = reader.get_destination_page_number(item)
            except Exception:
                continue
            if page is not None and page >= 0:
                entries.append((page, path))

    try:
        walk(reader.outline, [])
    except Exception:
        return []  # A damaged outline only costs the section names.
    return sorted(entries, key=lambda entry: entry[0])


CONTENTS_LINE = re.compile(r"^(.*?)\s*\.{4,}\s*(?:\d+|[ivxlc]+)$", re.IGNORECASE)


def _letters(text):
    return re.sub(r"[\W_]+", "", text).casefold()


def _printed_contents(pages):
    """Return (index of the last contents page, chapter titles)."""
    last, titles = -1, []
    for index, lines in enumerate(pages[:15]):
        if sum(bool(CONTENTS_LINE.match(line.strip())) for line in lines) < 2:
            continue
        last, pending = index, ""
        for line in map(_clean, lines):
            match = CONTENTS_LINE.match(line)
            if match:
                titles.append(_clean(f"{pending} {match.group(1)}"))
                pending = ""
            elif CONTENTS.match(line):
                pending = ""  # Discards the running header above it too.
            else:
                pending = f"{pending} {line}"  # A title over two lines.
    return last, titles


def _attribution(lines):
    """Return a chapter's "V. I. Lenin (1901)" line, if it starts with one."""
    taken = []
    for line in map(_clean, lines[:3]):
        if len(line) > 70:
            break
        taken.append(line)
        if re.search(r"\(1[5-9]\d\d\)$|\(20\d\d\)$", line):
            return " ".join(taken)
    return ""


def _chapter_starts(pages):
    """Locate printed chapter titles: {page index: [(line index, section)]}."""
    contents_page, titles = _printed_contents(pages)
    starts = {}
    page, line = contents_page + 1, 0
    for title in titles:
        wanted = _letters(title)
        found = next((
            (p, i, i + size)
            for p in range(page, len(pages))
            for i in range(line if p == page else 0, len(pages[p]))
            for size in range(1, 5)
            if wanted and _letters("".join(pages[p][i:i + size])) == wanted
        ), None)
        if found:
            page, first, line = found
            attribution = _attribution(pages[page][line:])
            starts.setdefault(page, []).append(
                (first, f"{title} — {attribution}" if attribution else title))
    if starts:
        for index in range(contents_page + 1):
            starts.setdefault(index, []).insert(0, (0, "Contents" if index == contents_page else ""))
    return starts


def _page_name(index, label):
    # A label that differs from the position is the book's printed number.
    return f"p. {label}" if label != str(index + 1) else f"PDF p. {label}"


def _read_pdf(path):
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError("is password-protected")

    pages = [(page.extract_text() or "").splitlines() for page in reader.pages]
    if sum(len(line) for lines in pages for line in lines) < MIN_CHARS_PER_PAGE * len(pages):
        raise DocumentError("has little or no text; it is probably a scan and needs OCR first")

    pages = _strip_running_lines(pages)
    vocabulary = {
        word.casefold() for lines in pages for line in lines
        for word in re.findall(r"\w+", line)
    }
    outline = _outline_entries(reader)
    labels = reader.page_labels

    chapters = _chapter_starts(pages)
    if sum(map(len, chapters.values())) <= len(outline):
        chapters = {}  # The bookmarks are at least as detailed.

    blocks = []
    section = ""
    for index, lines in enumerate(pages):
        if chapters:
            page, start = _page_name(index, labels[index]), 0
            for line, name in chapters.get(index, []):
                blocks.append((section, page, _join_lines(lines[start:line], vocabulary)))
                section, start = name, line
            blocks.append((section, page, _join_lines(lines[start:], vocabulary)))
            continue
        text = _join_lines(lines, vocabulary)
        page = _page_name(index, labels[index])
        start = 0
        for _, parts in [entry for entry in outline if entry[0] == index]:
            # Text above a heading still belongs to the previous section.
            found = text.casefold().find(parts[-1].casefold(), start)
            if found > start:
                blocks.append((section, page, text[start:found]))
                start = found
            section = " > ".join(parts)
        blocks.append((section, page, text[start:]))

    info = reader.metadata or {}
    return {
        "title": _clean(str(info.get("/Title") or "")),
        "author": _clean(str(info.get("/Author") or "")) or None,
        "file_date": _clean(str(info.get("/CreationDate") or ""))[2:6] or None,
    }, blocks


# =============================================
# EPUB
# =============================================

class _ChapterParser(HTMLParser):
    """Turn one chapter into blocks, following headings and TOC anchors."""

    BLOCKS = {"p", "div", "li", "blockquote", "td", "section", "article", "br", "dd", "dt", "pre"}
    HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
    SKIPPED = {"head", "script", "style", "nav", "svg"}

    def __init__(self, toc, book_title, inherited):
        super().__init__(convert_charrefs=True)
        self.toc = toc
        self.book_title = book_title.casefold()
        self.base = toc.get("", inherited)
        self.headings = []
        self.page = None
        self.blocks = []
        self.buffer = []
        self.note = None
        self.skipping = 0
        self.heading_level = 0

    @property
    def section(self):
        return " > ".join(text for _, text in self.headings) or self.base

    def flush(self):
        text = _clean("".join(self.buffer))
        self.buffer = []
        if text:
            self.blocks.append((self.section, self.page, text))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIPPED:
            self.skipping += 1
            return
        if self.skipping:
            return
        if attrs.get("id") in self.toc and attrs.get("id"):
            self.flush()
            self.base = self.toc[attrs["id"]]
        if "pagebreak" in (attrs.get("epub:type") or "") or attrs.get("role") == "doc-pagebreak":
            self.flush()
            label = attrs.get("title") or attrs.get("aria-label") or ""
            number = re.search(r"\d+|\b[ivxlc]+\b", label)
            self.page = f"p. {number.group()}" if number else self.page
        if tag == "sup":
            self.note = []
        elif tag in self.HEADINGS:
            self.flush()
            self.heading_level = int(tag[1])
        elif tag in self.BLOCKS and not self.heading_level:
            self.flush()
        elif tag in self.BLOCKS:
            self.buffer.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIPPED:
            self.skipping = max(0, self.skipping - 1)
        elif self.skipping:
            return
        elif tag == "sup" and self.note is not None:
            note, self.note = "".join(self.note), None
            # Drop footnote markers, which would corrupt quotations.
            if not re.fullmatch(r"\W*(?:\d+|[a-z]|\*+)\W*", note.strip()):
                self.buffer.append(note)
        elif tag in self.HEADINGS and self.heading_level:
            text = _clean("".join(self.buffer))
            self.buffer = []
            level, self.heading_level = self.heading_level, 0
            if text and text.casefold() != self.book_title:
                self.headings = [h for h in self.headings if h[0] < level] + [(level, text)]
        elif tag in self.BLOCKS and not self.heading_level:
            self.flush()

    def handle_data(self, data):
        if not self.skipping:
            (self.buffer if self.note is None else self.note).append(data)


def _local(element):
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def _resolve(base, href):
    """Return (archive path, fragment) for a link inside the book."""
    parts = urlsplit(href)
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base), unquote(parts.path)))
    return path, unquote(parts.fragment)


class _NavParser(HTMLParser):
    """Collect links from an EPUB 3 navigation document."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links, self.href, self.text = [], None, []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href, self.text = dict(attrs).get("href"), []

    def handle_data(self, data):
        self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append((self.href, "".join(self.text)))
            self.href = None


def _table_of_contents(book, items):
    """Return {file: {anchor: title}} from the NCX or navigation document."""
    links = []
    for path, media_type, properties in items:
        if path not in book.namelist():
            continue
        if media_type == "application/x-dtbncx+xml":
            for point in ElementTree.fromstring(book.read(path)).iter():
                if _local(point) != "navPoint":
                    continue
                title = next((e.text for e in point.iter() if _local(e) == "text"), "")
                target = next((e.get("src") for e in point.iter() if _local(e) == "content"), None)
                if target:
                    links.append((path, target, title))
        elif "nav" in properties.split():
            parser = _NavParser()
            parser.feed(book.read(path).decode("utf-8", "replace"))
            links += [(path, href, title) for href, title in parser.links]

    toc = {}
    for base, href, title in links:
        path, fragment = _resolve(base, href)
        if _clean(title):
            toc.setdefault(path, {}).setdefault(fragment, _clean(title))
    return toc


def _read_epub(path):
    with zipfile.ZipFile(path) as book:
        names = set(book.namelist())
        if "META-INF/encryption.xml" in names:
            encrypted = book.read("META-INF/encryption.xml").decode("utf-8", "replace")
            # Encrypted fonts are harmless; encrypted chapters mean DRM.
            if re.search(r"URI=[\"'][^\"']+\.x?html?[\"']", encrypted, re.IGNORECASE):
                raise DocumentError("is protected by DRM")

        container = ElementTree.fromstring(book.read("META-INF/container.xml"))
        package_path = next(e.get("full-path") for e in container.iter() if _local(e) == "rootfile")
        package = ElementTree.fromstring(book.read(package_path))

        def values(name):
            found = (_clean("".join(e.itertext())) for e in package.iter() if _local(e) == name)
            return [value for value in found if value]

        title = next(iter(values("title")), "")
        manifest = {
            e.get("id"): (
                _resolve(package_path, e.get("href", ""))[0],
                e.get("media-type", ""),
                e.get("properties") or "",
            )
            for e in package.iter() if _local(e) == "item"
        }
        toc = _table_of_contents(book, manifest.values())

        blocks = []
        inherited, page = "", None
        for reference in (e for e in package.iter() if _local(e) == "itemref"):
            chapter, media_type, properties = manifest.get(reference.get("idref"), ("", "", ""))
            if chapter not in names or "html" not in media_type or "nav" in properties.split():
                continue
            parser = _ChapterParser(toc.get(chapter, {}), title, inherited)
            parser.page = page
            parser.feed(book.read(chapter).decode("utf-8", "replace"))
            parser.close()
            parser.flush()
            blocks += parser.blocks
            inherited, page = parser.section, parser.page

    return {
        "title": title,
        "author": ", ".join(values("creator")) or None,
        "file_date": next(iter(values("date")), "")[:4] or None,
    }, blocks

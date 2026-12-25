"""Bibliography, evidence rendering and citation checks.

Everything here is rule-based and cautious: when the page does not state
something explicitly, it is reported as unknown rather than guessed.
"""

import re
import unicodedata
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit


# =============================================
# SOURCE CATEGORIES
# =============================================

PROGRAMME = "Official organizational programme"
CONGRESS = "Congress document"
ORGANIZATIONAL = "Organizational publication"
INDIVIDUAL = "Individual author contribution"
HISTORICAL = "Historical theoretical text"
ACADEMIC = "Academic scholarship"
UNCLASSIFIED = "Unclassified"

OFFICIAL_CATEGORIES = {PROGRAMME, CONGRESS}

CATEGORY_NOTES = {
    ORGANIZATIONAL: "not established as an official position",
    INDIVIDUAL: "the author's argument, not an official position",
    HISTORICAL: "not an RCP/RCI document",
    UNCLASSIFIED: "status not established",
}

ORGANIZATION_HOSTS = {"marxist.ca", "marxist.com", "marxiste.qc.ca"}

ACADEMIC_HOSTS = {
    "doi.org", "jstor.org", "erudit.org", "cambridge.org",
    "tandfonline.com", "journals.openedition.org", "muse.jhu.edu",
}

# The Marx archive also hosts works by Engels, so it cannot settle authorship.
ARCHIVE_AUTHORS = {
    "marx": "Karl Marx and/or Friedrich Engels",
    "lenin": "Vladimir Lenin",
    "trotsky": "Leon Trotsky",
}

ORGANIZATION_NAME = (
    r"(?:RCI|RCP|IMT|Revolutionary Communist (?:International|Party)"
    r"|International Marxist Tendency)"
)
PROGRAMME_TITLE = re.compile(
    rf"^(?:the\s+)?(?:(?:programme?|manifesto|constitution|statutes)\s+of\s+"
    rf"(?:the\s+)?{ORGANIZATION_NAME}\b"
    rf"|{ORGANIZATION_NAME}\s+(?:programme?|manifesto|constitution)\b)",
    re.IGNORECASE,
)
CONGRESS_TITLE = re.compile(
    r"\bcongress\s+(?:document|resolution|theses)\b"
    r"|\b(?:resolution|theses|document)s?\s+(?:of|adopted (?:by|at))\s+"
    r"(?:the\s+)?(?:[\w-]+\s+){0,4}congress\b",
    re.IGNORECASE,
)

NAME_WORD = r"(?:[A-ZÀ-ÖØ-Þ][\w’'\-]+|[A-Z]\.)"
NAME = rf"{NAME_WORD}(?:\s+(?:(?:de|du|la|le|von|van)\s+)?{NAME_WORD}){{1,3}}"


# =============================================
# BIBLIOGRAPHY
# =============================================

def _host(url):
    host = (urlsplit(url or "").hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _matches_host(host, known):
    return any(host == item or host.endswith("." + item) for item in known)


def _plain(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"[*_#]", "", text)


def _archive_author(url):
    if not _matches_host(_host(url), {"marxists.org"}):
        return None
    match = re.match(r"/archive/([a-z]+)/", urlsplit(url).path)
    return ARCHIVE_AUTHORS.get(match.group(1)) if match else None


def identify_author(url, content):
    """Return (author, basis), or (None, None) when nothing is explicit."""
    author = _archive_author(url)
    if author:
        return author, "archive path"

    opening = _plain((content or "")[:2500])

    for line in [l.strip() for l in opening.splitlines() if l.strip()][:15]:
        match = re.fullmatch(rf"(?:By|BY|Par|Author:|Auteur\s?:)\s+({NAME})", line)
        if match:
            return match.group(1), "byline"

    # An introduction naming this article's author. Mentions of a book or film
    # are skipped: those name the author of the work under review.
    match = re.search(
        rf"\b(?:article|text|piece)\b([^.\n]{{0,200}}?)\bwritten by ({NAME})",
        opening,
    )
    if match and not re.search(r"\b(?:book|film|novel|play)\b", match.group(1)):
        return match.group(2), "introduction"

    match = re.search(rf"({NAME}) of the [^.\n]{{0,60}}?editorial board", opening)
    if match:
        return match.group(1), "introduction"

    return None, None


def identify_original_date(url, content):
    match = re.search(
        r"First Published\s*:?\s*([^\n]{4,100})",
        _plain((content or "")[:4000]),
        re.IGNORECASE,
    )
    if match:
        # Archive pages run several notes together on one line.
        date = re.split(
            r";|\s*(?:©|\bCopyright\b)|\s*\b(?:Source|Transcri\w+|Online Version|Translat\w+)\b",
            match.group(1),
        )[0].strip(" .,")
        if date:
            return date

    if _matches_host(_host(url), {"marxists.org"}):
        match = re.search(r"/works/(1[89]\d\d)/", urlsplit(url).path)
        if match:
            return f"{match.group(1)} (from archive path)"
    return None


def format_site_date(value):
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).date().isoformat()
    except (TypeError, ValueError):
        return str(value)


def classify_source(url, title, author):
    host = _host(url)
    if _archive_author(url):
        return HISTORICAL
    if _matches_host(host, ORGANIZATION_HOSTS):
        # The site alone never makes a text official: the title must say so.
        if PROGRAMME_TITLE.search(title or ""):
            return PROGRAMME
        if CONGRESS_TITLE.search(title or ""):
            return CONGRESS
        return INDIVIDUAL if author else ORGANIZATIONAL
    if _matches_host(host, ACADEMIC_HOSTS):
        return ACADEMIC
    return UNCLASSIFIED


def describe_source(source_id, url, title, content, site_date=None):
    title = (title or "Untitled").strip()
    publication = _host(url)
    if " | " in title:
        title, site_name = title.rsplit(" | ", 1)
        publication = f"{site_name.strip()} ({publication})"

    author, basis = identify_author(url, content)
    return {
        "source_id": source_id,
        "title": title,
        "author": author,
        "author_basis": basis,
        "publication": publication,
        "original_date": identify_original_date(url, content),
        "site_date": format_site_date(site_date),
        "url": url,
        "category": classify_source(url, title, author),
    }


def date_label(source):
    parts = []
    if source.get("original_date"):
        parts.append(f"original: {source['original_date']}")
    if source.get("site_date"):
        parts.append(f"website date (Tavily estimate): {source['site_date']}")
    return "; ".join(parts) or "not identified"


def source_link(source):
    if source.get("url"):
        return f"[{source['title']}]({source['url']})"
    return f"{source['title']} (library: {source['file']})"


def category_label(source):
    category = source.get("category", UNCLASSIFIED)
    note = CATEGORY_NOTES.get(category)
    return f"{category} ({note})" if note else category


# =============================================
# EVIDENCE GIVEN TO THE MODEL
# =============================================

UNKNOWN_AUTHOR = (
    "not identified. This may be a collection: where a Section names an author, "
    "attribute the passage to them; otherwise refer to the book by its title, and "
    "never speculate about its author"
)


def render_evidence(sources, passages):
    """Render passages by source, in document order, with gaps marked."""
    blocks = []
    for source in sources:
        chosen = sorted(
            (p for p in passages if p["source_id"] == source["source_id"]),
            key=lambda p: p["position"],
        )
        if not chosen:
            continue

        lines = [
            f"=== SOURCE {source['source_id']} ===",
            f"Title: {source['title']}",
            f"Author: {source['author'] or UNKNOWN_AUTHOR}",
            f"Publication: {source['publication']}",
            f"Date: {date_label(source)}",
            f"Category: {category_label(source)}",
        ]
        if source.get("truncated"):
            lines.append("Note: the end of this document was not available.")

        previous = 0
        for passage in chosen:
            if passage["position"] > previous + 1:
                lines.append("(passages omitted)")
            section = passage["section"] or "not identified"
            page = f" ({passage['page']})" if passage.get("page") else ""
            lines.append(f"\n[{passage['passage_id']}]{page} Section: {section}")
            if passage.get("writer"):
                known = not passage["writer"].startswith("not stated")
                lines.append(
                    f"This part was written by: {passage['writer']}. " + (
                        "Attribute it to that person, not to the author of the book."
                        if known else "Attribute it to the section, not to a person."
                    )
                )
            if passage.get("quotation"):
                lines.append(
                    "WARNING: this passage begins in the middle of a quotation, up to "
                    "the closing quotation mark. Those words belong to the person quoted, "
                    "whom the author may be refuting. It was introduced with: "
                    f"{passage['quotation']}"
                )
            lines.append(passage["text"])
            previous = passage["position"]
        if previous < chosen[-1]["total"]:
            lines.append("(passages omitted)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# =============================================
# CITATION CHECKS
# =============================================

PASSAGE_ID = re.compile(r"\bS(\d+)-P(\d+)\b", re.IGNORECASE)
QUOTATION = re.compile(r"“([^”\n]+)”|«([^»\n]+)»|\"([^\"\n]+)\"")
ORGANIZATION_CLAIM = re.compile(
    rf"\b{ORGANIZATION_NAME}(?:['’]s)?\s+(?:[\w-]+\s+){{0,3}}?"
    r"(?:positions?|argues?|holds?|maintains?|believes?|states?|advocates?"
    r"|considers?|views?|sees|calls? for|contends?|analysis|perspective|line)\b",
    re.IGNORECASE,
)
DISCLAIMER = re.compile(
    r"\b(?:not|no|cannot|without|never|neither|nor|whether|unclear)\b|n['’]t\b",
    re.IGNORECASE,
)
MIN_QUOTE_WORDS = 4


def cited_ids(text):
    """Passage IDs in order of first use, normalized to the S1-P001 form."""
    found = [f"S{int(s)}-P{int(p):03d}" for s, p in PASSAGE_ID.findall(text or "")]
    return list(dict.fromkeys(found))


def _normalize_quote(text):
    text = _plain(text).casefold()
    text = re.sub(r"[‘’]", "'", text)
    text = re.sub(r"[“”«»\"]", "", text)
    text = re.sub(r"[‐-―]", "-", text)
    return re.sub(r"\s+", " ", text).strip(" .,;:!?")


def unverified_quotations(answer, passages, allowed_texts=()):
    """Quotations whose wording appears in no supplied passage."""
    haystacks = [_normalize_quote(p["text"]) for p in passages]
    haystacks += [_normalize_quote(text) for text in allowed_texts]

    missing = []
    for groups in QUOTATION.findall(answer or ""):
        quote = next(group for group in groups if group)
        if len(quote.split()) < MIN_QUOTE_WORDS:
            continue
        # Marked omissions and insertions split a quotation into fragments,
        # all of which must come from the same passage.
        fragments = [
            fragment for fragment in
            (_normalize_quote(f) for f in re.split(r"\[[^\]]*\]|…|\.\.\.", quote))
            if fragment
        ]
        if not any(all(f in text for f in fragments) for text in haystacks):
            missing.append(quote)
    return list(dict.fromkeys(missing))


def unsupported_organization_claims(answer, sources):
    if any(source.get("category") in OFFICIAL_CATEGORIES for source in sources):
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer or "")
    return [
        sentence.strip() for sentence in sentences
        if ORGANIZATION_CLAIM.search(sentence) and not DISCLAIMER.search(sentence)
    ]


# Two or more capitalized words in a row, or a year or decade.
NAMED_DETAIL = re.compile(
    r"\b[A-ZÀ-ÖØ-Þ][\w’'-]+(?:\s+(?:(?:of|de|du|des|la|le)\s+)?[A-ZÀ-ÖØ-Þ][\w’'-]+)+"
    r"|\b(?:1[5-9]|20)\d\d(?=s?\b)"
)
LEADING_WORDS = re.compile(
    r"^(?:The|A|An|In|During|After|Before|By|While|When|Although|Both|Source|"
    r"This|These|Unlike|According|As|On|For|From|Since|If|However)\s+"
)


def _fold(text):
    text = _normalize_quote(text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"'s\b", "", text)


FRENCH_WORDS = re.compile(
    r"\b(?:le|la|les|des|du|une|est|sont|dans|pour|que|qui|quel(?:le)?s?|pourquoi|"
    r"comment|selon|avec|sur|et|aux?|ce(?:tte)?|il|elle)\b|\b[ldnsq]['’]", re.IGNORECASE)

ENGLISH_WORDS = re.compile(
    r"\b(?:the|and|of|to|in|is|are|was|were|do|does|did|what|which|who|why|how|"
    r"about|with|that|this|for|by)\b", re.IGNORECASE)


def is_french(text):
    french = len(FRENCH_WORDS.findall(text or ""))
    return french >= 2 and french > len(ENGLISH_WORDS.findall(text or ""))


def unsupported_details(answer, sources, passages, prompt=""):
    """Names and years in cited lines that appear nowhere in the evidence.

    The model can attach a valid ID to a detail recalled from memory. This
    catches the checkable part of that; it cannot judge a paraphrase.
    """
    known = [prompt] + [
        f"{p['section']} {p.get('writer', '')} {p['text']}" for p in passages
    ]
    known += [
        " ".join(
            str(source.get(key) or "")
            for key in ("title", "author", "publication", "original_date", "site_date")
        )
        for source in sources
    ]
    known = _fold("\n".join(known))
    translated = is_french(answer) and not all(is_french(p["text"]) for p in passages)

    missing = []
    for line in (answer or "").splitlines():
        if line.startswith("#") or not PASSAGE_ID.search(line):
            continue
        for match in NAMED_DETAIL.findall(PASSAGE_ID.sub("", _plain(line))):
            detail = LEADING_WORDS.sub("", match)
            if not detail.isdigit() and " " not in detail:
                continue
            # "Jean Lesage's Liberal Party" is two names, not one.
            parts = re.split(r"['’]s\s+", detail)
            if translated and not detail.isdigit():
                # "Commune de Paris" is the "Paris Commune" of an English text.
                parts = [
                    word for word in re.findall(r"\w+", detail)
                    if len(word) > 3 and word[0].isupper()
                ]
                if len(parts) < 2:
                    continue
            if not all(_fold(part) in known for part in parts):
                missing.append(detail)
    return list(dict.fromkeys(missing))


def _shorten(text, limit=110):
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def check_answer(answer, sources, passages, prompt=""):
    """Return short, user-facing warnings. An empty list means none found."""
    warnings = []
    available = {p["passage_id"] for p in passages}
    used = cited_ids(answer)

    unknown = [pid for pid in used if pid not in available]
    if unknown:
        warnings.append("Cites passages that were not retrieved: " + ", ".join(unknown))
    if passages and not used:
        warnings.append("Cites no passages, so its claims cannot be traced.")

    # Titles and the user's own words may be quoted without being evidence.
    allowed = [source["title"] for source in sources] + [prompt]
    for quote in unverified_quotations(answer, passages, allowed)[:3]:
        warnings.append(f"Quotation not found word for word: “{_shorten(quote)}”")

    if passages:
        details = unsupported_details(answer, sources, passages, prompt)
        if details:
            warnings.append(
                "Names or years not found in the retrieved passages, possibly "
                "from memory: " + ", ".join(details[:6])
            )

    supplied = {p["source_id"] for p in passages}
    used_sources = [s for s in sources if s["source_id"] in supplied]
    for claim in unsupported_organization_claims(answer, used_sources)[:2]:
        warnings.append(
            "Attributes a position to the RCP/RCI without an official document: "
            f"“{_shorten(claim)}”"
        )
    return warnings


def strip_for_context(answer):
    """Remove source lists and passage IDs, which only apply to one answer."""
    text = re.split(r"\n+### (?:Evidence check|Sources)\s*\n", answer or "", maxsplit=1)[0]
    text = re.sub(r"\s*\[\s*S\d+-P\d+(?:\s*[,;]\s*S\d+-P\d+)*\s*\]", "", text)
    return text.strip()

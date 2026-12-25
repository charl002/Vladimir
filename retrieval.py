import math
import re
import unicodedata
from collections import Counter


# Stopwords cover common English/French terms and generic research instructions.
# Topic words such as Quebec, class, revolution, bourgeoisie and sovereignty remain.
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also",
    "am", "an", "and", "any", "are", "as", "at", "be", "because",
    "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having",
    "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in",
    "into", "is", "it", "its", "itself", "just", "me", "more", "most",
    "my", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "our", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "with", "would",
    "you", "your", "le", "la", "les", "un", "une", "des", "du", "de",
    "d", "et", "ou", "mais", "pour", "par", "dans", "sur", "sous", "avec",
    "sans", "est", "sont", "etre", "être", "aussi", "plus", "moins", "que",
    "qui", "quoi", "dont", "ce", "cet", "cette", "ces", "son", "sa", "ses",
    "leur", "leurs", "au", "aux", "en", "y", "ne", "pas", "se", "si",
    "comme", "entre", "apres", "avant", "chez", "dont", "elle", "elles",
    # Generic task wording, not subject matter.
    "research", "researching", "investigate", "investigation", "find", "search",
    "read", "open", "retrieve", "retrieved", "article", "articles", "publication",
    "publications", "source", "sources", "relevant", "main", "arguments",
    "argument", "explain", "explanation", "summarize", "summary", "identify",
    "provide", "quote", "quotation", "passage", "passages", "please", "using",
    "use", "actual", "content", "contents", "text", "webpage", "page", "url",
    "most", "two", "three", "original", "directly", "based", "available"
}

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
# A short line that is entirely bold is a section heading on many sites.
BOLD_HEADING_RE = re.compile(r"^(?:\*\*|__)([^*_]{3,120}?)(?:\*\*|__)$")

MIN_PASSAGE_TERMS = 5      # Skips bylines and similar fragments when ranking.
MAX_SOURCE_SHARE = 0.6     # Share of the budget one source may take at first.


def _normalize(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def _tokens(text):
    normalized = _normalize(text or "")
    return [
        token for token in TOKEN_RE.findall(normalized)
        if len(token) > 1 and token not in STOP_WORDS
    ]


def _split_long_text(text, max_chars):
    """Split a long paragraph at sentence boundaries where possible."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            words = sentence.split()
            word_piece = ""
            for word in words:
                candidate = f"{word_piece} {word}".strip()
                if len(candidate) > max_chars and word_piece:
                    pieces.append(word_piece)
                    word_piece = word
                else:
                    word_piece = candidate
            if word_piece:
                pieces.append(word_piece)
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        pieces.append(current)
    return pieces


# Straight quotation marks open after a space and close before one.
QUOTE_MARK = re.compile(
    r"(?P<open>[“«]|(?<![^\s(\[—–-])\"(?=\S))"
    r"|(?P<close>[”»]|(?<=\S)\"(?=[\s.,;:!?)\]—–-]|$))"
)
MAX_QUOTATION = 2500  # Longer than this, a closing mark was probably missed.
INTRODUCTION = 160


def mark_quotations(passages):
    """Note which passages begin inside a quotation, and what introduced it.

    Authors quote opponents at length. A passage cut from the middle of such
    a quotation reads as if it were the author's own view. Passages must be
    consecutive; each gets a "quotation" value, empty when it does not apply.
    """
    starts, whole = [], ""
    for passage in passages:
        starts.append(len(whole))
        whole += passage["text"] + " "
        passage["quotation"] = ""

    opened = None
    for mark in QUOTE_MARK.finditer(whole):
        if mark.group("open"):
            # A repeated opening mark continues the quotation in a new paragraph.
            if opened is None or mark.start() - opened > MAX_QUOTATION:
                opened = mark.start()
        elif opened is not None:
            if mark.start() - opened <= MAX_QUOTATION:
                introduction = whole[max(0, opened - INTRODUCTION):opened].strip()
                if opened > INTRODUCTION:
                    introduction = "…" + introduction.partition(" ")[2]
                for passage, start in zip(passages, starts):
                    if opened < start < mark.start():
                        passage["quotation"] = introduction or "(start of the text)"
            opened = None
    return passages


def split_markdown_passages(content, title="", source_id="S1", max_chars=1400):
    """Convert Markdown into paragraph-sized passages with heading context."""
    if not isinstance(content, str) or not content.strip():
        return []

    heading_stack = []
    bold_heading = ""
    current_lines = []
    paragraphs = []

    def flush_paragraph():
        if current_lines:
            text = " ".join(line.strip() for line in current_lines).strip()
            if text:
                heading = " > ".join(
                    part for part in [*heading_stack, bold_heading] if part
                )
                paragraphs.append((heading, text))
            current_lines.clear()

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue

        heading_match = HEADING_RE.match(line)
        if heading_match:
            flush_paragraph()
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            heading_stack[:] = heading_stack[:level - 1]
            while len(heading_stack) < level:
                heading_stack.append("")
            heading_stack[level - 1] = heading_text
            bold_heading = ""
            continue

        bold_match = BOLD_HEADING_RE.match(line)
        if bold_match and not bold_match.group(1).rstrip().endswith((".", ",", ";")):
            flush_paragraph()
            bold_heading = bold_match.group(1).strip()
            continue

        # Remove Markdown image syntax; retain link text.
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", line)
        if line:
            current_lines.append(line)

    flush_paragraph()

    # Some extractors return content without paragraph breaks.
    if not paragraphs:
        paragraphs = [("", content.strip())]

    passages = []
    passage_number = 0

    for heading, paragraph in paragraphs:
        for piece in _split_long_text(paragraph, max_chars):
            passage_number += 1
            passages.append({
                "passage_id": f"{source_id}-P{passage_number:03d}",
                "source_id": source_id,
                "title": title or "Untitled",
                "heading": heading,
                "text": piece
            })

    return mark_quotations(passages)


def _bm25_rank(passages, query):
    """Return passages ranked with a compact BM25 implementation."""
    query_terms = list(dict.fromkeys(_tokens(query)))
    if not query_terms or not passages:
        return [], query_terms

    document_tokens = []
    document_counters = []
    document_lengths = []
    document_title_terms = []
    document_heading_terms = []

    for passage in passages:
        title_terms = _tokens(passage.get("title", ""))
        heading_terms = _tokens(passage.get("heading", ""))
        body_terms = _tokens(passage.get("text", ""))

        # Heading tokens are repeated for extra weight. Title tokens are left
        # out: every passage shares them, which would make the title's words,
        # often the query's key terms, look worthless. They only add a bonus.
        combined = heading_terms * 3 + body_terms
        document_tokens.append(combined)
        document_counters.append(Counter(combined))
        document_lengths.append(len(combined))
        document_title_terms.append(set(title_terms))
        document_heading_terms.append(set(heading_terms))

    document_count = len(passages)
    average_length = (
        sum(document_lengths) / document_count
        if document_count else 1
    ) or 1

    document_frequency = Counter()
    for terms in document_tokens:
        document_frequency.update(set(terms))

    k1 = 1.5
    b = 0.4  # Mild, so footnotes do not outrank full paragraphs.
    ranked = []

    query_phrase = " ".join(query_terms[:4]) if len(query_terms) >= 2 else ""

    for index, passage in enumerate(passages):
        score = 0.0
        frequencies = document_counters[index]
        doc_length = document_lengths[index] or 1

        for term in query_terms:
            tf = frequencies.get(term, 0)
            if not tf:
                continue

            df = document_frequency.get(term, 0)
            idf = math.log(
                1.0 + (document_count - df + 0.5) / (df + 0.5)
            )

            denominator = tf + k1 * (
                1.0 - b + b * doc_length / average_length
            )
            score += idf * (tf * (k1 + 1.0)) / denominator

            if term in document_title_terms[index]:
                score += idf * 0.8
            if term in document_heading_terms[index]:
                score += idf * 1.4

        if query_phrase:
            passage_text = _normalize(
                passage.get("title", "") + " "
                + passage.get("heading", "") + " "
                + passage.get("text", "")
            )
            normalized_phrase = " ".join(query_terms[:4])
            if normalized_phrase in passage_text:
                score += 2.0

        ranked.append({**passage, "score": score})

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked, query_terms


def _is_evidence(text):
    """Exclude bylines, fragments and navigation tables."""
    if text.count("|") > len(text.split()) / 4:
        return False
    return len(_tokens(text)) >= MIN_PASSAGE_TERMS


def rank_passages(sources, query, max_chars_per_passage=1400):
    """Split extracted sources into passages and rank them with BM25.

    Returns (ranked passages, number of passages, query terms).
    """
    all_passages = []

    for source in sources:
        passages = split_markdown_passages(
            source.get("content", ""),
            title=source.get("title", "Untitled"),
            source_id=source["source_id"],
            max_chars=max_chars_per_passage
        )
        for position, passage in enumerate(passages, start=1):
            passage["position"] = position
            passage["total"] = len(passages)
            passage["source_truncated"] = bool(source.get("truncated"))
            passage["section"] = passage["heading"]
        all_passages.extend(passages)

    ranked, query_terms = _bm25_rank(all_passages, query)
    ranked = [
        passage for passage in ranked
        if passage["score"] > 0
        and _is_evidence(passage["text"])
    ]
    return ranked, len(all_passages), query_terms


def select_passages(ranked, token_counter, max_tokens, max_passages, balance=True):
    """Choose passages from a best-first list, within the token budget.

    With balance, every source is represented and none takes most of the
    space at first. "rank" in the result is what later trimming uses.
    """
    selected = []
    selected_ids = set()
    used_by_source = {}
    source_ids = {passage["source_id"] for passage in ranked}
    share = MAX_SOURCE_SHARE if balance and len(source_ids) > 1 else 1

    def count_for(source_id):
        return sum(item["source_id"] == source_id for item in selected)

    def try_add(passage, share):
        if passage["passage_id"] in selected_ids or len(selected) >= max_passages:
            return
        # The allowance covers the ID, section line and separators.
        cost = token_counter(passage["section"] + "\n" + passage["text"]) + 25
        used = used_by_source.get(passage["source_id"], 0)
        if sum(used_by_source.values()) + cost > max_tokens:
            return
        if (
            used + cost > max_tokens * share
            or count_for(passage["source_id"]) + 1 > max_passages * share
        ):
            return
        selected_ids.add(passage["passage_id"])
        used_by_source[passage["source_id"]] = used + cost
        selected.append({
            "passage_id": passage["passage_id"],
            "source_id": passage["source_id"],
            "section": passage["section"],
            "page": passage.get("page"),
            "position": passage["position"],
            "total": passage["total"],
            "text": passage["text"],
            "quotation": passage.get("quotation", ""),
            "writer": passage.get("writer", ""),
            "source_truncated": passage["source_truncated"],
            "rank": len(selected) + 1
        })

    # Each source first gets its strongest passage, then the rest compete
    # under the per-source cap, then any unused space is open to all.
    seen_sources = set()
    for passage in ranked if balance else ():
        if passage["source_id"] not in seen_sources:
            seen_sources.add(passage["source_id"])
            try_add(passage, 1)
    for passage in ranked:
        try_add(passage, share)
    for passage in ranked:
        try_add(passage, 1)

    return selected


def retrieve_relevant_passages(
    sources, query, token_counter, max_tokens=4000, max_passages=16
):
    """Rank extracted sources and select passages from them."""
    ranked, available, query_terms = rank_passages(sources, query)
    selected = select_passages(ranked, token_counter, max_tokens, max_passages)
    return {
        "passages": selected,
        "summary": {
            "query_terms": query_terms,
            "available_passages": available,
            "selected_passages": len(selected)
        }
    }

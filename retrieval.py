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
                if current:
                    pieces.append(current)
                    current = ""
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


def split_markdown_passages(content, title="", source_id="S1", max_chars=1400):
    """Convert Markdown into paragraph-sized passages with heading context."""
    if not isinstance(content, str) or not content.strip():
        return []

    heading_stack = []
    current_lines = []
    paragraphs = []

    def flush_paragraph():
        if current_lines:
            text = " ".join(line.strip() for line in current_lines).strip()
            if text:
                heading = " > ".join(heading_stack)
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

    return passages


def _bm25_rank(passages, query):
    """Return passages ranked with a compact BM25 implementation."""
    query_terms = _tokens(query)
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

        # Repeat title and heading tokens to give structural context
        # additional weight in the BM25 document representation.
        combined = title_terms * 2 + heading_terms * 3 + body_terms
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
    b = 0.75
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


def retrieve_relevant_passages(
    sources,
    query,
    token_counter,
    max_tokens=1900,
    max_passages=10,
    max_chars_per_passage=1400
):
    """Select query-relevant passages across extracted sources.

    The complete extracted article text stays in Python while BM25 ranks it.
    Only selected passages are returned to the language model.
    """
    all_passages = []
    source_passage_counts = {}

    for source_index, source in enumerate(sources, start=1):
        source_id = source.get("source_id") or f"S{source_index}"
        passages = split_markdown_passages(
            source.get("content", ""),
            title=source.get("title", "Untitled"),
            source_id=source_id,
            max_chars=max_chars_per_passage
        )
        source_passage_counts[source_id] = len(passages)
        all_passages.extend(passages)

    ranked, query_terms = _bm25_rank(all_passages, query)

    selected = []
    selected_ids = set()
    used_tokens = 0

    def render(passage):
        heading = passage.get("heading") or "No section heading detected"
        return (
            f"[{passage['passage_id']}] Section: {heading}\n"
            f"{passage['text']}"
        )

    def try_add(passage):
        nonlocal used_tokens

        passage_id = passage["passage_id"]
        if passage_id in selected_ids or len(selected) >= max_passages:
            return False

        rendered = render(passage)
        cost = token_counter(rendered)
        if used_tokens + cost > max_tokens:
            return False

        selected.append({**passage, "rendered": rendered})
        selected_ids.add(passage_id)
        used_tokens += cost
        return True

    # Ensure each extracted source gets its strongest matching passage
    # before filling the remaining budget with globally ranked passages.
    source_order = []
    for source in sources:
        source_id = source.get("source_id")
        if source_id and source_id not in source_order:
            source_order.append(source_id)

    for source_id in source_order:
        best_for_source = next(
            (
                passage for passage in ranked
                if passage["source_id"] == source_id and passage["score"] > 0
            ),
            None
        )
        if best_for_source:
            try_add(best_for_source)

    for passage in ranked:
        if len(selected) >= max_passages:
            break
        if passage["score"] <= 0:
            continue
        try_add(passage)

    selected_by_source = {}
    for passage in selected:
        selected_by_source.setdefault(passage["source_id"], []).append(passage)

    output_sources = []
    for source in sources:
        output = dict(source)
        source_id = output.get("source_id") or "S?"
        chosen = selected_by_source.get(source_id, [])

        # Passage order is relevance order within each source.
        output["content"] = "\n\n---\n\n".join(
            passage["rendered"] for passage in chosen
        )
        output["passage_ids"] = [
            passage["passage_id"] for passage in chosen
        ]
        output["total_passages"] = source_passage_counts.get(source_id, 0)
        output["selected_passage_count"] = len(chosen)
        output["retrieval_method"] = "BM25"
        output["retrieval_query"] = query
        output["retrieval_note"] = (
            "Passages were ranked against the user's research question. "
            "Only the selected passages are included here; the original "
            "extracted article may contain additional material."
        )
        output_sources.append(output)

    summary = {
        "method": "BM25 lexical retrieval",
        "query_terms": query_terms,
        "available_passages": len(all_passages),
        "selected_passages": len(selected),
        "selected_token_count": used_tokens,
        "max_token_budget": max_tokens,
        "note": (
            "BM25 prioritizes shared words and headings. It may miss "
            "conceptually related passages that use different terminology."
        )
    }

    return {
        "sources": output_sources,
        "summary": summary
    }

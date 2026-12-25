"""Local research library: imports books and searches them by word and meaning.

    python library.py import           index new and changed files in library/
    python library.py list             show what is indexed
    python library.py search "..."     try a search

Bibliographical details live in library/metadata.toml, which the user can edit.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv

from documents import PARSER_VERSION, SUPPORTED, DocumentError, read_document
from evidence import (
    ACADEMIC, CONGRESS, HISTORICAL, INDIVIDUAL, ORGANIZATIONAL, PROGRAMME,
    UNCLASSIFIED, identify_original_date,
)
from retrieval import _tokens

load_dotenv()

LIBRARY_DIR = Path(os.getenv("LIBRARY_DIR", "library"))
LIBRARY_DB = Path(os.getenv("LIBRARY_DB", "library.db"))
LM_URL = os.getenv("LM_STUDIO_URL", "http://127.0.0.1:1234/v1").rstrip("/")
EMBEDDING_MODEL = os.getenv(
    "LM_EMBEDDING_MODEL", "text-embedding-bge-m3"
).strip()

CATEGORIES = [
    PROGRAMME, CONGRESS, ORGANIZATIONAL, INDIVIDUAL, HISTORICAL, ACADEMIC, UNCLASSIFIED,
]
CLASSIC_AUTHORS = re.compile(r"\b(?:Marx|Engels|Lenin|Lénine|Trotsky|Trotski)\b")
FIELDS = ("title", "author", "original_date", "publication", "category", "url")

# Some model families are trained to expect a task prefix.
TASK_PREFIXES = {
    "nomic": {"query": "search_query: ", "document": "search_document: "},
    "embeddinggemma": {
        "query": "task: search result | query: ", "document": "title: none | text: "},
}

EMBEDDING_BATCH = 32
CANDIDATES = 40        # Taken from each ranking before they are combined.
RANK_CONSTANT = 60     # Standard reciprocal rank fusion constant.
KEYWORD_WEIGHT = 0.25  # Meaning found more in tests; keywords refine the order.

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, sha256 TEXT NOT NULL,
    metadata TEXT NOT NULL, embedding_model TEXT
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL, section TEXT NOT NULL, page TEXT,
    text TEXT NOT NULL, embedding BLOB, quotation TEXT NOT NULL DEFAULT '',
    writer TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS passages_by_document ON passages(document_id, position);
CREATE VIRTUAL TABLE IF NOT EXISTS passage_words USING fts5(
    work, section, text, tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS state (revision INTEGER NOT NULL);
"""


def connect():
    db = sqlite3.connect(LIBRARY_DB)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    db.executescript(SCHEMA)
    columns = {row[1] for row in db.execute("PRAGMA table_info(passages)")}
    for column in {"quotation", "writer"} - columns:  # An older library.
        db.execute(f"ALTER TABLE passages ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")
    if not db.execute("SELECT 1 FROM state").fetchone():
        db.execute("INSERT INTO state VALUES (0)")
        db.commit()
    return db


# =============================================
# EMBEDDINGS
# =============================================

def embed(texts, kind):
    """Embed texts as unit vectors. kind is "document" or "query"."""
    prefix = next(
        (p[kind] for name, p in TASK_PREFIXES.items() if name in EMBEDDING_MODEL), "")
    texts = [prefix + text for text in texts]
    response = httpx.post(
        f"{LM_URL}/embeddings",
        json={"model": EMBEDDING_MODEL, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    rows = sorted(response.json()["data"], key=lambda row: row["index"])
    vectors = np.array([row["embedding"] for row in rows], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_document(db, document_id, title, previous_model):
    """Embed what is missing, saving each batch so that work can resume."""
    if previous_model != EMBEDDING_MODEL:
        with db:
            db.execute(
                "UPDATE passages SET embedding = NULL WHERE document_id = ?", (document_id,))
            db.execute(
                "UPDATE documents SET embedding_model = ? WHERE id = ?",
                (EMBEDDING_MODEL, document_id))

    rows = db.execute(
        "SELECT id, section, text FROM passages "
        "WHERE document_id = ? AND embedding IS NULL ORDER BY position",
        (document_id,),
    ).fetchall()
    for start in range(0, len(rows), EMBEDDING_BATCH):
        batch = rows[start:start + EMBEDDING_BATCH]
        vectors = embed([f"{title}. {s}\n{t}" for _, s, t in batch], "document")
        with db:
            db.executemany(
                "UPDATE passages SET embedding = ? WHERE id = ?",
                [(vector.tobytes(), row[0]) for vector, row in zip(vectors, batch)],
            )


# =============================================
# BIBLIOGRAPHY
# =============================================

METADATA_HEADER = f"""# Bibliographical details for the library. Edit anything that is wrong, then run
#     python library.py import
# Leave a value empty when it is unknown; Vladimir will say "not identified".
# category must be one of:
{chr(10).join('#   ' + category for category in CATEGORIES)}
"""


def load_metadata():
    path = LIBRARY_DIR / "metadata.toml"
    if not path.exists():
        return {}
    try:
        entries = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise SystemExit(f"library/metadata.toml has a mistake: {error}")
    for name, entry in entries.items():
        if entry.get("category", UNCLASSIFIED) not in CATEGORIES:
            raise SystemExit(f'metadata.toml: unknown category for "{name}": {entry["category"]}')
    return entries


def detect_metadata(document):
    opening = "\n".join(p["text"] for p in document["passages"][:3])
    authors = re.split(r",| and | et |&", document["author"] or "")
    classic = all(CLASSIC_AUTHORS.search(author) for author in authors)
    return {
        "title": document["title"],
        "author": document["author"] or "",
        "original_date": identify_original_date("", opening) or "",
        "publication": "",
        "category": HISTORICAL if classic else UNCLASSIFIED,
        "url": "",
    }


def append_metadata(name, entry, file_date):
    path = LIBRARY_DIR / "metadata.toml"
    lines = [f"\n[{json.dumps(name, ensure_ascii=False)}]"]
    lines += [f"{key} = {json.dumps(entry[key], ensure_ascii=False)}" for key in FIELDS]
    if file_date:
        lines.append(f"# The file is dated {file_date}, which may only be when it was made.")
    if not path.exists():
        path.write_text(METADATA_HEADER, encoding="utf-8")
    with path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


# =============================================
# IMPORT
# =============================================

def _digest(path):
    with path.open("rb") as file:
        return f"{PARSER_VERSION}:{hashlib.file_digest(file, 'sha256').hexdigest()}"


def _parse(path):
    try:
        return read_document(path), None
    except DocumentError as error:
        return None, str(error)


def delete_document(db, document_id):
    db.execute(
        "DELETE FROM passage_words WHERE rowid IN "
        "(SELECT id FROM passages WHERE document_id = ?)", (document_id,))
    db.execute("DELETE FROM documents WHERE id = ?", (document_id,))


def store_document(db, name, digest, document):
    old = db.execute(
        "SELECT id, embedding_model FROM documents WHERE path = ?", (name,)).fetchone()
    model, embeddings = None, {}
    if old:
        # Embedding is slow, so passages that did not change keep theirs.
        model = old[1]
        embeddings = {
            (section, text): embedding for section, text, embedding in db.execute(
                "SELECT section, text, embedding FROM passages WHERE document_id = ?", (old[0],))
        }
        delete_document(db, old[0])
    document_id = db.execute(
        "INSERT INTO documents (path, sha256, metadata, embedding_model) VALUES (?, ?, '{}', ?)",
        (name, digest, model),
    ).lastrowid
    db.executemany(
        "INSERT INTO passages (document_id, position, section, page, text, quotation, writer, "
        "embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (document_id, position, p["section"], p["page"], p["text"], p["quotation"], p["writer"],
             embeddings.get((p["section"], p["text"])))
            for position, p in enumerate(document["passages"], start=1)
        ],
    )


def store_metadata(db, document_id, metadata):
    db.execute(
        "UPDATE documents SET metadata = ? WHERE id = ?",
        (json.dumps(metadata, ensure_ascii=False), document_id),
    )
    db.execute(
        "DELETE FROM passage_words WHERE rowid IN "
        "(SELECT id FROM passages WHERE document_id = ?)", (document_id,))
    db.execute(
        "INSERT INTO passage_words (rowid, work, section, text) "
        "SELECT id, ?, section, text FROM passages WHERE document_id = ?",
        (f"{metadata['title']} {metadata['author']}", document_id),
    )


def import_library(prune=False, report=print):
    """Index new and changed files. Each book is saved as soon as it is done."""
    LIBRARY_DIR.mkdir(exist_ok=True)
    files = {
        path.relative_to(LIBRARY_DIR).as_posix(): path
        for path in sorted(LIBRARY_DIR.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED
        and not path.name.startswith(".")
    }
    if not files:
        report(f"No PDF or EPUB files in {LIBRARY_DIR}/.")

    overrides = load_metadata()
    db = connect()
    indexed = {path: digest for path, digest in db.execute("SELECT path, sha256 FROM documents")}
    digests = {name: _digest(path) for name, path in files.items()}
    changed = [name for name in files if indexed.get(name) != digests[name]]

    if changed:
        with ProcessPoolExecutor(max_workers=min(3, len(changed))) as pool:
            results = pool.map(_parse, [files[name] for name in changed])
            for name, (document, problem) in zip(changed, results):
                if problem:
                    report(f"SKIPPED  {name} {problem}.")
                    continue
                if name not in overrides:
                    overrides[name] = detect_metadata(document)
                    append_metadata(name, overrides[name], document["file_date"])
                with db:
                    store_document(db, name, digests[name], document)
                sections = {p["section"] for p in document["passages"] if p["section"]}
                report(
                    f"INDEXED  {name}: {len(document['passages'])} passages, "
                    f"{len(sections)} sections"
                    + (", with pages" if any(p["page"] for p in document["passages"]) else "")
                )

    titles = {}
    server_down = False
    for document_id, name, stored, model in db.execute(
        "SELECT id, path, metadata, embedding_model FROM documents ORDER BY path"
    ).fetchall():
        if name not in files:
            if prune:
                with db:
                    delete_document(db, document_id)
                report(f"REMOVED  {name}")
            else:
                report(f"MISSING  {name} is still searchable; use --prune to remove it.")
            continue

        entry = overrides.get(name, {})
        metadata = {key: str(entry.get(key, "")).strip() for key in FIELDS}
        metadata["title"] = metadata["title"] or Path(name).stem
        metadata["category"] = metadata["category"] or UNCLASSIFIED
        if metadata != json.loads(stored):
            with db:
                store_metadata(db, document_id, metadata)

        twin = titles.setdefault(metadata["title"].casefold(), name)
        if twin != name:
            report(f"NOTE     {name} has the same title as {twin}; keep only one of them.")

        missing = db.execute(
            "SELECT COUNT(*) FROM passages WHERE document_id = ? AND embedding IS NULL",
            (document_id,)).fetchone()[0]
        if (missing or model != EMBEDDING_MODEL) and not server_down:
            report(f"EMBEDDING {name} (roughly 7 passages a second)...")
            try:
                embed_document(db, document_id, metadata["title"], model)
            except httpx.ConnectError:
                server_down = True
            except (httpx.HTTPError, KeyError, ValueError) as error:
                report(
                    f"WARNING  {name} is searchable by keyword only: LM Studio did not "
                    f"provide embeddings ({type(error).__name__}). Import again later."
                )

    if server_down:
        report(
            "WARNING  LM Studio's server is not running, so books are searchable by "
            "keyword only. Start it with:  ~/.lmstudio/bin/lms server start\n"
            "         Then run this import again to finish."
        )

    with db:
        db.execute("UPDATE state SET revision = revision + 1")
    documents, passages = db.execute(
        "SELECT (SELECT COUNT(*) FROM documents), (SELECT COUNT(*) FROM passages)").fetchone()
    db.close()
    report(f"Library: {documents} documents, {passages} passages.")


# =============================================
# SEARCH
# =============================================

_vectors = {"key": None, "ids": None, "matrix": None}


def _load_vectors(db):
    """Keep the embeddings in memory until the library changes."""
    revision = db.execute("SELECT revision FROM state").fetchone()[0]
    key = (str(LIBRARY_DB), EMBEDDING_MODEL, revision)
    if _vectors["key"] != key:
        rows = db.execute(
            "SELECT p.id, p.embedding FROM passages p JOIN documents d ON d.id = p.document_id "
            "WHERE p.embedding IS NOT NULL AND d.embedding_model = ?", (EMBEDDING_MODEL,)
        ).fetchall()
        matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype=np.float32)
        _vectors.update(
            key=key,
            ids=np.array([row[0] for row in rows], dtype=np.int64),
            matrix=matrix.reshape(len(rows), -1) if rows else None,
        )
    return _vectors["ids"], _vectors["matrix"]


def keyword_ranking(db, query, limit=CANDIDATES):
    terms = list(dict.fromkeys(_tokens(query)))
    if not terms:
        return []
    # Quoting makes every term a plain word, never FTS syntax.
    match = " OR ".join(f'"{term}"' for term in terms)
    return [row[0] for row in db.execute(
        "SELECT rowid FROM passage_words WHERE passage_words MATCH ? "
        "ORDER BY bm25(passage_words, 1.0, 2.0, 1.0) LIMIT ?", (match, limit))]


def semantic_ranking(db, query, limit=CANDIDATES):
    """Return (passage ids, similarities), both empty when unavailable."""
    ids, matrix = _load_vectors(db)
    if matrix is None:
        return [], {}
    try:
        vector = embed([query], "query")[0]
    except (httpx.HTTPError, KeyError, ValueError):
        return [], {}
    scores = matrix @ vector
    order = np.argsort(-scores)[:limit]
    return [int(ids[i]) for i in order], {int(ids[i]): float(scores[i]) for i in order}


def search_library(query, mode="hybrid", limit=CANDIDATES):
    """Return (passages, similarity), best first.

    similarity is that of the closest passage, or None if only keywords were
    available.
    """
    if not LIBRARY_DB.exists():
        return [], None
    db = connect()
    try:
        keyword = keyword_ranking(db, query) if mode != "semantic" else []
        semantic, similarities = semantic_ranking(db, query) if mode != "keyword" else ([], {})

        scores = {}
        for ranking, weight in ((keyword, KEYWORD_WEIGHT), (semantic, 1)):
            for rank, passage_id in enumerate(ranking, start=1):
                score = weight / (RANK_CONSTANT + rank)
                scores[passage_id] = scores.get(passage_id, 0) + score
        chosen = sorted(scores, key=scores.get, reverse=True)[:limit]
        if not chosen:
            return [], None

        marks = ",".join("?" * len(chosen))
        rows = {
            row[0]: row for row in db.execute(
                "SELECT p.id, p.document_id, p.position, p.section, p.page, p.text, "
                "d.path, d.metadata, "
                "(SELECT COUNT(*) FROM passages x WHERE x.document_id = p.document_id), "
                "p.quotation, p.writer "
                f"FROM passages p JOIN documents d ON d.id = p.document_id WHERE p.id IN ({marks})",
                chosen)
        }
    finally:
        db.close()

    passages = [
        {
            "document_id": row[1], "position": row[2], "section": row[3], "page": row[4],
            "text": row[5], "path": row[6], "metadata": json.loads(row[7]), "total": row[8],
            "quotation": row[9], "writer": row[10],
        }
        for row in (rows[passage_id] for passage_id in chosen)
    ]
    return passages, max(similarities.values(), default=None)


def library_titles():
    if not LIBRARY_DB.exists():
        return []
    db = connect()
    try:
        return [
            (path, json.loads(metadata), count) for path, metadata, count in db.execute(
                "SELECT path, metadata, (SELECT COUNT(*) FROM passages WHERE document_id = documents.id) "
                "FROM documents ORDER BY path")
        ]
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Vladimir's research library")
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import", help="index new and changed files")
    importer.add_argument("--prune", action="store_true", help="forget files no longer in the folder")
    commands.add_parser("list", help="show indexed documents")
    finder = commands.add_parser("search", help="try a search")
    finder.add_argument("query")
    options = parser.parse_args()

    if options.command == "import":
        import_library(options.prune)
    elif options.command == "list":
        for path, metadata, count in library_titles():
            print(f"{metadata['title']} — {metadata['author'] or 'author not identified'}"
                  f" [{metadata['category']}] {count} passages ({path})")
    else:
        passages, similarity = search_library(options.query)
        print(f"Closest similarity: {similarity}")
        for passage in passages[:8]:
            place = ", ".join(filter(None, (passage["section"], passage["page"])))
            print(f"\n{passage['metadata']['title']} — {place}\n  {passage['text'][:300]}")


if __name__ == "__main__":
    main()

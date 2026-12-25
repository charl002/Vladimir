import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

import documents
import library

LONG = "The workers of Quebec struggled against national oppression and exploitation in the factories. "


def make_epub(path, chapters, title="Test Book", ncx="", encryption=None):
    items = "".join(f'<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(len(chapters)))
    spine = "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters)))
    with zipfile.ZipFile(path, "w") as book:
        book.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="O/p.opf"/></rootfiles></container>')
        book.writestr("O/p.opf", f'<package xmlns:dc="d"><metadata><dc:title>{title}</dc:title><dc:creator>Karl Marx</dc:creator></metadata><manifest>{items}<item id="n" href="t.ncx" media-type="application/x-dtbncx+xml"/></manifest><spine>{spine}</spine></package>')
        book.writestr("O/t.ncx", f"<ncx><navMap>{ncx}</navMap></ncx>")
        if encryption:
            book.writestr("META-INF/encryption.xml", encryption)
        for i, body in enumerate(chapters):
            book.writestr(f"O/c{i}.xhtml", f"<html><head><title>x</title></head><body>{body}</body></html>")


def fake_embed(texts, kind):
    """Two topics: strikes and money."""
    rows = [[1.0, 0.1] if "strike" in t or "grève" in t else [0.1, 1.0] for t in texts]
    vectors = np.array(rows, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class DocumentTests(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "book.epub"

    def test_epub_headings_notes_and_printed_pages(self):
        make_epub(self.path, [
            f'<h1>Test Book</h1><h2>One</h2><p>{LONG}<sup>12</sup></p>'
            f'<span epub:type="pagebreak" title="45"></span><h3>Part</h3><p>{LONG}</p>'])
        passages = documents.read_document(self.path)["passages"]
        self.assertEqual([(p["section"], p["page"]) for p in passages], [("One", None), ("One > Part", "p. 45")])
        self.assertNotIn("12", passages[0]["text"])

    def test_epub_sections_from_table_of_contents(self):
        point = '<navPoint><navLabel><text>{}</text></navLabel><content src="{}"/></navPoint>'
        ncx = point.format("First", "c0.xhtml") + point.format("Second", "c0.xhtml#b") + point.format("Contents", "c1.xhtml")
        make_epub(self.path, [f'<p>{LONG}</p><p id="b">{LONG}</p>', f"<p>{LONG}</p>"], ncx=ncx)
        passages = documents.read_document(self.path)["passages"]
        self.assertEqual([p["section"] for p in passages], ["First", "Second"])

    def test_title_from_file_name(self):
        self.assertEqual(documents._title_from_name("Fight_to free - Unknown"), "Fight to free")
        self.assertEqual(documents._title_from_name("What-is to be done"), "What is to be done")

    def test_drm_is_explained(self):
        make_epub(self.path, ["<p>x</p>"], encryption='<x URI="O/c0.xhtml"/>')
        with self.assertRaisesRegex(documents.DocumentError, "DRM"):
            documents.read_document(self.path)

    def test_damaged_file_is_explained(self):
        for name in ("bad.epub", "bad.pdf"):
            path = self.path.with_name(name)
            path.write_bytes(b"not a book")
            with self.assertRaises(documents.DocumentError):
                documents.read_document(path)

    def test_running_headers_and_hyphens(self):
        pages = [["My Book", str(i), "a", "body text", "b", "c", "d"] for i in range(10)]
        cleaned = documents._strip_running_lines(pages)
        self.assertNotIn("My Book", cleaned[0])
        self.assertNotIn("7", cleaned[7])
        self.assertIn("body text", cleaned[7])
        self.assertEqual(documents._join_lines(["the revolu-", "tion of working-", "class"], {"revolution"}),
                         "the revolution of working-class")

    def test_chapters_from_a_printed_contents_page(self):
        pages = [
            ["My Book", "CONTENTS", "Where to Begin?........3", "The Plan for a", "Newspaper.....4"],
            ["Where to begin? is a question."],
            ["WHERE TO BEGIN?", "V. I. Lenin (1901)", "Body text."],
            ["end of it", "THE PLAN FOR A", "NEWSPAPER", "More body text."],
        ]
        self.assertEqual(documents._chapter_starts(pages), {
            0: [(0, "Contents")], 2: [(0, "Where to Begin? — V. I. Lenin (1901)")],
            3: [(1, "The Plan for a Newspaper")]})
        self.assertEqual(documents._chapter_starts([["No contents"], ["here"]]), {})

    def test_catalogues_are_left_out(self):
        blocks = [("Titles by Wellred Books > Theory", None, LONG), ("Copyright page", None, LONG), ("One", None, LONG)]
        self.assertEqual([p["section"] for p in documents.build_passages(blocks)], ["One"])

    def test_writer_of_each_part(self):
        def writers(*parts):
            passages = [{"section": section, "text": text} for section, text in parts]
            return [p["writer"] for p in documents.mark_writers(passages)]
        self.assertEqual(
            writers(("Introduction by Alan Woods > The State", "a"), ("1. The State > Paris Commune", "b")),
            ["Alan Woods", ""])
        self.assertEqual(writers(("Introduction > by Rob Sewell", "a"), ("Introduction > Clarity", "b")), ["Rob Sewell"] * 2)
        self.assertEqual(writers(("Ideas > Alan Woods, 2013", "a"), ("Ideas > The State", "b")), ["Alan Woods, 2013"] * 2)
        self.assertEqual(writers(("Preface", "a"), ("Preface", "into reality. Vincent R. Beaudoin May 2025")), ["Vincent R. Beaudoin, 2025"] * 2)
        self.assertEqual(writers(("Introduction", "a"), ("Preface", "b"), ("", "Rob Sewell, May 2007")), [documents.UNKNOWN_WRITER, "", ""])
        self.assertEqual(writers(("PostScript", "The Author Petrograd, December 1917"),), [""])
        self.assertEqual(writers(("Where to Begin? — V. I. Lenin (1901)", "a"),), [""])

    def test_passage_over_a_page_break(self):
        passages = documents.build_passages([("A", "p. 4", LONG + "It"), ("A", "p. 5", "continued. " + LONG)])
        self.assertEqual(passages[0]["page"], "pp. 4–5")
        self.assertIn("It continued.", passages[0]["text"])


class LibraryTests(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for target, value in {"LIBRARY_DIR": self.folder / "library", "LIBRARY_DB": self.folder / "l.db", "embed": fake_embed}.items():
            patcher = patch.object(library, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        library.LIBRARY_DIR.mkdir()
        make_epub(library.LIBRARY_DIR / "a.epub", [
            "<h2>Strikes</h2><p>In 1949 miners began a long strike at Asbestos against the company.</p>"
            "<h2>Money</h2><p>Banks lend capital and collect interest from industrial firms everywhere.</p>"])
        self.lines = []

    def run_import(self, **options):
        self.lines = []
        library.import_library(report=self.lines.append, **options)
        return "\n".join(self.lines)

    def test_import_is_incremental_and_edits_apply(self):
        self.assertIn("INDEXED", self.run_import())
        self.assertNotIn("INDEXED", self.run_import())
        path = library.LIBRARY_DIR / "metadata.toml"
        path.write_text(path.read_text().replace('author = "Karl Marx"', 'author = "Jane \\"J\\" Doe"'))
        self.assertNotIn("INDEXED", self.run_import())
        self.assertEqual(library.library_titles()[0][1]["author"], 'Jane "J" Doe')

    def test_older_library_is_upgraded(self):
        self.run_import()
        db = library.connect()
        db.execute("ALTER TABLE passages DROP COLUMN quotation")
        db.execute("ALTER TABLE passages DROP COLUMN writer")
        db.commit()
        db.close()
        self.assertEqual(library.search_library("Asbestos")[0][0]["quotation"], "")

    def test_reading_again_keeps_embeddings(self):
        self.run_import()
        with patch.object(library, "PARSER_VERSION", 99):
            report = self.run_import()
        self.assertIn("INDEXED", report)
        self.assertNotIn("EMBEDDING", report)
        self.assertIsNotNone(library.search_library("Asbestos")[1])

    def test_search_by_word_and_by_meaning(self):
        self.run_import()
        self.assertEqual(library.search_library("Asbestos", "keyword")[0][0]["section"], "Strikes")
        self.assertEqual(library.search_library("la grève", "semantic")[0][0]["section"], "Strikes")
        self.assertEqual(library.search_library('"; OR NEAR(* strike')[0][0]["section"], "Strikes")

    def test_without_embeddings(self):
        def offline(texts, kind):
            raise httpx.ConnectError("offline")
        with patch.object(library, "embed", offline):
            report = self.run_import()
            self.assertEqual(report.count("keyword only"), 1)
            self.assertIn("lms server start", report)
            passages, similarity = library.search_library("Asbestos")
        self.assertEqual((passages[0]["section"], similarity), ("Strikes", None))
        self.run_import()
        self.assertIsNotNone(library.search_library("Asbestos")[1])

    def test_removed_file_needs_prune(self):
        self.run_import()
        (library.LIBRARY_DIR / "a.epub").unlink()
        self.assertIn("MISSING", self.run_import())
        self.assertTrue(library.search_library("Asbestos")[0])
        self.run_import(prune=True)
        self.assertEqual(library.search_library("Asbestos")[0], [])

    def test_mixed_authors_are_not_called_historical(self):
        def category(author):
            return library.detect_metadata({"title": "T", "author": author, "passages": []})["category"]
        self.assertEqual(category("Karl Marx and Friedrich Engels"), "Historical theoretical text")
        self.assertEqual(category("Alan Woods, Karl Marx"), "Unclassified")
        self.assertEqual(category(None), "Unclassified")

    def test_bad_file_does_not_stop_the_rest(self):
        (library.LIBRARY_DIR / "bad.pdf").write_bytes(b"x")
        report = self.run_import()
        self.assertIn("SKIPPED  bad.pdf", report)
        self.assertIn("INDEXED  a.epub", report)


if __name__ == "__main__":
    unittest.main()

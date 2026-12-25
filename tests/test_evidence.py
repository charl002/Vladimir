import unittest

import evidence as ev
from retrieval import mark_quotations, retrieve_relevant_passages, split_markdown_passages


def source(source_id="S1", category=ev.INDIVIDUAL, title="A Title"):
    return {
        "source_id": source_id, "title": title, "author": "Joel Bergman",
        "publication": "marxist.ca", "original_date": None, "site_date": None,
        "url": "https://www.marxist.ca/a", "category": category,
    }


def passage(number, text="Some text", source_id="S1", rank=1):
    return {
        "passage_id": f"{source_id}-P{number:03d}", "source_id": source_id,
        "section": "The Quiet Revolution", "position": number, "total": 9,
        "text": text, "source_truncated": False, "rank": rank,
    }


class BibliographyTests(unittest.TestCase):

    def test_author_from_introductions(self):
        cases = {
            "Now. Joel Bergman of the *La Riposte socialiste* editorial board sheds light": "Joel Bergman",
            "*We publish the first of a four-part article on the PQ written by Julien Arseneau, member of*": "Julien Arseneau",
            "# Title\n\nBy Joel Bergman\n\nText": "Joel Bergman",
        }
        for text, author in cases.items():
            self.assertEqual(ev.identify_author("https://marxist.ca/x", text)[0], author)

    def test_author_is_not_guessed(self):
        for text in (
            "This article reviews a book written by Karl Marx.",
            "By 1960 the Quiet Revolution had begun.",
            "Marx and Engels developed this idea.",
        ):
            self.assertIsNone(ev.identify_author("https://marxist.ca/x", text)[0])

    def test_archive_metadata(self):
        url = "https://www.marxists.org/archive/lenin/works/1914/granat/ch01.htm"
        described = ev.describe_source("S1", url, "Karl Marx", "Marx, Karl, was born")
        self.assertEqual(described["author"], "Vladimir Lenin")
        self.assertEqual(described["category"], ev.HISTORICAL)
        self.assertIn("1914", described["original_date"])

    def test_classification(self):
        site = "https://www.marxist.ca/article/x"
        self.assertEqual(ev.classify_source(site, "National Struggle", "J B"), ev.INDIVIDUAL)
        self.assertEqual(ev.classify_source(site, "National Struggle", None), ev.ORGANIZATIONAL)
        self.assertEqual(ev.classify_source(site, "Manifesto of the Revolutionary Communist International", None), ev.PROGRAMME)
        self.assertEqual(ev.classify_source(site, "Why the NDP programme fails", None), ev.ORGANIZATIONAL)
        self.assertEqual(ev.classify_source("https://example.com", "Manifesto of the RCI", None), ev.UNCLASSIFIED)
        self.assertEqual(ev.classify_source("https://notmarxist.ca/x", "T", None), ev.UNCLASSIFIED)

    def test_publication_from_title(self):
        described = ev.describe_source("S1", "https://www.marxist.ca/a", "A Title | Communist Revolution", "")
        self.assertEqual(described["title"], "A Title")
        self.assertEqual(described["publication"], "Communist Revolution (marxist.ca)")


class RetrievalTests(unittest.TestCase):

    def test_bold_headings(self):
        text = "Intro.\n\n**The Quiet Revolution**  \nWorkers led.\n\n**This whole sentence is emphasis.**"
        found = split_markdown_passages(text)
        self.assertEqual(
            [(p["heading"], p["text"]) for p in found],
            [("", "Intro."), ("The Quiet Revolution", "Workers led."),
             ("The Quiet Revolution", "**This whole sentence is emphasis.**")],
        )

    def test_weaker_source_keeps_a_share(self):
        strong = "\n\n".join(f"Quebec workers struggle revolution item{i} detail{i}" for i in range(40))
        weak = "By Joel Bergman\n\n" + "\n\n".join(
            f"Quebec banking finance history number{i} other{i} words{i}" for i in range(40))
        result = retrieve_relevant_passages(
            [{"source_id": "S1", "title": "T", "content": strong},
             {"source_id": "S2", "title": "T", "content": weak}],
            "Quebec workers struggle revolution", lambda t: len(t.split()),
            max_tokens=280, max_passages=16)
        ids = [p["source_id"] for p in result["passages"]]
        self.assertGreaterEqual(ids.count("S2"), 2)
        self.assertGreater(ids.count("S1"), ids.count("S2"))

    def test_byline_is_not_evidence(self):
        result = retrieve_relevant_passages(
            [{"source_id": "S1", "title": "Bergman", "content":
              "By Joel Bergman\n\nBergman describes workers struggles across Quebec industry."}],
            "Bergman", lambda t: len(t.split()))
        self.assertEqual([p["passage_id"] for p in result["passages"]], ["S1-P002"])


    def test_title_words_and_navigation_do_not_mislead(self):
        filler = "\n\n".join(f"\\[{i}] The reference is to an article by Karl Marx." for i in range(20))
        content = (
            "Marx, Karl, was born on May 5, 1818, in the city of Trier. His father was a "
            "lawyer who adopted Protestantism, and the family was cultured.\n\n"
            f"{filler}\n\n| Karl | Marx | born | index | volume | works |")
        result = retrieve_relevant_passages(
            [{"source_id": "S1", "title": "Karl Marx: Marx, Karl, was born", "content": content}],
            "When and where was Karl Marx born?", lambda t: len(t.split()))
        ids = [p["passage_id"] for p in result["passages"]]
        self.assertEqual(ids[0], "S1-P001")
        self.assertNotIn("S1-P022", ids)


    def test_passages_inside_a_quotation(self):
        def marks(*texts):
            passages = [{"text": text} for text in texts]
            return [p["quotation"] for p in mark_quotations(passages)]
        found = marks("Nadezhdin argues in full: “We cannot agree.", "Papers cannot organise.” This is wrong.", "We say so.")
        self.assertEqual(found, ["", "Nadezhdin argues in full:", ""])
        self.assertEqual(marks('He said: "one', 'two" and left', "end")[1:], ["He said:", ""])
        self.assertEqual(marks("He said: “one", "“two paragraphs", "three” end")[1:], ["He said:", "He said:"])
        self.assertEqual(marks("Never closed “here", "x" * 3000, "text” end"), ["", "", ""])
        self.assertEqual(marks("the workers' “party”", "it's 5\" tall", "end"), ["", "", ""])

    def test_quotation_is_explained_to_the_model(self):
        quoted = {**passage(2, "Papers cannot organise.” Wrong."), "quotation": "Nadezhdin argues:"}
        text = ev.render_evidence([source()], [passage(1), quoted])
        self.assertEqual(text.count("WARNING"), 1)
        self.assertIn("introduced with: Nadezhdin argues:", text)


class RenderingTests(unittest.TestCase):

    def test_document_order_and_gaps(self):
        text = ev.render_evidence([source()], [passage(5, "later"), passage(2, "earlier", rank=2)])
        self.assertLess(text.index("earlier"), text.index("later"))
        self.assertEqual(text.count("(passages omitted)"), 3)
        self.assertIn("not an official position", text)


    def test_writer_of_an_introduction(self):
        text = ev.render_evidence([source()], [{**passage(1), "writer": "Alan Woods"}])
        self.assertIn("written by: Alan Woods", text)

    def test_unknown_author_is_not_a_person(self):
        text = ev.render_evidence([{**source(), "author": None}], [passage(1)])
        self.assertIn("never speculate about its author", text)

    def test_original_date_stops_at_copyright(self):
        text = "First published: 1902 Copyright © Wellred Books, All rights reserved"
        self.assertEqual(ev.identify_original_date("", text), "1902")


class CitationTests(unittest.TestCase):

    TEXT = "The struggle wasn’t led by the *workers* themselves, but by others."

    def test_ids(self):
        self.assertEqual(ev.cited_ids("a [S1-P5, S2-P010] b [S1-P005]"), ["S1-P005", "S2-P010"])
        self.assertIn("S9-P001", ev.check_answer("x [S9-P001]", [source()], [passage(1)])[0])

    def test_missing_citations(self):
        self.assertIn("Cites no passages", ev.check_answer("A claim.", [source()], [passage(1)])[0])

    def test_quotations(self):
        def missing(answer):
            return ev.unverified_quotations(answer, [passage(1, self.TEXT)], ["National and Class Struggle"])
        self.assertEqual(missing("He says \"wasn't led by the workers themselves,\" here"), [])
        self.assertEqual(missing("“The struggle … but by others”"), [])
        self.assertEqual(missing("In \"National and Class Struggle\" he"), [])
        self.assertEqual(missing("the \"petty bourgeoisie\" led"), [])
        self.assertEqual(missing("“was led by the workers alone”"), ["was led by the workers alone"])

    def test_details_from_memory(self):
        evidence = [passage(1, "The Québec Liberal Party of Jean Lesage governed from 1960.")]
        def missing(line):
            return ev.unsupported_details(line, [source()], evidence, "the Quiet Revolution?")
        self.assertEqual(missing("- The Quebec Liberal Party under Jean Lesage, 1960s [S1-P001]"), [])
        self.assertEqual(missing("- Jean Lesage's Liberal Party [S1-P001]"), [])
        self.assertEqual(missing("- Joel Bergman describes the Quiet Revolution [S1-P001]"), [])
        self.assertEqual(missing("- It ended with the October Crisis in 1970 [S1-P001]"), ["October Crisis", "1970"])
        self.assertEqual(missing("- The October Crisis, without a citation"), [])

    def test_language(self):
        self.assertTrue(ev.is_french("Selon Lénine, pourquoi l'État dépérit-il ?"))
        self.assertTrue(ev.is_french("D'où vient la plus-value ?"))
        self.assertFalse(ev.is_french("What do La Presse and Le Devoir say about strikes?"))
        evidence = [passage(1, "The Paris Commune of 1871 smashed the state machine.")]
        line = "- Selon lui, la leçon est celle de la Commune de Paris [S1-P001]"
        self.assertEqual(ev.unsupported_details(line, [source()], evidence), [])
        line = "- L'écriture de L'État est dans la clandestinité [S1-P001]"
        self.assertEqual(ev.unsupported_details(line, [source()], evidence), [])
        line = "- Selon lui, la leçon est celle de la Crise de Octobre [S1-P001]"
        self.assertEqual(ev.unsupported_details(line, [source()], evidence), ["Crise de Octobre"])

    def test_organization_claims(self):
        claim = "The RCP argues that workers led."
        self.assertEqual(ev.unsupported_organization_claims(claim, [source()]), [claim])
        self.assertEqual(ev.unsupported_organization_claims(claim, [source(category=ev.PROGRAMME)]), [])
        self.assertEqual(ev.unsupported_organization_claims("This is not an RCP position.", [source()]), [])

    def test_strip_for_context(self):
        answer = "Claim [S1-P001, S1-P002].\n\n### Evidence check\n- x\n\n### Sources\n\n[S1] y"
        self.assertEqual(ev.strip_for_context(answer), "Claim.")


if __name__ == "__main__":
    unittest.main()

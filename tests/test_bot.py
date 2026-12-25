import json
import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

os.environ.setdefault("DISCORD_TOKEN", "test")

import bot

ARTICLE = "Joel Bergman of the editorial board writes.\n\n" + "\n\n".join(
    f"**Part {i}**\n\nQuebec workers struggle number{i} during the revolution period." for i in range(30))
URL = "https://www.marxist.ca/article/{}"


class WordTokenizer:
    def encode(self, text):
        return NS(ids=text.split())


def completion(content="", calls=(), finish="stop"):
    tool_calls = [
        NS(id=f"c{i}", function=NS(name=name, arguments=json.dumps(arguments)))
        for i, (name, arguments) in enumerate(calls)]
    return NS(choices=[NS(finish_reason=finish, message=NS(content=content, tool_calls=tool_calls))])


async def fake_search(query, domains=None):
    return {"results": [
        {"title": f"Article {i}", "url": URL.format(i), "published_date": None, "snippet": "snip"}
        for i in range(4)]}


async def fake_read(url):
    return {"ok": True, "url": url, "title": "Class Struggle", "published_date": None,
            "content": ARTICLE, "truncated": False}


async def failed_read(url):
    return {"ok": False, "url": url, "error": "no", "content": ""}


class BotTests(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.requests = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for target, value in {
            "DB_FILE": os.path.join(folder.name, "test.db"),
            "web_search": fake_search, "read_webpage": fake_read,
            "library_titles": lambda: [], "search_library": lambda *a, **k: ([], 0.0),
        }.items():
            patcher = patch.object(bot, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(bot.context_manager, "tokenizer", WordTokenizer())
        patcher.start()
        self.addCleanup(patcher.stop)
        bot.initialize_database()

    async def ask(self, prompt, *responses, history=()):
        queue = list(responses)

        async def create(**kwargs):
            self.requests.append(json.loads(json.dumps(kwargs)))
            return queue.pop(0)

        with patch.object(bot, "ai", NS(chat=NS(completions=NS(create=create)))):
            result = await bot.generate_response("m", list(history), prompt)
        self.assertEqual(queue, [])
        return result

    async def test_research_goes_straight_to_synthesis(self):
        answer, sources, passages = await self.ask(
            "How did Quebec workers struggle?",
            completion(calls=[("web_search", {"query": "Quebec workers"})]),
            completion("Workers struggled [S1-P003]."))
        final = self.requests[-1]
        self.assertNotIn("tools", final)
        self.assertEqual(final["temperature"], 0.3)
        self.assertIn("### A. Documented evidence", final["messages"][-1]["content"])
        for item in passages:
            self.assertIn(f"[{item['passage_id']}]", final["messages"][-1]["content"])
        self.assertIn("Author: Joel Bergman", answer)
        self.assertIn("Cited: S1-P003", answer)
        self.assertEqual([s["status"] for s in sources],
                         ["retrieved", "retrieved", "search_only", "search_only"])

    async def test_simple_question_gets_direct_format(self):
        await self.ask(f"When was the Quebec revolution? {URL.format(1)}",
                       completion(calls=[("read_webpage", {"url": URL.format(1)})]),
                       completion("Then [S1-P003]."))
        self.assertIn("simple factual question", self.requests[-1]["messages"][-1]["content"])

    async def test_conversation_needs_no_research(self):
        answer, sources, passages = await self.ask("Hello", completion("Hi!"))
        self.assertEqual((answer, sources, passages), ("Hi!", [], []))

    async def test_failed_extraction_is_reported(self):
        with patch.object(bot, "read_webpage", failed_read):
            answer, _, passages = await self.ask(
                "Research Quebec", completion(calls=[("web_search", {"query": "q"})]),
                completion("done"), completion("Nothing could be read."))
        self.assertEqual(passages, [])
        self.assertIn("No article passages", self.requests[-1]["messages"][-1]["content"])
        self.assertIn("Extraction failed; not read", answer)

    async def test_invalid_url_is_not_listed(self):
        _, sources, _ = await self.ask(
            "Read it", completion(calls=[("read_webpage", {"url": "http://localhost/x"})]),
            completion("done"), completion("Could not read."))
        self.assertEqual(sources, [])

    async def test_invented_url_becomes_a_search(self):
        seen = []

        async def search(query, domains=None):
            seen.append((query, domains))
            return await fake_search(query)

        with patch.object(bot, "web_search", search):
            await self.ask(
                "Read Bergman's article",
                completion(calls=[("read_webpage", {"url": "https://marxist.ca/articles/class-struggle"})]),
                completion("x"))
        self.assertEqual(seen, [("class struggle", ["marxist.ca"])])

    async def test_guessed_url_matching_a_result_reads_only_that_page(self):
        _, sources, _ = await self.ask(
            "Read that article",
            completion(calls=[("read_webpage", {"url": "https://marxist.ca/articles/2"})]),
            completion("x"))
        self.assertEqual([s["source_id"] for s in sources if s["content"]], ["S3"])

    async def ask_library(self, prompt, similarity, tool="search_library"):
        metadata = {"title": "Capital", "author": "Karl Marx", "original_date": "1867",
                    "publication": "", "category": "Historical theoretical text", "url": ""}
        found = [{"document_id": 5, "position": n, "section": "Profit", "page": f"p. {n}", "total": 90,
                  "text": f"Surplus value passage number {n} on unpaid labour.", "path": "capital.pdf", "quotation": "", "writer": "",
                  "metadata": metadata} for n in (12, 3)]
        with patch.object(bot, "library_titles", lambda: [("capital.pdf", metadata, 90)]), \
                patch.object(bot, "library_covers", AsyncMock(return_value=False)), \
                patch.object(bot, "search_library", lambda *a, **k: (found, similarity)):
            answer, sources, _ = await self.ask(
                prompt, completion(calls=[(tool, {"query": "surplus value"})]),
                completion("Profit is unpaid labour [S1-P012]."))
        return answer, [("web" if s["url"] else "book") for s in sources if s["status"] == "retrieved"]

    async def test_clear_library_match_does_not_depend_on_the_model(self):
        metadata = {"title": "Capital", "author": "", "original_date": "", "publication": "",
                    "category": "Unclassified", "url": ""}
        found = [{"document_id": 1, "position": 1, "section": "", "page": None, "total": 1,
                  "text": "Profit is unpaid labour.", "path": "c.epub", "metadata": metadata, "quotation": "", "writer": ""}]
        with patch.object(bot, "library_titles", lambda: [("c.epub", metadata, 1)]), \
                patch.object(bot, "search_library", lambda *a, **k: (found, 0.7)):
            _, _, passages = await self.ask("Where does profit come from?", completion("Labour [S1-P001]."))
            self.assertEqual(len(passages), 1)
            self.assertNotIn("tools", self.requests[0])
            for prompt, history in (
                ("Translate this: profit is unpaid labour", ()),
                ("And what about Engels?", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]),
            ):
                _, _, passages = await self.ask(prompt, completion("Fine."), history=history)
                self.assertEqual(passages, [])

    async def test_quotation_from_memory_is_flagged(self):
        answer, _, _ = await self.ask("Hi", completion('Lenin wrote: *"The state will vanish all by itself one day."*'))
        self.assertIn("Quotation from memory", answer)

    async def test_library_answers_without_the_web(self):
        answer, used = await self.ask_library("Where does profit come from?", 0.7)
        self.assertEqual(used, ["book"])
        self.assertIn("Capital (library: capital.pdf)", answer)
        self.assertIn("Cited: S1-P012 p. 12 (Profit)", answer)
        self.assertIn("- Capital (Karl Marx)", self.requests[0]["messages"][0]["content"])
        self.assertEqual(self.requests[0]["tools"][0]["function"]["name"], "search_library")

    async def test_library_is_tried_even_when_the_model_asks_for_the_web(self):
        self.assertEqual((await self.ask_library("Where does profit come from?", 0.7, "web_search"))[1], ["book"])

    async def test_weak_library_match_adds_or_uses_the_web(self):
        both = (await self.ask_library("Quebec workers struggle", 0.54))[1]
        self.assertEqual(sorted(set(both)), ["book", "web"])
        self.assertEqual(set((await self.ask_library("Quebec workers struggle", 0.3))[1]), {"web"})

    async def test_explicit_requests_are_respected(self):
        self.assertEqual(set((await self.ask_library("Quebec workers struggle on marxist.ca", 0.9))[1]), {"web"})
        self.assertEqual((await self.ask_library("What do my books say about bread?", 0.2))[1], ["book"])

    async def test_small_context_drops_whole_passages(self):
        with patch.object(bot.context_manager, "research_budget", 150):
            _, _, passages = await self.ask(
                "Quebec workers struggle", completion(calls=[("web_search", {"query": "q"})]),
                completion("x"))
        sent = self.requests[-1]["messages"][-1]["content"]
        self.assertTrue(passages)
        for item in passages:
            self.assertIn(item["text"], sent)
        self.assertEqual(set(bot.cited_ids(sent)), {p["passage_id"] for p in passages})

    async def test_history_is_kept_without_old_ids(self):
        history = [{"role": "user", "content": "before"},
                   {"role": "assistant", "content": "Old claim [S1-P001].\n\n### Sources\n\n[S1] z"}]
        await self.ask("Hello", completion("Hi"), history=history)
        self.assertEqual(self.requests[0]["messages"][2]["content"], "Old claim.")

    async def test_cut_off_answer_is_marked(self):
        answer, _, _ = await self.ask("Hello", completion("Half", finish="length"))
        self.assertIn("cut off", answer)

    async def test_evidence_store(self):
        _, sources, passages = await self.ask(
            "Quebec workers", completion(calls=[("web_search", {"query": "q"})]), completion("x"))
        bot.save_evidence("a", sources, passages)
        first = passages[0]
        text = bot.format_passage(bot.load_evidence("a", first["passage_id"]))
        self.assertIn(first["text"], text)
        self.assertIn(first["section"], text)
        self.assertIsNone(bot.load_evidence("b", first["passage_id"]))
        bot.clear_history("a")
        self.assertIsNone(bot.load_evidence("a", first["passage_id"]))

    async def test_discord_answer_then_evidence(self):
        replies = []

        class Typing:
            async def __aenter__(self): pass
            async def __aexit__(self, *_): pass

        async def reply(text, **_):
            replies.append(text)

        user = NS(id=7)

        def message(text):
            return NS(author=NS(bot=False, id=1), mentions=[user], content=f"<@7> {text}",
                      guild=NS(id=2), channel=NS(id=3, typing=Typing), reply=reply)

        queue = [completion(calls=[("web_search", {"query": "q"})]), completion("Yes [S1-P003].")]

        async def create(**_):
            return queue.pop(0)

        with patch.object(bot, "ai", NS(chat=NS(completions=NS(create=create)))), \
                patch.object(type(bot.bot), "user", user), patch.object(bot, "MODEL", "m"):
            await bot.on_message(message("Quebec workers struggle"))
            passage_id = bot.cited_ids(replies[-1].rsplit("`evidence", 1)[1])[0]
            await bot.on_message(message(f"evidence {passage_id}"))
            await bot.on_message(message("evidence S9-P999"))
        self.assertIn("Section: Part", replies[-2])
        self.assertIn("I have no passage S9-P999", replies[-1])
        self.assertEqual(len(bot.load_history("2:3:1")), 2)

    def test_evidence_command(self):
        self.assertTrue(bot.EVIDENCE_COMMAND.match("evidence [s1-p005]"))
        self.assertFalse(bot.EVIDENCE_COMMAND.match("evidence for the S1-P005 claim"))


if __name__ == "__main__":
    unittest.main()

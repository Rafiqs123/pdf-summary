"""Testy jednostkowe — nie wymagają działającej Ollamy ani żadnego modelu.

Uruchomienie:  python -m unittest -v
"""

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pdf_summarizer as ps

try:
    from fpdf import FPDF
except ImportError:
    FPDF = None


class FakeClient:
    """Udaje ollama.Client: zapamiętuje prompty i zwraca z góry znane odpowiedzi."""

    def __init__(self, models=()):
        self.prompts = []
        self._models = models

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model=m) for m in self._models])

    def chat(self, model, messages, options=None, stream=False):
        self.prompts.append(messages[-1]["content"])
        if stream:
            return iter(SimpleNamespace(message=SimpleNamespace(content=p)) for p in ("Wynik ", "", "końcowy"))
        return SimpleNamespace(message=SimpleNamespace(content="notatka"))


class CleanTextTests(unittest.TestCase):
    def test_joins_hyphenated_words(self):
        self.assertEqual(ps.clean_text("biblio-\ntekarz"), "bibliotekarz")

    def test_keeps_hyphen_before_capital(self):
        self.assertEqual(ps.clean_text("e-\nMail"), "e-\nMail")

    def test_collapses_whitespace(self):
        self.assertEqual(ps.clean_text("a   b \n\n\n\n c"), "a b\n\nc")


class ParsePagesTests(unittest.TestCase):
    def test_ranges_and_singles(self):
        self.assertEqual(ps.parse_pages("1-3, 7", 10), [0, 1, 2, 6])

    def test_end_is_clamped(self):
        self.assertEqual(ps.parse_pages("8-99", 10), [7, 8, 9])

    def test_duplicates_removed(self):
        self.assertEqual(ps.parse_pages("2,2,1-2", 5), [0, 1])

    def test_invalid(self):
        for spec in ("abc", "0", "5-2", "11", ""):
            with self.assertRaises(ValueError, msg=spec):
                ps.parse_pages(spec, 10)


class PackTests(unittest.TestCase):
    def test_everything_fits_in_one_chunk(self):
        self.assertEqual(ps.pack(["aaa", "bbb"], 100), ["aaa\n\nbbb"])

    def test_splits_when_limit_exceeded(self):
        chunks = ps.pack(["a" * 60, "b" * 60], 100)
        self.assertEqual(chunks, ["a" * 60, "b" * 60])

    def test_oversized_unit_is_cut_on_word_boundary(self):
        text = " ".join(["słowo"] * 100)
        chunks = ps.pack([text], 120)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 120 for c in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())

    def test_unbreakable_text_is_hard_cut(self):
        chunks = ps.pack(["x" * 250], 100)
        self.assertEqual([len(c) for c in chunks], [100, 100, 50])

    def test_ignores_empty_units(self):
        self.assertEqual(ps.pack(["", "  ", "a"], 10), ["a"])


class PickModelTests(unittest.TestCase):
    def test_requested_model_exists(self):
        client = FakeClient(["llama3.2:latest"])
        self.assertEqual(ps.pick_model(client, "llama3.2"), "llama3.2")

    def test_requested_model_missing(self):
        with self.assertRaises(ps.SummarizerError) as ctx:
            ps.pick_model(FakeClient(["a:1"]), "b")
        self.assertIn("ollama pull b", str(ctx.exception))

    def test_auto_prefers_known_local_model_and_skips_cloud(self):
        client = FakeClient(["gpt-oss:120b-cloud", "foo:1", "qwen2.5:7b"])
        self.assertEqual(ps.pick_model(client, None), "qwen2.5:7b")

    def test_auto_never_picks_cloud(self):
        with self.assertRaises(ps.SummarizerError):
            ps.pick_model(FakeClient(["gpt-oss:120b-cloud", "nomic-embed-text"]), None)


class SummarizerTests(unittest.TestCase):
    def make(self, client, **kwargs):
        out = io.StringIO()
        return ps.Summarizer(client, "m", out=out, **kwargs), out

    def test_short_document_is_one_streamed_call(self):
        client = FakeClient()
        summarizer, out = self.make(client, chunk_chars=1000)
        result = summarizer.summarize("a.pdf", ["krótki tekst"])
        self.assertEqual(result, "Wynik końcowy")
        self.assertEqual(out.getvalue(), "Wynik końcowy\n")
        self.assertEqual(len(client.prompts), 1)
        self.assertIn("krótki tekst", client.prompts[0])

    def test_long_document_uses_map_reduce(self):
        client = FakeClient()
        summarizer, _ = self.make(client, chunk_chars=100)
        pages = [f"strona {i} " + "x" * 80 for i in range(3)]
        summarizer.summarize("a.pdf", pages)

        self.assertEqual(len(client.prompts), 4)
        self.assertIn("fragment 1 z 3", client.prompts[0])
        self.assertIn("notatka", client.prompts[-1])

    def test_notes_are_merged_when_they_do_not_fit(self):
        client = FakeClient()
        summarizer, _ = self.make(client, chunk_chars=100)
        pages = [f"s{i} " + "x" * 90 for i in range(30)]
        summarizer.summarize("a.pdf", pages)
        merges = [p for p in client.prompts if "Scal je" in p]
        self.assertGreaterEqual(len(merges), 2)
        self.assertEqual(len(client.prompts), 30 + len(merges) + 1)

    def test_error_when_notes_cannot_shrink(self):
        class Verbose(FakeClient):
            def chat(self, model, messages, options=None, stream=False):
                super().chat(model, messages, options, stream)
                return SimpleNamespace(message=SimpleNamespace(content="n" * 200))

        summarizer, _ = self.make(Verbose(), chunk_chars=100)
        with self.assertRaisesRegex(ps.SummarizerError, "num-ctx"):
            summarizer.summarize("a.pdf", ["x" * 90, "y" * 90, "z" * 90])

    def test_style_instruction_reaches_prompt(self):
        client = FakeClient()
        summarizer, _ = self.make(client, style="short", chunk_chars=1000)
        summarizer.summarize("a.pdf", ["tekst"])
        self.assertIn("3–5 zdaniach", client.prompts[0])

    def test_default_chunk_size_follows_num_ctx(self):
        small, _ = self.make(FakeClient(), num_ctx=4096)
        large, _ = self.make(FakeClient(), num_ctx=16384)
        self.assertLess(small.chunk_chars, large.chunk_chars)


@unittest.skipIf(FPDF is None, "brak fpdf2")
class ReadPdfTests(unittest.TestCase):
    def make_pdf(self, directory, pages):
        pdf = FPDF()
        for text in pages:
            pdf.add_page()
            pdf.set_font("Helvetica", size=12)
            pdf.multi_cell(0, 8, text)
        path = Path(directory) / "t.pdf"
        pdf.output(str(path))
        return path

    def test_extracts_text_and_respects_page_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_pdf(tmp, [
                "First page talks about apples and their cultivation in cold climates.",
                "Second page talks about oranges and their transport across the ocean.",
            ])
            pages, total = ps.read_pdf(path)
            self.assertEqual(total, 2)
            self.assertIn("apples", pages[0])
            only_second, _ = ps.read_pdf(path, "2")
            self.assertEqual(len(only_second), 1)
            self.assertIn("oranges", only_second[0])

    def test_pdf_without_text_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_pdf(tmp, [""])
            with self.assertRaisesRegex(ps.SummarizerError, "skan"):
                ps.read_pdf(path)

    def test_broken_file_gives_friendly_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pdf"
            path.write_bytes(b"to nie jest pdf")
            with self.assertRaises(ps.SummarizerError):
                ps.read_pdf(path)

    def test_collect_pdfs_from_folder_and_pattern(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.make_pdf(tmp, ["aaa"])
            (Path(tmp) / "notes.txt").write_text("x")
            self.assertEqual(ps.collect_pdfs([tmp]), [a])
            self.assertEqual(ps.collect_pdfs([str(Path(tmp) / "*.pdf")]), [a])
            with self.assertRaises(ps.SummarizerError):
                ps.collect_pdfs([str(Path(tmp) / "nie-ma.pdf")])


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import corpus_export as ce
from pdf_processors import TokenStorage
from admin_app import build_corpus_card_html, render_corpus_view_page


SAMPLE = [
    "1 Радиусы внутренних скруглений не более 0,4 мм.",
    "2 * Размер для справок.",
    "2 * Размер для справок.",
    "бирке.",
    '-0,5 " нанести электрографическим способом.',
    "|==|",
    "углубленным с заполнением эмалью ПФ-223 черной ГОСТ 14923-78.",
    "",
]


class CleanCorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "training_corpus.txt"
        self.path.write_text("\n".join(SAMPLE) + "\n", encoding="utf-8")

    def _lines(self):
        return [line for line in self.path.read_text(encoding="utf-8").splitlines() if line]

    def test_line_issue_detects_short_and_junk(self):
        self.assertEqual(ce.line_issue("|==|"), "junk")
        self.assertEqual(ce.line_issue("а"), "short")
        self.assertIsNone(ce.line_issue("2 * Размер для справок."))

    def test_clean_removes_junk_and_duplicates_keeps_long_fragments(self):
        info = ce.clean_corpus(self.path, archive=False)
        lines = self._lines()
        self.assertEqual(info["before"], 8)
        self.assertEqual(info["duplicates"], 1)
        self.assertGreaterEqual(info["removed"].get("fragment", 0), 2)
        self.assertEqual(len(lines), 3)
        self.assertNotIn("бирке.", lines)
        self.assertNotIn("|==|", lines)
        self.assertIn("углубленным с заполнением эмалью ПФ-223 черной ГОСТ 14923-78.", lines)
        self.assertEqual(lines.count("2 * Размер для справок."), 1)

    def test_archive_keeps_original(self):
        info = ce.clean_corpus(self.path, archive=True)
        self.assertTrue(info["archive"])
        archived = Path(info["archive"])
        self.assertTrue(archived.is_file())
        self.assertIn("бирке.", archived.read_text(encoding="utf-8"))

    def test_dry_run_does_not_touch_file(self):
        before = self.path.read_text(encoding="utf-8")
        info = ce.clean_corpus(self.path, dry_run=True)
        self.assertTrue(info["dry_run"])
        self.assertTrue(info["changed"])
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertIsNone(info["archive"])

    def test_clean_file_is_left_untouched(self):
        self.path.write_text("1 Пункт требования ГОСТ 1234-56.\n", encoding="utf-8")
        info = ce.clean_corpus(self.path, archive=True)
        self.assertFalse(info["changed"])
        self.assertIsNone(info["archive"])
        self.assertEqual(self._lines(), ["1 Пункт требования ГОСТ 1234-56."])

    def test_merge_fragments_joins_unfinished_line(self):
        self.path.write_text(
            "3 Маркировать обозначение изделия по основному документу на\nбирке.\n",
            encoding="utf-8")
        info = ce.clean_corpus(self.path, archive=False, merge_fragments=True)
        self.assertEqual(info["merged"], 1)
        self.assertEqual(self._lines(),
                         ["3 Маркировать обозначение изделия по основному документу на бирке."])

    def test_clear_archives_and_empties(self):
        result = ce.archive_and_clear(self.path)
        self.assertTrue(result["cleared"])
        self.assertEqual(result["lines"], 7)
        self.assertTrue(Path(result["archive"]).is_file())
        self.assertEqual(self.path.read_text(encoding="utf-8"), "")

    def test_archives_do_not_overwrite_each_other(self):
        first = ce.clean_corpus(self.path, archive=True, batch="20260101_000000")
        self.path.write_text("1 Другой пункт ГОСТ 4321-21.\n", encoding="utf-8")
        second = ce.archive_and_clear(self.path, batch="20260101_000000")
        self.assertNotEqual(first["archive"], second["archive"])
        self.assertTrue(Path(first["archive"]).is_file())
        self.assertTrue(Path(second["archive"]).is_file())

    def test_clear_without_archive_removes_file_content(self):
        result = ce.clear_corpus(self.path, archive=False)
        self.assertTrue(result["cleared"])
        self.assertFalse(result["archived"])
        self.assertIsNone(result["archive"])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "")
        self.assertFalse((self.path.parent / "corpus_archive").exists())

    def test_clear_wipes_metadata_file(self):
        meta = self.path.with_suffix(".sources.jsonl")
        meta.write_text('{"line": "x"}\n', encoding="utf-8")
        ce.clear_corpus(self.path, archive=False)
        self.assertEqual(meta.read_text(encoding="utf-8"), "")

    def test_clear_on_empty_corpus_is_noop(self):
        self.path.write_text("", encoding="utf-8")
        result = ce.archive_and_clear(self.path)
        self.assertFalse(result["cleared"])

    def test_corpus_stats_reports_duplicates_and_junk(self):
        stats = ce.corpus_stats(self.path)
        self.assertEqual(stats["duplicates"], 1)
        self.assertGreaterEqual(stats["junk"], 3)


class AppendDocumentLinesTests(unittest.TestCase):
    """Корпус = буфер строк распознанных чертежей (очистка ничего не блокирует)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.corpus = self.dir / "training_corpus.txt"
        self.corpus.write_text("", encoding="utf-8")
        self.db = self.dir / "unique_tokens.db"
        self.store = TokenStorage(db_path=str(self.db))

    def _lines(self):
        return ce.read_corpus_lines(self.corpus)

    def test_adds_document_lines(self):
        info = ce.append_document_lines(
            ["1 Первый пункт ГОСТ 1111-11.", "2 Второй пункт ГОСТ 2222-22."],
            source_name="a.cdw.pdf", corpus_path=self.corpus, db_path=self.db)
        self.assertEqual(info["added"], 2)
        self.assertEqual(self._lines(), ["1 Первый пункт ГОСТ 1111-11.",
                                         "2 Второй пункт ГОСТ 2222-22."])

    def test_repeat_adds_nothing(self):
        lines = ["1 Пункт ГОСТ 1111-11."]
        ce.append_document_lines(lines, corpus_path=self.corpus, db_path=self.db)
        info = ce.append_document_lines(lines, corpus_path=self.corpus, db_path=self.db)
        self.assertEqual(info["added"], 0)
        self.assertEqual(info["duplicates"], 1)
        self.assertEqual(len(self._lines()), 1)

    def test_multiline_blocks_are_split(self):
        info = ce.append_document_lines(
            ["5 Маркировать в местах:\n- А-наименование\nшрифтом 5-Пр3 ГОСТ 26.020-80;"],
            corpus_path=self.corpus, db_path=self.db)
        self.assertEqual(info["added"], 3)
        self.assertIn("шрифтом 5-Пр3 ГОСТ 26.020-80;", self._lines())

    def test_junk_and_short_lines_are_filtered(self):
        info = ce.append_document_lines(
            ["1 Пункт ГОСТ 1111-11.", "|==|", "а", ""],
            corpus_path=self.corpus, db_path=self.db)
        self.assertEqual(info["added"], 1)
        self.assertEqual(info["removed"].get("junk"), 1)
        self.assertEqual(info["removed"].get("short"), 1)

    def test_source_is_written_to_meta(self):
        ce.append_document_lines(["1 Пункт ГОСТ 1111-11."], source_name="чертёж.cdw.pdf",
                                 corpus_path=self.corpus, db_path=self.db)
        meta = self.corpus.with_suffix(".sources.jsonl")
        self.assertIn("чертёж.cdw.pdf", meta.read_text(encoding="utf-8"))

    def test_marks_db_tokens_as_exported(self):
        self.store.store_block_tokens("1 Пункт ГОСТ 1111-11.", "a.cdw.pdf")
        self.assertEqual(ce.export_stats(self.db)["pending"], 1)
        ce.append_document_lines(["1 Пункт ГОСТ 1111-11."], corpus_path=self.corpus,
                                 db_path=self.db)
        self.assertEqual(ce.export_stats(self.db)["pending"], 0)

    def test_clear_then_recognize_adds_lines_again(self):
        """Главное поведение: очистили → распознали → строки снова в файле."""
        lines = ["1 Пункт ГОСТ 1111-11.", "2 Пункт ГОСТ 2222-22."]
        ce.append_document_lines(lines, corpus_path=self.corpus, db_path=self.db)
        cleared = ce.clear_corpus(self.corpus, archive=False)
        self.assertTrue(cleared["cleared"])
        self.assertEqual(self._lines(), [])
        info = ce.append_document_lines(lines, corpus_path=self.corpus, db_path=self.db)
        self.assertEqual(info["added"], 2)
        self.assertEqual(len(self._lines()), 2)

    def test_clear_does_not_touch_db_marks(self):
        self.store.store_block_tokens("1 Пункт ГОСТ 1111-11.", "a.cdw.pdf")
        ce.clear_corpus(self.corpus, archive=False)
        self.assertEqual(ce.export_stats(self.db)["pending"], 1)


class CorpusCardTests(unittest.TestCase):
    def setUp(self):
        self.html = build_corpus_card_html(
            {"path": "/tmp/training_corpus.txt", "lines": 10, "duplicates": 2, "junk": 1},
            exports={"pending": 0, "exported": 10, "filtered": 0},
        )

    def test_card_has_clear_button_as_main_action(self):
        for needle in ('action="/corpus/clear"', "Очистить файл корпуса",
                       'name="archive"', 'name="confirm"'):
            self.assertIn(needle, self.html)

    def test_clear_form_has_no_mark_used_flag(self):
        """Очистка больше не помечает строки: файл наполняется распознаванием."""
        self.assertNotIn("mark_used", self.html)

    def test_card_links_to_corpus_view(self):
        self.assertIn("/corpus/view", self.html)
        self.assertIn("Посмотреть содержимое", self.html)

    def test_junk_cleanup_is_collapsed(self):
        self.assertIn("<details", self.html)
        for needle in ('action="/corpus/clean"', "Почистить корпус", 'name="dry_run"'):
            self.assertIn(needle, self.html)

    def test_card_shows_corpus_counters(self):
        self.assertIn("дублей: <strong>2</strong>", self.html)
        self.assertIn("мусорных строк: <strong>1</strong>", self.html)


class CorpusViewPageTests(unittest.TestCase):
    def test_view_page_lists_lines_and_has_clear_form(self):
        page = render_corpus_view_page(
            {"path": "/tmp/training_corpus.txt", "duplicates": 0, "junk": 0},
            ["1 Пункт требования ГОСТ 1234-56.", "2 Второй пункт."],
        )
        body = page.body.decode() if hasattr(page.body, "decode") else str(page.body)
        self.assertIn("1 Пункт требования ГОСТ 1234-56.", body)
        self.assertIn("2 Второй пункт.", body)
        self.assertIn("Очистить файл корпуса", body)
        self.assertIn('action="/corpus/clear"', body)
        self.assertNotIn("mark_used", body)

    def test_view_page_reports_empty_file(self):
        page = render_corpus_view_page({"path": "/tmp/x.txt"}, [])
        body = page.body.decode() if hasattr(page.body, "decode") else str(page.body)
        self.assertIn("Файл пуст", body)

    def test_view_page_limits_output(self):
        lines = [f"{index} Строка корпуса" for index in range(1, 11)]
        page = render_corpus_view_page({"path": "/tmp/x.txt"}, lines, limit=3)
        body = page.body.decode() if hasattr(page.body, "decode") else str(page.body)
        self.assertIn("3 Строка корпуса", body)
        self.assertNotIn("10 Строка корпуса", body)
        self.assertIn("Показаны первые 3", body)


if __name__ == "__main__":
    unittest.main()

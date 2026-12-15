import types
import unittest
from pathlib import Path
from unittest import mock

import config_env
from pdf_processors import TextLayerPdfProcessor


DRAWINGS_DIR = Path("/home/u21808551/Изображения/ТТчертежа")


class _FakePage:
    """Минимальная замена fitz.Page: rect + get_text('dict') со строками."""

    def __init__(self, width, height, lines):
        self.rect = types.SimpleNamespace(width=width, height=height)
        self._lines = lines

    def get_text(self, kind="dict"):
        return {"blocks": [{"type": 0, "lines": [
            {"bbox": (x0, y0, x1, y1), "spans": [{"text": text}]}
            for (x0, y0, x1, y1, text) in self._lines
        ]}]}


def _page(lines, width=1193.0, height=845.0):
    return _FakePage(width, height, lines)


def _item_texts(page):
    return [TextLayerPdfProcessor._format_item(item)
            for item in TextLayerPdfProcessor._collect_requirements(page)]


class ItemNumberTests(unittest.TestCase):
    def test_parses_number_and_body(self):
        self.assertEqual(TextLayerPdfProcessor._parse_item_number("3 Предельные отклонения"),
                         (3, "Предельные отклонения"))
        self.assertEqual(TextLayerPdfProcessor._parse_item_number("2. Радиусы скруглений"),
                         (2, "Радиусы скруглений"))
        self.assertEqual(TextLayerPdfProcessor._parse_item_number("4) Размеры"),
                         (4, "Размеры"))

    def test_rejects_non_items(self):
        """«Втулка» и «1•45Å» — не пункты: после номера нужен разделитель."""
        for text in ("Втулка", "1•45Å", "Б - номер технологической позиции", "", "ГОСТ 6449.5-82"):
            self.assertEqual(TextLayerPdfProcessor._parse_item_number(text), (None, None), text)


class CollectRequirementsTests(unittest.TestCase):
    def test_collects_items_split_by_blocks_and_skips_dimension_table(self):
        """Пункты разбиты на блоки, рядом идёт размерная таблица — она не мешает."""
        page = _page([
            (667, 396, 900, 410, "1 Допускается изготовление из пиломатериалов."),
            (667, 416, 900, 430, "2 Влажность древесины не более 22 %."),
            (300, 470, 500, 484, "383,2"),                        # размерная таблица
            (667, 436, 900, 450, "3 Предельные отклонения размеров ± t3"),
            (862, 450, 1000, 464, "2  по ГОСТ 6449.5-82."),        # знаменатель дроби
            (667, 470, 900, 484, "4 * Размеры для справок."),
        ])
        texts = _item_texts(page)
        self.assertEqual(len(texts), 4)
        self.assertEqual(texts[0], "1 Допускается изготовление из пиломатериалов.")
        self.assertIn("± t3/2 по ГОСТ 6449.5-82.", texts[2])
        self.assertTrue(texts[3].startswith("4 *"))

    def test_stamp_zone_does_not_contaminate_items(self):
        """Строка поля штампа не должна попадать в пункт ТТ."""
        page = _page([
            (667, 396, 900, 410, "1 Первое требование изделия."),
            (667, 416, 900, 430, "2 Второе требование изделия."),
            (1300, 1100, 1400, 1114, "2 ГОСТ 19904-90"),           # основная надпись
        ], width=1687.0, height=1194.0)
        texts = _item_texts(page)
        self.assertEqual(len(texts), 2)
        self.assertEqual(texts[1], "2 Второе требование изделия.")

    def test_continuations_are_kept_as_sublines(self):
        page = _page([
            (1160, 477, 1600, 491, "1 Материал-заменитель: Лента ГОСТ 4986-79."),
            (1160, 497, 1600, 511, "2 Радиусы скруглений от 0,5 до 1 мм."),
            (1160, 517, 1600, 531, "3 Предельные отклонения размеров ±1 мм."),
            (1160, 537, 1600, 551, "4 Линии выполнить фотохимическим травлением,"),
            (1160, 557, 1600, 571, "углубленным с заполнением эмалью."),
            (1160, 597, 1600, 611, "5 Маркировать ударным способом в местах:"),
            (1200, 617, 1600, 631, "- А-наименование и/или товарный знак"),
            (1160, 637, 1600, 651, "шрифтом 5-Пр3 ГОСТ 26.020-80;"),
            (1200, 657, 1600, 671, "Б - номер технологической позиции (Tag №)."),
        ], width=1687.0, height=1194.0)
        texts = _item_texts(page)
        self.assertEqual(len(texts), 5)
        self.assertEqual(texts[3].split("\n")[1], "углубленным с заполнением эмалью.")
        # «Б - номер ...» — подпункт пункта 5, а не самостоятельный пункт 6
        self.assertIn("Б - номер технологической позиции (Tag №).", texts[4])
        self.assertEqual(texts[4].count("\n"), 3)

    def test_glyphs_of_gost_type_a_are_normalized(self):
        page = _page([
            (667, 396, 900, 410, "1 Размеры Ç724 и Ç150."),
            (667, 416, 900, 430, "2 Угол 60Å±10' и сечение А-Аã."),
        ])
        texts = _item_texts(page)
        self.assertIn("Ø724", texts[0])
        self.assertIn("60°±10'", texts[1])
        self.assertNotIn("ã", texts[1])

    def test_two_columns_are_merged_in_reading_order(self):
        """ТТ в две колонки: собираются обе, левая раньше правой."""
        page = _page([
            (100, 100, 400, 114, "1 Левая колонка пункт один."),
            (100, 120, 400, 134, "2 Левая колонка пункт два."),
            (700, 100, 1000, 114, "1 Правая колонка пункт один."),
            (700, 120, 1000, 134, "2 Правая колонка пункт два."),
        ])
        texts = _item_texts(page)
        self.assertEqual(len(texts), 4)
        self.assertTrue(texts[0].startswith("1 Левая колонка"))
        self.assertTrue(texts[2].startswith("1 Правая колонка"))

    def test_page_without_numbering_gives_nothing(self):
        page = _page([
            (200, 100, 300, 114, "2 фаски"),
            (200, 120, 300, 134, "Ra 6,3"),
        ])
        self.assertEqual(_item_texts(page), [])

    def test_sublines_can_be_joined_by_env(self):
        with mock.patch.object(config_env, "TAT_KEEP_SUBLINES", False):
            text = TextLayerPdfProcessor._format_item(
                {"lines": ["1 Пункт требования", "продолжение пункта"], "bbox": [0, 0, 0, 0]})
        self.assertEqual(text, "1 Пункт требования продолжение пункта")


class TwoColumnTests(unittest.TestCase):
    def test_columns_are_ordered_by_item_numbers(self):
        """Правая колонка с пунктами 1-2 читается раньше левой с 3-4."""
        page = _page([
            (700, 100, 1000, 114, "1 Правая пункт один."),
            (700, 120, 1000, 134, "2 Правая пункт два."),
            (100, 100, 400, 114, "3 Левая пункт три."),
            (100, 120, 400, 134, "4 Левая пункт четыре."),
        ])
        texts = _item_texts(page)
        self.assertEqual(len(texts), 4)
        self.assertTrue(texts[0].startswith("1 Правая"))
        self.assertTrue(texts[2].startswith("3 Левая"))

    def test_continuations_stay_in_their_column(self):
        """Продолжение не должно «переезжать» в соседнюю колонку."""
        page = _page([
            (100, 100, 400, 114, "1 Левая колонка пункт."),
            (100, 120, 400, 134, "продолжение левого пункта."),
            (700, 100, 1000, 114, "2 Правая колонка пункт."),
            (700, 120, 1000, 134, "продолжение правого пункта."),
        ])
        texts = _item_texts(page)
        self.assertEqual(texts[0].split("\n")[1], "продолжение левого пункта.")
        self.assertEqual(texts[1].split("\n")[1], "продолжение правого пункта.")

    def test_figure_caption_is_skipped(self):
        page = _page([
            (667, 396, 900, 410, "1 Первый пункт требования."),
            (667, 416, 900, 430, "Рисунок 2"),
            (667, 436, 900, 450, "2 Второй пункт требования."),
        ])
        texts = _item_texts(page)
        self.assertEqual(texts[0], "1 Первый пункт требования.")
        self.assertNotIn("Рисунок", "\n".join(texts))

    def test_dimension_annotations_are_not_items(self):
        """«2 отв. Ø22» и «4 фаски» — не пункты ТТ."""
        page = _page([
            (667, 396, 900, 410, "1 Пункт требования."),
            (667, 416, 900, 430, "2 отв. Ø22."),
            (667, 436, 900, 450, "4 фаски."),
            (667, 456, 900, 470, "2 Пункт требования."),
        ])
        texts = _item_texts(page)
        self.assertEqual(len(texts), 2)
        self.assertEqual(texts[1], "2 Пункт требования.")


class RealTwoColumnDrawingTests(unittest.TestCase):
    """Регресс: ТТ в два столбика (A0, 22 пункта)."""

    DRAWING = Path("/home/u21808551/Desktop/ТТчертежа/13052025TESTBOLT(0).cdw.pdf")

    def setUp(self):
        if not self.DRAWING.is_file():
            self.skipTest("нет чертежа 13052025TESTBOLT(0).cdw.pdf")
        self.result = TextLayerPdfProcessor().process(self.DRAWING.read_bytes(), self.DRAWING.name)

    def test_all_items_from_both_columns_in_order(self):
        numbers = [int(block["text"].split()[0]) for block in self.result["blocks"]]
        self.assertEqual(numbers, list(range(1, 23)))

    def test_left_column_items_are_present(self):
        text = self.result["text"]
        self.assertIn("20 Нормализация 143...229 НВ.", text)
        self.assertIn("22 Маркировать по ГОСТ 2.314-68. Шрифт 3,5 ГОСТ 2.304-81.", text)

    def test_wrapped_fragment_stays_with_its_item(self):
        item4 = self.result["blocks"][3]["text"]
        self.assertIn("кгс/мм", item4)
        self.assertIn("2).", item4)

    def test_figure_captions_are_not_in_output(self):
        self.assertNotIn("Рисунок", self.result["text"])


class RequirementFilterTests(unittest.TestCase):
    def test_short_numbered_item_with_words_is_kept(self):
        cleaned = TextLayerPdfProcessor._filter_requirement_lines("1 57...65 HRC.")
        self.assertIn("1 57...65 HRC.", cleaned)

    def test_dimension_marker_is_not_an_item(self):
        """«12min» из размерной надписи — не пункт требований."""
        cleaned = TextLayerPdfProcessor._filter_requirement_lines("12min")
        self.assertEqual(cleaned, "")

    def test_subitem_without_digits_is_kept(self):
        cleaned = TextLayerPdfProcessor._filter_requirement_lines(
            "5 Маркировать ударным способом в местах:\n"
            "- Б - номер технологической позиции (Tag №) согласно проекта.")
        self.assertIn("- Б - номер технологической позиции", cleaned)

    def test_material_substitute_is_kept_but_stamp_field_is_not(self):
        cleaned = TextLayerPdfProcessor._filter_requirement_lines(
            "1 Материал-заменитель: Лента 2,00*200 ГОСТ 4986-79.\n"
            "1 Материал: сталь 09Г2С и детали должны соответствовать ГОСТ 19281.")
        self.assertIn("Материал-заменитель", cleaned)
        self.assertNotIn("1 Материал: сталь 09Г2С", cleaned)

@unittest.skipUnless(DRAWINGS_DIR.is_dir(), "нет каталога с чертежами ТТ")
class RealDrawingTests(unittest.TestCase):
    """Регресс на реальных чертежах КОМПАС: все пункты ТТ из текстового слоя."""

    def _read(self, name):
        for directory in (DRAWINGS_DIR, DRAWINGS_DIR / "ТТ"):
            path = directory / name
            if path.is_file():
                return path.read_bytes()
        self.skipTest(f"нет файла {name}")

    def _process(self, name):
        return TextLayerPdfProcessor().process(self._read(name), name)

    def test_fallback_works_when_numbering_disabled(self):
        """TAT_USE_NUMBERING=false возвращает прежний блочный фильтр, а не пустоту."""
        data = self._read("F208136282_0.cdw.pdf")
        with mock.patch.object(config_env, "TAT_USE_NUMBERING", False):
            result = TextLayerPdfProcessor().process(data, "F208136282_0.cdw.pdf")
        self.assertGreaterEqual(len(result["blocks"]), 1)
        self.assertIn("Допускается изготовление", result["text"])

    def test_k8370_all_six_items(self):
        result = self._process("К8370-3005(1).cdw.pdf")
        self.assertEqual(len(result["blocks"]), 6)
        self.assertTrue(result["text"].startswith("1 57...65 HRC."))
        self.assertIn("4 Надпись", result["text"])
        self.assertIn("6 Маркировать электрографическим способом.", result["text"])

    def test_kzhru_all_seven_items_without_stamp_noise(self):
        result = self._process("КЖРУ.754442.003(0).cdw.pdf")
        self.assertEqual(len(result["blocks"]), 7)
        self.assertNotIn("ГОСТ 19904-90", result["text"])
        self.assertIn("- Б - номер технологической позиции", result["text"])
        self.assertIn("ГОСТ 14923-78 по технологии предприятия-изготовителя.", result["text"])

    def test_f208_keeps_five_items_and_joins_fraction(self):
        result = self._process("F208136282_0.cdw.pdf")
        self.assertEqual(len(result["blocks"]), 5)
        self.assertIn("± t3/2 по ГОСТ 6449.5-82.", result["text"])

    def test_tsku_keeps_three_items(self):
        result = self._process("ЦПКУ.715163.002.cdw.pdf")
        self.assertEqual(len(result["blocks"]), 3)
        self.assertIn("3 Остальные технические требования по ОСТ 95 301-75.", result["text"])

    def test_text_has_no_slash_instead_of_newlines(self):
        result = self._process("ЦПКУ.715163.002.cdw.pdf")
        self.assertNotIn("/", result["text"])


if __name__ == "__main__":
    unittest.main()

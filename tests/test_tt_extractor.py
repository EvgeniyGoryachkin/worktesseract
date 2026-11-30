import unittest

import tt_extractor
from tt_extractor import OCRProcessor, assemble_items


class VoteTextsTests(unittest.TestCase):
    def test_majority_wins_for_digit_errors(self):
        """Два варианта из трёх прочитали «3...5-Пр3» — побеждает большинство."""
        texts = [
            "7 Маркировать шрифтом 4...5-Пр5 ГОСТ 26.020-80.",
            "7 Маркировать шрифтом 3...5-Пр3 ГОСТ 26.020-80.",
            "7 Маркировать шрифтом 3...5-Пр3 ГОСТ 26.020-80.",
        ]
        self.assertEqual(
            OCRProcessor._vote_texts(texts),
            "7 Маркировать шрифтом 3...5-Пр3 ГОСТ 26.020-80.",
        )

    def test_different_token_counts_picks_cleanest_text(self):
        """Если число слов разное, выбирается вариант без мусорных символов."""
        texts = [
            "1 Материал-заменитель: Кругё!==Й =1010-4220: =2006",
            "1 Материал-заменитель: Круг В1--НД-70 ГОСТ 2590-2006",
        ]
        self.assertEqual(
            OCRProcessor._vote_texts(texts),
            "1 Материал-заменитель: Круг В1--НД-70 ГОСТ 2590-2006",
        )


class TextQualityTests(unittest.TestCase):
    def test_junk_characters_lower_quality(self):
        good = "1 Материал-заменитель: Круг ГОСТ 2590-2006"
        bad = "1 Материал-заменитель: Кругё!==Й =1010-4220: =2006"
        self.assertGreater(OCRProcessor._text_quality(good),
                           OCRProcessor._text_quality(bad))

    def test_empty_text_is_worst(self):
        self.assertLess(OCRProcessor._text_quality(""),
                        OCRProcessor._text_quality("ГОСТ 2590-2006"))


class CleanTextTests(unittest.TestCase):
    def setUp(self):
        self.processor = OCRProcessor(lang="rus_gost", production_mode=False,
                                      save_dir="/tmp/tt_tests")

    def test_stray_letter_after_item_number_is_removed(self):
        cleaned = self.processor.clean_text("5о Необработанные поверхности очистить.")
        self.assertEqual(cleaned, "5 Необработанные поверхности очистить.")

    def test_extra_trailing_colon_is_removed(self):
        line = "1 Материал-заменитель: Круг ГОСТ 2590-2006:"
        self.assertEqual(self.processor.clean_text(line),
                         "1 Материал-заменитель: Круг ГОСТ 2590-2006")

    def test_frame_line_artifacts_are_removed(self):
        self.assertEqual(self.processor.clean_text("2 Контроль по ХУ!|"),
                         "2 Контроль по ХУ!")


class GarbageFilterTests(unittest.TestCase):
    def setUp(self):
        self.processor = OCRProcessor(lang="rus_gost", production_mode=False,
                                      save_dir="/tmp/tt_tests")

    def test_drawing_annotation_is_dropped(self):
        self.assertEqual(self.processor._filter_garbage_lines("2 фаски"), "")

    def test_line_with_repeated_digits_is_kept(self):
        """«ГОСТ 555-2005» — не мусор: три одинаковые цифры допустимы."""
        line = "1 Материал-заменитель: Круг В1-НД-70 ГОСТ 2590-2006/Ст3пс1-3ГП ГОСТ 555-2005"
        self.assertEqual(self.processor._filter_garbage_lines(line), line)

    def test_line_with_frame_quotes_is_dropped(self):
        line = 'ноноаооеЕРДКИкоу п-т-ИСГост150-08 Африкантов"'
        self.assertEqual(self.processor._filter_garbage_lines(line), "")


class AssembleItemsTests(unittest.TestCase):
    def test_numbering_follows_order_and_keeps_continuations(self):
        """Номера пунктов идут по порядку, строки-продолжения не нумеруются.

        Перед «*» пробел не ставится: в чертежах пишут «3*Размеры для справок».
        """
        lines = [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006",
            "2 *Размер для справок.",
            "3 Неуказанные радиусы скруглений 0,4 мм.",
            "Обеспеч. инстр.",
            "4 Общие допуски по ГОСТ 30893.2-2002-тК.",
        ]
        self.assertEqual(assemble_items(lines), [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006",
            "2*Размер для справок.",
            "3 Неуказанные радиусы скруглений 0,4 мм.",
            "Обеспеч. инстр.",
            "4 Общие допуски по ГОСТ 30893.2-2002-тК.",
        ])

    def test_missing_item_number_is_restored(self):
        """Если номер пункта потерялся, он восстанавливается по порядку.

        Условие: предыдущая строка закончила предложение, а новая начинается
        с заглавной буквы и содержит не меньше трёх слов.
        """
        lines = [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006.",
            "Неуказанные радиусы скруглений не более 0,4 мм.",
        ]
        self.assertEqual(assemble_items(lines), [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006.",
            "2 Неуказанные радиусы скруглений не более 0,4 мм.",
        ])


if __name__ == "__main__":
    unittest.main()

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
        """Номер пункта потерялся, но следующий номер идёт с пропуском — восстанавливаем."""
        lines = [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006.",
            "Неуказанные радиусы скруглений не более 0,4 мм.",
            "3 Покрытие: Хим. Фос. прм.",
        ]
        self.assertEqual(assemble_items(lines), [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006.",
            "2 Неуказанные радиусы скруглений не более 0,4 мм.",
            "3 Покрытие: Хим. Фос. прм.",
        ])

    def test_trailing_unnumbered_line_is_continuation(self):
        """Строка после последнего пункта — продолжение, а не новый пункт."""
        lines = [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006.",
            "окалины.",
        ]
        self.assertEqual(assemble_items(lines), [
            "1 Материал-заменитель: Круг ГОСТ 2590-2006.",
            "окалины.",
        ])

    def test_continuation_between_numbered_items_keeps_numbering(self):
        """Если следующий номер идёт по порядку, строка без номера — продолжение.

        Так чертёж с пунктами 1, 2, 3 и продолжениями внутри не превращается
        в список из семи пунктов.
        """
        lines = [
            "1 *Размеры для справок.",
            "2 Отклонение от симметричного расположения надписей",
            "относительно центра отверстий не более 1 мм.",
            "3 Надписи и линии выполнить методом сеткографии краской",
            "трафаретной черной нейтральной 45971-01 ТУ 29-02-889-94.",
            "Для надписей шрифт 6-Пр5 ГОСТ 26.020-80, кроме указанных особо.",
            "4 Знаки заземления выполнить методом сеткографии краской",
            "5 Остальные технические требования по ОСТ4А ГО.070.015.",
        ]
        self.assertEqual(assemble_items(lines), [
            "1*Размеры для справок.",
            "2 Отклонение от симметричного расположения надписей",
            "относительно центра отверстий не более 1 мм.",
            "3 Надписи и линии выполнить методом сеткографии краской",
            "трафаретной черной нейтральной 45971-01 ТУ 29-02-889-94.",
            "Для надписей шрифт 6-Пр5 ГОСТ 26.020-80, кроме указанных особо.",
            "4 Знаки заземления выполнить методом сеткографии краской",
            "5 Остальные технические требования по ОСТ4А ГО.070.015.",
        ])


class TrimToItemsTests(unittest.TestCase):
    def setUp(self):
        self.processor = OCRProcessor(lang="rus_gost", production_mode=False,
                                      save_dir="/tmp/tt_tests")

    def test_header_before_first_item_is_dropped(self):
        lines = [
            "---- СХОдНЫй контур - ГОСГ 13755-81",
            "Степень точности",
            "1 Гр. КТ 75 ОСТ 95-10-72.",
            "2*Размер обеспеч. инстр.",
        ]
        self.assertEqual(self.processor._trim_to_items(lines), [
            "1 Гр. КТ 75 ОСТ 95-10-72.",
            "2*Размер обеспеч. инстр.",
        ])

    def test_trailing_drawing_note_is_dropped(self):
        lines = [
            "1 Гр. КТ 75 ОСТ 95-10-72.",
            "2 Маркировать обозначение изделия по бирке.",
            "8 отв. фФЯН13(+022",
            ") нЕТТОТВЫ паль О72Х16НАБ",
        ]
        self.assertEqual(self.processor._trim_to_items(lines), [
            "1 Гр. КТ 75 ОСТ 95-10-72.",
            "2 Маркировать обозначение изделия по бирке.",
        ])

    def test_abbreviation_continuation_is_kept(self):
        lines = [
            "1 Неуказанные радиусы скруглений 0,4 мм.",
            "Обеспеч. инстр.",
            "2 Необработанные поверхности очистить от загрязнений, ржавчины и",
            "окалины.",
            "3 Покрытие: Хим. Фос. прм.",
        ]
        self.assertEqual(self.processor._trim_to_items(lines), [
            "1 Неуказанные радиусы скруглений 0,4 мм.",
            "Обеспеч. инстр.",
            "2 Необработанные поверхности очистить от загрязнений, ржавчины и",
            "окалины.",
            "3 Покрытие: Хим. Фос. прм.",
        ])

    def test_item_with_space_before_asterisk_is_kept(self):
        lines = [
            "1 *Размеры для справок.",
            "2 Отклонение от симметричного расположения надписей",
            "относительно центра отверстий не более 1 мм.",
        ]
        self.assertEqual(self.processor._trim_to_items(lines), lines)

    def test_item_with_lost_number_is_kept(self):
        """Номер пункта потерялся в OCR — строка не должна пропасть."""
        lines = [
            "2 Отклонение от симметричного расположения надписей",
            "трафаретной черной нейтральной 45971-01 ТУ 29-02-889-94.",
            "Для надписей шрифт 6-Пр5 ГОСТ 26.020-80, кроме указанных особо.",
            "Толщина линий от 1 мм до 1,5 мм.",
            "5 Остальные технические требования по ОСТ4А ГО.070.015.",
        ]
        self.assertEqual(self.processor._trim_to_items(lines), lines)

    def test_item_with_glued_number_is_kept(self):
        """«1Гр. КТ 75 ОСТ 95-10-72.» — номер слипся со словом."""
        lines = [
            "1Гр. КТ 75 ОСТ 95-10-72.",
            "2 *Размер обеспеч. инстр.",
        ]
        self.assertEqual(self.processor._trim_to_items(lines), lines)

    def test_text_without_items_is_returned_as_is(self):
        lines = ["Текст без пунктов", "вторая строка"]
        self.assertEqual(self.processor._trim_to_items(lines), lines)


class AssembleNumberingTests(unittest.TestCase):
    def test_misread_item_number_does_not_break_continuations(self):
        """«3» прочитано как «5» — продолжения всё равно остаются продолжениями.

        Последовательность 1, 2, 5, 4, 5 в чертеже невозможна, значит «5»
        после «2» — это на самом деле «3».
        """
        lines = [
            "1 Сварку выполнить по документации предприятия.",
            "2 Контроль качества сварных соединений выполнить по ХУ!",
            "комплексу контроля ОСТ 5Р.9654-2015. Нормы оценки качества по",
            "категории ОСТ 5Р.9654-2015.",
            "5 *Размеры для справок.",
            "4 Взаимное расположение паза Д трубы поз. 3.",
            "5 Допуск перпендикулярности труб поз. 2, 5.",
        ]
        self.assertEqual(assemble_items(lines), [
            "1 Сварку выполнить по документации предприятия.",
            "2 Контроль качества сварных соединений выполнить по ХУ!",
            "комплексу контроля ОСТ 5Р.9654-2015. Нормы оценки качества по",
            "категории ОСТ 5Р.9654-2015.",
            "3*Размеры для справок.",
            "4 Взаимное расположение паза Д трубы поз. 3.",
            "5 Допуск перпендикулярности труб поз. 2, 5.",
        ])


class ExtractBlocksShapeTests(unittest.TestCase):
    """extract_with_blocks отдаёт блоки словарями с bbox — так их ждёт админка."""

    def _processor(self):
        processor = OCRProcessor(lang="rus_gost", production_mode=True)

        class _Image:
            shape = (1000, 1000, 3)

        processor.pdf_to_images = lambda pdf_bytes: [_Image()]
        processor.detect_text_blocks = lambda image: [{"bbox": (10, 20, 300, 400)}]
        processor._merge_adjacent_boxes = lambda blocks: blocks
        processor._suppress_overlapping_boxes = lambda blocks, page_area=None: blocks
        processor.filter_noise_blocks = lambda image, blocks, **kwargs: blocks
        processor.sort_blocks_by_columns = lambda blocks, tolerance: blocks
        processor.extract_text_from_block = (
            lambda image, bbox, **kwargs: ("1 Сварной шов тавровый", False, []))
        processor._is_stamp_block = lambda text: False
        return processor

    def test_blocks_are_dicts_with_text_and_bbox(self):
        text, blocks = self._processor().extract_with_blocks(b"pdf", "test.pdf")
        self.assertIn("Сварной шов тавровый", text)
        self.assertEqual(len(blocks), 1)
        self.assertIsInstance(blocks[0], dict)
        self.assertEqual(blocks[0]["bbox"], (10, 20, 300, 400))
        self.assertIn("Сварной шов тавровый", blocks[0]["text"])


if __name__ == "__main__":
    unittest.main()

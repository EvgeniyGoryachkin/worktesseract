import unittest
from pathlib import Path

import tt_extractor
from tt_extractor import OCRProcessor, assemble_items

ft = tt_extractor
TEACH_ROOT = Path(__file__).resolve().parents[1]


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

    def test_roman_numerals_normalized_inside_blocks(self):
        processor = self._processor()
        processor.extract_text_from_block = (
            lambda image, bbox, **kwargs: ("Исполнение 1У. Класс У.", False, []))
        text, blocks = processor.extract_with_blocks(b"pdf", "test.pdf")
        self.assertIn("Исполнение IV. Класс V.", text)
        self.assertIn("Исполнение IV. Класс V.", blocks[0]["text"])


class EngineFromEnvTests(unittest.TestCase):
    """Движок обязан собираться из .env — иначе теряются дроби.

    При общем kernel 30x90 дилатация слипает надпись материала в один блок,
    дробная черта внутри не находится, и вместо
    «Круг В1-1-НД-70 ГОСТ 2590-2006/Ст5пс1-3ГП ГОСТ 555-2005»
    читается «Круг ВН-НЛ-/0 ГОГГ 2220-2008» (чертёж К7856-12014).
    """

    def test_from_env_uses_per_format_kernel(self):
        import numpy as np
        import config_env as cfg
        engine = ft.OCRProcessor.from_env()
        self.assertTrue(engine.auto_format)
        self.assertTrue(engine.format_settings)
        # лист A3: 420 мм по длинной стороне при 300 dpi
        page = np.zeros((3509, 4963, 3), dtype=np.uint8)
        kw, kh, di = engine._resolve_kernel_params(page)
        a3 = cfg.OCR_FORMAT_SETTINGS["A3"]
        self.assertEqual((kw, kh, di),
                         (a3["kernel_width"], a3["kernel_height"],
                          a3["dilation_iterations"]))

    def test_overrides_are_applied(self):
        engine = ft.OCRProcessor.from_env(debug=True, production_mode=False)
        self.assertTrue(engine.debug)
        self.assertFalse(engine.production_mode)

    def test_entry_points_do_not_build_engine_by_hand(self):
        """Ни одна точка входа не создаёт OCRProcessor с ручными параметрами."""
        for name in ("pdf_processors.py", "main.py", "code_masks.py",
                     "tt_extractor.py"):
            source = (TEACH_ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("OCRProcessor(dpi=", source, name)


class NumberRefineTests(unittest.TestCase):
    """Правило замены при пословном уточнении чисел (3↔5).

    Общий проход читает «3-Пр3» как «5-Пр5», а одиночное слово (psm 8) —
    верно. Но на настоящем «5...5-Пр5» psm 8 выдаёт «3...5-Пр3», поэтому
    менять токен можно только при согласии двух проходов.
    """

    def setUp(self):
        self.engine = OCRProcessor(lang="rus_gost", production_mode=False)

    def test_digits_and_junk_helpers(self):
        self.assertEqual(self.engine._digits_of("30895.1-2002-т."), "3089512002")
        self.assertEqual(self.engine._junk_count("$-Пр3"), 1)
        self.assertEqual(self.engine._junk_count("3-Пр3"), 0)

    def test_accepts_when_digits_agree(self):
        # «$-Пр3» (psm 6) и «3-Пр3» (psm 8) дают одну и ту же тройку
        self.assertTrue(self.engine._accept_refined("3-Пр3", "33", "3"))
        self.assertTrue(self.engine._accept_refined("26.020-80.", "2602080", "2602080"))

    def test_rejects_when_psm8_flips_real_five(self):
        # настоящее «5...5-Пр5»: psm 8 предлагает «3...5-Пр3» — не принимаем
        self.assertFalse(self.engine._accept_refined("3...5-Пр3", "355", "555"))
        self.assertFalse(self.engine._accept_refined("3,2", "32", "52"))

    def test_accepts_known_standard_number_with_one_digit_fixed(self):
        # 30895.1 → 30893.1: одна цифра, и номер есть в справочнике
        self.assertTrue(self.engine._accept_refined(
            "30893.1-2002-т.", "3089312002", "3089512002"))

    def test_rejects_known_to_known_standard_swap(self):
        # «29-02-889-93» и «-94» оба есть в справочнике: одну валидную
        # ссылку нельзя переписывать в другую по одному чтению psm 8.
        self.assertFalse(self.engine._accept_refined(
            "29-02-889-94", "290288994", "290288993", "29-02-889-93"))
        # а если исходный токен в справочнике не значится — замена допустима
        self.assertTrue(self.engine._accept_refined(
            "30893.1-2002-т.", "3089312002", "3089512002", "30895.1-2002-т."))

    def test_known_code_checks_multi_group_numbers_whole(self):
        # «29-02-889-93» нельзя считать известным только по первой паре
        # «29-02», иначе известным становится любой номер с тем же началом.
        self.assertTrue(self.engine._is_known_code("29-02-889-93"))
        self.assertTrue(self.engine._is_known_code("29-02-889-94"))
        self.assertFalse(self.engine._is_known_code("29-02-889-95"))
        self.assertTrue(self.engine._is_known_code("2246-70"))

    def test_standard_number_regex_marks_only_numbers(self):
        """Уточнять по двум голосам можно только номера стандартов.

        Иначе «48», «77», «45» и подобные размеры получат ложное исправление.
        """
        regex = OCRProcessor._STANDARD_NUMBER_RE
        for token in ("19905-2015", "7550-77", "30893.2-2002", "2.105-95",
                      "29-02-889-93"):
            self.assertTrue(regex.fullmatch(token), token)
        for token in ("48", "77", "45", "155", "85816720", "45-50"):
            self.assertFalse(regex.fullmatch(token), token)

    def test_typefont_suffix_fixed_without_touching_height(self):
        """«-Пр5» → «-Пр3», но высота шрифта («4...5») остаётся."""
        engine = OCRProcessor(lang="rus_gost", production_mode=False)
        self.assertEqual(engine._fix_typefont_suffix("6-Пр5", "6-Пр3"), "6-Пр3")
        self.assertEqual(engine._fix_typefont_suffix("4...5-Пр5", "3...5-Пр3"),
                         "4...5-Пр3")
        # кандидат не подтверждает «-Пр3» — не меняем
        self.assertEqual(engine._fix_typefont_suffix("6-Пр5", "6-Пр5"), "6-Пр5")
        self.assertEqual(engine._fix_typefont_suffix("3-Пр3", "3-Пр3"), "3-Пр3")

    def test_apply_number_fixes_replaces_substring(self):
        fixes = {"19905-2015": "19903-2015", "7550-77": "7350-77"}
        source = "1 Материал: Лист Б-О-ПН-8 ГОСТ 19905-2015/08Х18Н10Т-М46 ГОСТ 7550-77"
        self.assertEqual(
            OCRProcessor._apply_number_fixes(source, fixes),
            "1 Материал: Лист Б-О-ПН-8 ГОСТ 19903-2015/08Х18Н10Т-М46 ГОСТ 7350-77")

    def test_apply_number_fixes_ignores_absent_and_identical(self):
        source = "ГОСТ 6465-76"
        self.assertEqual(
            OCRProcessor._apply_number_fixes(source, {"19905-2015": "19903-2015"}),
            source)
        self.assertEqual(
            OCRProcessor._apply_number_fixes(source, {"6465-76": "6465-76"}),
            source)

    def test_subsequence_helper(self):
        self.assertTrue(self.engine._is_subsequence("3", "33"))
        self.assertFalse(self.engine._is_subsequence("555", "355"))


class TokenVoteHelpersTests(unittest.TestCase):
    """Помощники голосования: замена только цифр, марка проволоки, точка в номере."""

    def test_replace_digits_keeps_letters_and_punctuation(self):
        cases = {
            ("5Р.9654-2015", "596342015"): "5Р.9634-2015",
            ("0,5", "03"): "0,3",
            ("ЭА-595/9", "3959"): "ЭА-395/9",
            ("Св-10Х16Н25АМ6", "1016256"): "Св-10Х16Н25АМ6",
        }
        for (token, digits), expected in cases.items():
            self.assertEqual(OCRProcessor._replace_digits(token, digits), expected)

    def test_replace_digits_requires_same_length(self):
        self.assertEqual(OCRProcessor._replace_digits("0,5", "123"), "0,5")

    def test_wire_grade_normalized_only_with_context(self):
        line = "- сварные швы № 1, 4 проволокой С6-04Х19Н1ИМ3 ГОСТ 2246-70;"
        self.assertIn("проволокой Св-04Х19Н1ИМ3", ft.normalize_wire_grade(line))
        # без слова «проволок» не трогаем
        self.assertEqual(ft.normalize_wire_grade("С6-04Х19Н1ИМ3"), "С6-04Х19Н1ИМ3")

    def test_code_dot_restored_before_dictionary(self):
        self.assertEqual(ft.normalize_code_dot("ОСТ 5Р,9634-2015:"),
                         "ОСТ 5Р.9634-2015:")
        # 9633 — реальный стандарт (есть в справочнике), меняется только точка
        self.assertEqual(ft.normalize_technical_text("18 ОСТ 5Р,9633-2015:"),
                         "18 ОСТ 5Р.9633-2015:")
        self.assertEqual(ft.normalize_technical_text("18 ОСТ 5Р,9654-2015:"),
                         "18 ОСТ 5Р.9634-2015:")


class SuspectTokenTests(unittest.TestCase):
    """Голосование по одиночным чтениям для ошибок 3↔4/5.

    Голосование дорогое (6 чтений на токен), поэтому обрабатываются только
    подозрительные токены: смешанные буквы/цифры, даты и «-Пр». Размеры,
    идентификаторы и номера стандартов сюда не попадают.
    """

    def setUp(self):
        self.engine = OCRProcessor(lang="rus_gost", production_mode=False)

    def test_suspect_tokens_are_selected(self):
        for token in ("Ст5пс1-ЗГП", "5...5-Пр5", "26.0З.2024", "К/856-12014"):
            self.assertTrue(self.engine._is_suspect_token(token), token)

    def test_plain_numbers_are_not_suspect(self):
        for token in ("6,3", "1050-205", "19905-2015", "45-50", "48", "85816720"):
            self.assertFalse(self.engine._is_suspect_token(token), token)

    def test_apply_token_fixes_exact_and_substring(self):
        text = ("1 Материал: Круг В1-1-НД-70 ГОСТ 2590-2006/Ст5пс1-3ГП ГОСТ 535-2005\n"
                "7 Маркировать шрифтом 4...5-Пр5 ГОСТ 26.020-80.")
        fixes = {"Ст5пс1-ЗГП": "Ст3пс1-3ГП", "5...5-Пр5": "3...5-Пр3"}
        fixed = self.engine._apply_token_fixes(text, fixes)
        self.assertIn("2006/Ст3пс1-3ГП", fixed)
        self.assertIn("шрифтом 3...5-Пр3", fixed)

    def test_apply_token_fixes_keeps_absent(self):
        text = "7 Маркировать шрифтом 4...5-Пр5 ГОСТ 26.020-80."
        self.assertEqual(
            self.engine._apply_token_fixes(text, {}), text)


class TechnicalTextTests(unittest.TestCase):
    """Цифры 3/5/2 и класс допусков: то, что OCR стабильно портит.

    Предобработка (масштаб, интерполяция, psm) цифру не чинит: «Ra 6,5»
    читается так при любых настройках. Поэтому нормализуем по контексту.
    """

    def test_tolerance_class_extra_k_removed(self):
        self.assertEqual(
            ft.normalize_tolerance_class("Общие допуски по ГОСТ 30893.2-2002-ткК."),
            "Общие допуски по ГОСТ 30893.2-2002-тК.")
        self.assertEqual(
            ft.normalize_tolerance_class("Допуски по ГОСТ 30893.2-2002 - mкK."),
            "Допуски по ГОСТ 30893.2-2002 - mK.")
        # без лишней «к» строка не меняется
        for line in ("Общие допуски по ГОСТ 30893.2-2002-тК.",
                     "Допуски по ГОСТ 30893.2-2002 - m."):
            self.assertEqual(ft.normalize_tolerance_class(line), line)

    def test_standard_number_one_digit_typo_fixed(self):
        self.assertEqual(ft.fix_standard_codes("ГОСТ 30894.2-2002-ткК"),
                         "ГОСТ 30893.2-2002-ткК")
        self.assertEqual(ft.fix_standard_codes("ГОСТ 555-2005"),
                         "ГОСТ 535-2005")

    def test_confirmed_numbers_are_protected(self):
        """Подтверждённый корпусом номер не «исправляется» на похожий."""
        for line in ("ГОСТ 7350-77", "ГОСТ 535-2005", "ГОСТ 6465-76"):
            self.assertEqual(ft.fix_standard_codes(line), line, line)

    def test_unknown_number_is_kept(self):
        line = "ГОСТ 19905-2015"
        self.assertEqual(ft.fix_standard_codes(line), line)

    def test_roughness_follows_gost_row(self):
        cases = {"Ra 6,5": "Ra 6,3", "Ra 3,5": "Ra 3,2", "Ra 0.4": "Ra 0,4"}
        for source, expected in cases.items():
            self.assertEqual(ft.normalize_roughness(source), expected, source)
        for line in ("Ra 6,3", "Ra 0,4", "Ra 12,5", "Ra 0,025", "Ra 25"):
            self.assertEqual(ft.normalize_roughness(line), line)

    def test_full_normalization_on_real_line(self):
        self.assertEqual(
            ft.normalize_technical_text(
                "1 Материал-заменитель: Круг ... Ст5пс1-3ГП ГОСТ 555-2005"),
            "1 Материал-заменитель: Круг ... Ст5пс1-3ГП ГОСТ 535-2005")
        self.assertEqual(
            ft.normalize_technical_text("4 Общие допуски по ГОСТ 30894.2-2002-ткК."),
            "4 Общие допуски по ГОСТ 30893.2-2002-тК.")

    def test_real_corpus_changes_only_known_typos(self):
        corpus = TEACH_ROOT / "results" / "training_corpus.txt"
        if not corpus.is_file():
            self.skipTest("нет корпуса")
        changed = []
        for line in corpus.read_text(encoding="utf-8", errors="replace").splitlines():
            fixed = ft.normalize_technical_text(line)
            if fixed != line:
                changed.append((line, fixed))
        expected = [
            ("Сварку выполнить по требованиям ОСТ 5Р.9653-2015.",
             "Сварку выполнить по требованиям ОСТ 5Р.9633-2015."),
            ("Контроль качества сварных соединений выполнить по ОСТ 5Р.9654-2015.",
             "Контроль качества сварных соединений выполнить по ОСТ 5Р.9634-2015."),
            ("Нормы оценки качества по ОСТ 5Р.9654-2015.",
             "Нормы оценки качества по ОСТ 5Р.9634-2015."),
            ("1 Общие допуски по ГОСТ 30894.2-2002-ткК.",
             "1 Общие допуски по ГОСТ 30893.2-2002-тК."),
            ("5 Общие допуски по ГОСТ 30894.1-2002-т.",
             "5 Общие допуски по ГОСТ 30893.1-2002-т."),
            ("4 Общие допуски по ГОСТ 30893.2-2002-ткК.",
             "4 Общие допуски по ГОСТ 30893.2-2002-тК."),
        ]
        self.assertEqual(changed, expected)


class RomanNumeralTests(unittest.TestCase):
    """Римские цифры: в ГОСТ-шрифте X и Х — один контур, поэтому чиним контекстом."""

    def test_category_with_slipped_strokes(self):
        self.assertEqual(
            ft.normalize_roman_numerals(
                "Нормы оценки качества по Ш категории ОСТ 5Р.9654-2015."),
            "Нормы оценки качества по III категории ОСТ 5Р.9654-2015.")

    def test_cyrillic_homoglyphs_in_context(self):
        cases = {
            "Форма И.": "Форма II.",
            "Исполнение 1У.": "Исполнение IV.",
            "Класс У.": "Класс V.",
            "Тип Х.": "Тип X.",
            "рис. 1У": "рис. IV",
            "табл. Х1.": "табл. XI.",
        }
        for source, expected in cases.items():
            self.assertEqual(ft.normalize_roman_numerals(source), expected, source)

    def test_latin_romans_are_kept(self):
        for line in ("Форма II.", "II. Технические требования", "Класс IV.",
                     "Размеры для исполнений I, II, III."):
            self.assertEqual(ft.normalize_roman_numerals(line), line)

    def test_item_numbers_are_not_converted(self):
        for line in ("3 Тип соединения.", "1 Тип заготовки - отливка.",
                     "2 Общие допуски по ГОСТ 30893.2-2002-тК."):
            self.assertEqual(ft.normalize_roman_numerals(line), line)

    def test_cyrillic_words_are_not_touched(self):
        for line in ("Покрытие: Хим. Фос. прм.",
                     "ОСТ В5Р.9374-81",
                     "Св-04Х19Н1М3 ГОСТ 2246-70;",
                     "Х = 25 мм",
                     "Координата Х и У.",
                     "Взаимное расположение паза Д трубы поз. 3."):
            self.assertEqual(ft.normalize_roman_numerals(line), line)

    def test_context_is_taken_across_line_break(self):
        """На чертеже ключевое слово часто переносится на следующую строку.

        Реальный случай с чертежа КЛАБ.301329.369СБ: «выполнить по ХУШ» /
        «комплексу контроля», «по Ш» / «категории».
        """
        source = ("2 Контроль качества сварных соединений выполнить по ХУШ\n"
                  "комплексу контроля ОСТ 5Р.9654-2015. Нормы оценки качества по Ш\n"
                  "категории ОСТ 5Р.9654-2015.")
        expected = ("2 Контроль качества сварных соединений выполнить по XVIII\n"
                    "комплексу контроля ОСТ 5Р.9654-2015. Нормы оценки качества по III\n"
                    "категории ОСТ 5Р.9654-2015.")
        self.assertEqual(ft.normalize_roman_numerals(source), expected)

    def test_slipped_strokes_inside_token(self):
        """«ХУШ» — это XVIII, «!1» — это II: штрихи слиплись внутри токена."""
        cases = {
            "по ХУШ комплексу контроля": "по XVIII комплексу контроля",
            "по !1 категории ОСТ 5Р.9634-2015.": "по II категории ОСТ 5Р.9634-2015.",
            "по ХУ! комплексу контроля": "по XVI комплексу контроля",
            "Форма П.": "Форма II.",
        }
        for source, expected in cases.items():
            self.assertEqual(ft.normalize_roman_numerals(source), expected, source)

    def test_range_and_enumeration(self):
        """Перечисления и диапазоны: «разделов П-У1, 1Х, Х1, ХП»."""
        self.assertEqual(
            ft.normalize_roman_numerals(
                "разработанной с учетом требований разделов П-У1, 1Х, Х1, ХП НП-104-18."),
            "разработанной с учетом требований разделов II-VI, IX, XI, XII НП-104-18.")
        # арабские номера пунктов перечислением не становятся римскими
        self.assertEqual(ft.normalize_roman_numerals("1-5 категории"), "1-5 категории")
        self.assertEqual(ft.normalize_roman_numerals("3, 4, 5 Тип соединения."),
                         "3, 4, 5 Тип соединения.")

    def test_multiline_and_empty(self):
        self.assertEqual(ft.normalize_roman_numerals(""), "")
        self.assertIsNone(ft.normalize_roman_numerals(None))
        self.assertEqual(
            ft.normalize_roman_numerals("Форма И.\nКласс У."),
            "Форма II.\nКласс V.")

    def test_real_corpus_is_unchanged(self):
        corpus = TEACH_ROOT / "results" / "training_corpus.txt"
        if not corpus.is_file():
            self.skipTest("нет корпуса")
        changed = []
        for line in corpus.read_text(encoding="utf-8", errors="replace").splitlines():
            if ft.normalize_roman_numerals(line) != line:
                changed.append(line)
        self.assertEqual(changed, [], f"ложные срабатывания: {changed[:5]}")

    def test_real_corpus_blocks_change_only_true_romans(self):
        """На блоках (как в реальном OCR) меняются только настоящие римские.

        Единственные изменения по всему корпусу (~14 000 строк) —
        «по ХУШ» → «по XVIII» и «по !1» → «по II» из чертежа
        КЛАБ.301329.369СБ.
        """
        corpus = TEACH_ROOT / "results" / "training_corpus.txt"
        if not corpus.is_file():
            self.skipTest("нет корпуса")
        lines = corpus.read_text(encoding="utf-8", errors="replace").splitlines()
        changed = []
        for start in range(0, len(lines), 8):
            block = "\n".join(lines[start:start + 8])
            out = ft.normalize_roman_numerals(block)
            if out == block:
                continue
            for before, after in zip(block.split("\n"), out.split("\n")):
                if before != after:
                    changed.append((before, after))
        expected = [
            ("2 Контроль качества сварных соединений выполнить по ХУШ",
             "2 Контроль качества сварных соединений выполнить по XVIII"),
            ("комплексу контроля ОСТ 5Р.9634-2015. Нормы оценки качества по !1",
             "комплексу контроля ОСТ 5Р.9634-2015. Нормы оценки качества по II"),
        ]
        self.assertEqual(changed, expected)


if __name__ == "__main__":
    unittest.main()

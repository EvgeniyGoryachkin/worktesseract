import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import finetune_tesseract as ft


TEACH_ROOT = Path(__file__).resolve().parents[1]
BASE_UNICHARSET = TEACH_ROOT / "sub_modules" / "langdata_lstm" / "rus" / "rus.unicharset"
REAL_MODEL = TEACH_ROOT / "sub_modules" / "tesseract" / "tessdata" / "rus_gost.traineddata"

STUB_SIZE = 11_889          # столько весит proto-model без компонента lstm


def make_unicharset(path, chars):
    lines = [str(len(chars))]
    lines.extend(f"{ch}\t1\t1\t0\t0\t0" for ch in chars)
    path = Path(path)
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")
    return path


def make_stub(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(STUB_SIZE))
    return path


def fake_cfg(root: Path) -> SimpleNamespace:
    """Минимальный двойник Config: только атрибуты, которые читают этапы."""
    root = Path(root)
    tesstrain = root / "tesstrain"
    for sub in (tesstrain / "data", root / "logs", root / "gt", root / "out", root / "tessdata"):
        sub.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        teach_root=root,
        training_text=root / "rus.training_text",
        unicharset=BASE_UNICHARSET,
        tesstrain_dir=tesstrain,
        tessdata_dir=root / "tessdata",
        gt_dir=root / "gt",
        output_dir=root / "out",
        split_script=None,
        fonts_conf=root / "fonts.conf",
        model_name="rus_gost",
        start_model="rus",
        max_iterations=100,
        log_dir=root / "logs",
        run_ts="20261214_120000",
        extra_chars="",
    )


class UnicharsetCharsTests(unittest.TestCase):
    def test_base_unicharset_has_cyrillic_and_no_new_symbols(self):
        chars = ft.load_unicharset_chars(BASE_UNICHARSET)
        self.assertIn("А", chars)
        self.assertIn("я", chars)
        self.assertIn("1", chars)
        self.assertGreaterEqual(len(chars), 100)
        # эти символы появились в новом корпусе, но в базовой модели их нет
        for foreign in ("Ø", "±", "×", "H", "R", "C"):
            self.assertNotIn(foreign, chars)

    def test_missing_file_gives_empty_set(self):
        self.assertEqual(ft.load_unicharset_chars(None), set())
        self.assertEqual(ft.load_unicharset_chars(Path("/nope/absent.unicharset")), set())

    def test_parses_count_from_first_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = make_unicharset(Path(tmp) / "tiny.unicharset", ["А", "б", "5"])
            self.assertEqual(ft.load_unicharset_chars(path), {"А", "б", "5"})


class AllowedCharsTests(unittest.TestCase):
    def test_base_alphabet_without_extra(self):
        cfg = SimpleNamespace(unicharset=BASE_UNICHARSET, extra_chars="")
        chars = ft.allowed_chars(cfg)
        self.assertEqual(chars, ft.load_unicharset_chars(BASE_UNICHARSET))
        self.assertNotIn("I", chars)
        self.assertNotIn("V", chars)
        self.assertNotIn("X", chars)

    def test_extra_chars_added_to_base(self):
        cfg = SimpleNamespace(unicharset=BASE_UNICHARSET, extra_chars="IVX")
        chars = ft.allowed_chars(cfg)
        self.assertEqual(chars - ft.load_unicharset_chars(BASE_UNICHARSET), {"I", "V", "X"})
        # остальная латиница и спецсимволы по-прежнему не разрешены
        for foreign in ("Y", "H", "Ø", "±"):
            self.assertNotIn(foreign, chars)

    def test_whitespace_in_extra_ignored(self):
        cfg = SimpleNamespace(unicharset=BASE_UNICHARSET, extra_chars=" I V X ")
        self.assertEqual(ft.allowed_chars(cfg) - ft.load_unicharset_chars(BASE_UNICHARSET),
                         {"I", "V", "X"})

    def test_missing_unicharset_gives_only_extra(self):
        cfg = SimpleNamespace(unicharset=None, extra_chars="IVX")
        self.assertEqual(ft.allowed_chars(cfg), {"I", "V", "X"})


class FilterTextLinesTests(unittest.TestCase):
    def test_keeps_cyrillic_only(self):
        charset = ft.load_unicharset_chars(BASE_UNICHARSET)
        lines = [
            "Сварной шов тавровый",
            "Ø300h12",
            "± t3/2",
            "HRC 45",
            "RAL 7035",
        ]
        kept, dropped, bad = ft.filter_text_lines(lines, charset)
        self.assertEqual(kept, ["Сварной шов тавровый"])
        self.assertEqual(dropped, 4)
        self.assertIn("Ø", bad)
        self.assertIn("±", bad)
        self.assertIn("H", bad)
        self.assertNotIn(" ", bad)

    def test_roman_numerals_kept_only_with_extra_chars(self):
        base = ft.load_unicharset_chars(BASE_UNICHARSET)
        lines = ["Форма II.", "Исполнение IV.", "Класс V.", "Вариант XII.", "Класс Y."]
        kept, dropped, bad = ft.filter_text_lines(lines, base)
        self.assertEqual(kept, [])
        self.assertEqual(dropped, 5)
        self.assertEqual(bad, {"I", "V", "X", "Y"})
        kept, dropped, bad = ft.filter_text_lines(lines, base | set("IVX"))
        self.assertEqual(kept, ["Форма II.", "Исполнение IV.", "Класс V.", "Вариант XII."])
        self.assertEqual(dropped, 1)
        self.assertEqual(bad, {"Y"})

    def test_counts_and_bad_chars(self):
        kept, dropped, bad = ft.filter_text_lines(
            ["АБ 12", "АБ", "АБØ", "±1"], {"А", "Б", "1", "2"})
        self.assertEqual(kept, ["АБ 12", "АБ"])
        self.assertEqual(dropped, 2)
        self.assertEqual(bad, {"Ø", "±"})

    def test_space_can_be_forbidden(self):
        kept, dropped, _ = ft.filter_text_lines(["АБ 12"], {"А", "Б", "1", "2"},
                                                keep_space=False)
        self.assertEqual((kept, dropped), ([], 1))

    def test_empty_input(self):
        self.assertEqual(ft.filter_text_lines([], {"А"}), ([], 0, set()))
        self.assertEqual(ft.filter_text_lines(None, {"А"}), ([], 0, set()))


class TraineddataComponentTests(unittest.TestCase):
    @unittest.skipUnless(REAL_MODEL.is_file(), "нет рабочей модели rus_gost.traineddata")
    @unittest.skipUnless(ft.shutil.which("combine_tessdata"), "нет combine_tessdata в PATH")
    def test_real_model_has_lstm(self):
        self.assertIn("lstm", ft.traineddata_components(REAL_MODEL))
        self.assertTrue(ft.has_lstm_network(REAL_MODEL))

    def test_proto_shell_has_no_lstm(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = make_stub(Path(tmp) / "rus_gost.traineddata")
            self.assertFalse(ft.has_lstm_network(stub))
            self.assertFalse(ft.has_lstm_network(Path(tmp) / "absent.traineddata"))


class FindTraineddataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = fake_cfg(self.root)

    def test_skips_newer_proto_shell(self):
        good = self.cfg.output_dir / "rus_gost.traineddata"
        good.write_bytes(bytes(ft.MIN_MODEL_BYTES + 1))
        stub = make_stub(self.cfg.tesstrain_dir / "data" / "rus_gost.traineddata")
        os.utime(good, (1_000_000, 1_000_000))       # старая, но рабочая модель
        os.utime(stub, (2_000_000, 2_000_000))       # свежий proto-shell
        self.assertGreater(stub.stat().st_mtime, good.stat().st_mtime)
        with mock.patch.object(ft, "traineddata_components", return_value={"lstm"}):
            self.assertEqual(ft.find_traineddata(self.cfg), good)

    def test_none_when_only_proto_shell(self):
        make_stub(self.cfg.tesstrain_dir / "data" / "rus_gost.traineddata")
        self.assertIsNone(ft.find_traineddata(self.cfg))


class StageInstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = fake_cfg(self.root)
        self.target = self.cfg.tessdata_dir / "rus_gost.traineddata"
        self.target.write_bytes(b"OLD")
        self.args = SimpleNamespace(dry_run=False)

    def test_refuses_proto_shell(self):
        make_stub(self.cfg.tesstrain_dir / "data" / "rus_gost.traineddata")
        with self.assertRaises(RuntimeError) as ctx:
            ft.stage_install(self.cfg, self.args)
        self.assertIn("lstm", str(ctx.exception))
        self.assertEqual(self.target.read_bytes(), b"OLD")     # модель не тронута

    def test_installs_model_with_lstm(self):
        model = self.cfg.output_dir / "rus_gost.traineddata"
        model.write_bytes(bytes(ft.MIN_MODEL_BYTES + 10))
        with mock.patch.object(ft.shutil, "which", return_value=None), \
                mock.patch.object(ft, "find_traineddata", return_value=model):
            info = ft.stage_install(self.cfg, self.args)
        self.assertEqual(self.target.read_bytes(), model.read_bytes())
        self.assertEqual(info["size_mb"], round((ft.MIN_MODEL_BYTES + 10) / 1e6, 2))
        self.assertTrue(info["backup"] and Path(info["backup"]).is_file())
        # модель синхронизируется в git-копию trained_data/ (из неё собирается Docker)
        git_copy = self.root / "trained_data" / "rus_gost.traineddata"
        self.assertEqual(info["trained_data"], str(git_copy))
        self.assertEqual(git_copy.read_bytes(), model.read_bytes())

    def test_trained_data_copy_updated_on_reinstall(self):
        model = self.cfg.output_dir / "rus_gost.traineddata"
        model.write_bytes(bytes(ft.MIN_MODEL_BYTES + 1))
        with mock.patch.object(ft.shutil, "which", return_value=None), \
                mock.patch.object(ft, "find_traineddata", return_value=model):
            ft.stage_install(self.cfg, self.args)
        model.write_bytes(bytes(ft.MIN_MODEL_BYTES + 2))
        with mock.patch.object(ft.shutil, "which", return_value=None), \
                mock.patch.object(ft, "find_traineddata", return_value=model):
            ft.stage_install(self.cfg, self.args)
        git_copy = self.root / "trained_data" / "rus_gost.traineddata"
        self.assertEqual(git_copy.stat().st_size, ft.MIN_MODEL_BYTES + 2)


#_фейковый генератор ground-truth: пишет, какой текст ему передали, и создаёт одну тройку
FAKE_SPLIT = chr(10).join([
    "import argparse",
    "import os",
    "",
    "parser = argparse.ArgumentParser()",
    "parser.add_argument('--training-text')",
    "parser.add_argument('--output-dir')",
    "parser.add_argument('--unicharset')",
    "parser.add_argument('--font')",
    "parser.add_argument('--fonts-conf')",
    "parser.add_argument('--limit')",
    "parser.add_argument('--max-len')",
    "args = parser.parse_args()",
    "",
    "os.makedirs(args.output_dir, exist_ok=True)",
    "with open(args.training_text, encoding='utf-8') as src:",
    "    text = src.read()",
    "with open(os.path.join(args.output_dir, 'seen.txt'), 'w', encoding='utf-8') as log:",
    "    log.write(args.training_text + chr(10) + text)",
    "lines = [line for line in text.splitlines() if line]",
    "if lines:",
    "    base = os.path.join(args.output_dir, 'rus_0')",
    "    with open(base + '.gt.txt', 'w', encoding='utf-8') as gt:",
    "        gt.write(lines[0])",
    "    with open(base + '.box', 'w', encoding='utf-8') as box:",
    "        box.write('0 0 10 10 0')",
    "    with open(base + '.tif', 'wb') as tif:",
    "        tif.write(bytes([73, 73, 42, 0]))",
]) + chr(10)


class CheckGtCharsetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = fake_cfg(self.root)
        self.args = SimpleNamespace(no_charset_filter=False)

    def _gt(self, name, text):
        path = self.cfg.gt_dir / f"{name}.gt.txt"
        path.write_text(text, encoding="utf-8")
        return path

    def test_clean_gt_passes(self):
        self._gt("rus_0", "Сварной шов тавровый")
        self._gt("rus_1", "Катет шва 6 мм")
        self.assertIsNone(ft.check_gt_charset(self.cfg, self.args))

    def test_foreign_symbols_raise(self):
        self._gt("rus_0", "Сварной шов тавровый")
        self._gt("rus_1", "Ø300h12")
        with self.assertRaises(RuntimeError) as ctx:
            ft.check_gt_charset(self.cfg, self.args)
        self.assertIn("алфавит", str(ctx.exception))
        self.assertIn("Ø", str(ctx.exception))

    def test_filter_can_be_disabled(self):
        self._gt("rus_1", "Ø300h12")
        self.args.no_charset_filter = True
        self.assertIsNone(ft.check_gt_charset(self.cfg, self.args))

    def test_roman_numerals_allowed_with_extra_chars(self):
        self._gt("rus_0", "Форма II.")
        self._gt("rus_1", "Исполнение IV.")
        with self.assertRaises(RuntimeError) as ctx:
            ft.check_gt_charset(self.cfg, self.args)
        self.assertIn("I", str(ctx.exception))
        self.cfg.extra_chars = "IVX"
        self.assertIsNone(ft.check_gt_charset(self.cfg, self.args))

    def test_dry_run_only_warns(self):
        self._gt("rus_1", "Ø300h12")
        self.args.dry_run = True
        self.assertIsNone(ft.check_gt_charset(self.cfg, self.args))


class StageSplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = fake_cfg(self.root)
        self.corpus = self.root / "corpus.txt"
        self.corpus.write_text(chr(10).join([
            "Сварной шов тавровый",
            "Ø300h12",
            "HRC 45",
            "Катет шва 6 мм",
        ]) + chr(10), encoding="utf-8")
        self.script = self.root / "fake_split.py"
        self.script.write_text(FAKE_SPLIT, encoding="utf-8")
        self.cfg.split_script = self.script
        self.args = SimpleNamespace(split_cwd=None, corpus_txt=str(self.corpus),
                                    font_name=None, samples_limit=0, split_max_len=200,
                                    split_arg=None, dry_run=False,
                                    no_charset_filter=False, text_file=None)

    def _seen(self):
        path_arg, text = (self.cfg.gt_dir / "seen.txt").read_text(
            encoding="utf-8").split(chr(10), 1)
        return Path(path_arg), text

    def test_passes_filtered_text_to_generator(self):
        info = ft.stage_split(self.cfg, self.args)
        path_arg, text = self._seen()
        self.assertEqual(path_arg.name, f"split_text_{self.cfg.run_ts}.txt")
        self.assertEqual(path_arg.parent, self.cfg.log_dir)
        self.assertIn("Сварной шов тавровый", text)
        self.assertIn("Катет шва 6 мм", text)
        self.assertNotIn("Ø", text)
        self.assertNotIn("HRC", text)
        self.assertGreaterEqual(info["pairs"], 1)

    def test_original_corpus_is_not_touched(self):
        before = self.corpus.read_text(encoding="utf-8")
        ft.stage_split(self.cfg, self.args)
        self.assertEqual(self.corpus.read_text(encoding="utf-8"), before)

    def test_text_file_lines_reach_split(self):
        extra = self.root / "extra.txt"
        extra.write_text(chr(10).join(["Форма II.", "3 отв. 5,5 мм.", "Класс Y."]) + chr(10),
                         encoding="utf-8")
        self.args.text_file = [str(extra)]
        self.cfg.extra_chars = "IVX"
        ft.stage_split(self.cfg, self.args)
        _path, text = self._seen()
        self.assertIn("Форма II.", text)
        self.assertIn("3 отв. 5,5 мм.", text)
        self.assertIn("Сварной шов тавровый", text)      # строки корпуса тоже на месте
        self.assertNotIn("Класс Y.", text)               # латиница Y не разрешена

    def test_text_file_roman_dropped_without_extra_chars(self):
        extra = self.root / "extra.txt"
        extra.write_text("Форма II.\n", encoding="utf-8")
        self.args.text_file = [str(extra)]
        ft.stage_split(self.cfg, self.args)
        _path, text = self._seen()
        self.assertNotIn("Форма II.", text)

    def test_no_charset_filter_uses_raw_corpus(self):
        self.args.no_charset_filter = True
        ft.stage_split(self.cfg, self.args)
        path_arg, text = self._seen()
        self.assertEqual(path_arg, self.corpus)
        self.assertIn("Ø300h12", text)


EXTRA_FILE = TEACH_ROOT / "tresh" / "finetune_extra.txt"


class ExtraTrainFileTests(unittest.TestCase):
    def test_all_lines_pass_filter(self):
        self.assertTrue(EXTRA_FILE.is_file(), f"нет файла {EXTRA_FILE}")
        lines = EXTRA_FILE.read_text(encoding="utf-8").splitlines()
        self.assertGreater(len(lines), 200)
        # Римские цифры из файла убраны: в ГОСТ-шрифте X ≡ Х, I ≡ | (данные противоречивы).
        cfg = SimpleNamespace(unicharset=BASE_UNICHARSET, extra_chars="")
        kept, dropped, bad = ft.filter_text_lines(lines, ft.allowed_chars(cfg))
        self.assertEqual(dropped, 0, f"символы вне алфавита: {sorted(bad)}")
        text = chr(10).join(kept)
        for token in ("тК", "3 отв."):
            self.assertIn(token, text)
        self.assertFalse(set("IVX") & set(text), "римские цифры в extra не нужны")

    def test_parse_args_reads_extra_chars_from_env(self):
        with mock.patch.dict(os.environ, {"FINETUNE_EXTRA_CHARS": "IVX"}):
            args = ft.parse_args([])
        self.assertEqual(args.extra_chars, "IVX")


if __name__ == "__main__":
    unittest.main()
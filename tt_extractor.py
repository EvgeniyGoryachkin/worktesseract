import os
import sys
import datetime
import difflib
import cv2
import numpy as np
import pytesseract
from pytesseract import Output
from pdf2image import convert_from_bytes
from logger import logger
import re
from collections import Counter
os.environ["QT_QPA_PLATFORM"] = "xcb"

# === ДОБАВЛЕНО 1: whitelist с пробелом и сборка пунктов ===================
# Пробел ВНУТРИ строки обязателен: без него Tesseract 5 вырезает пробелы.
TESS_WL = ("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
           " "
           "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
           "0123456789.,:;()/-—«»№°%*")

TESS_BASE = ("--oem 1 -c preserve_interword_spaces=1 "
             "-c load_system_dawg=0 -c load_freq_dawg=0 -c load_number_dawg=0 "
             "-c load_unambig_dawg=0 -c load_bigram_dawg=0 -c load_punc_dawg=0")

# Номер пункта: цифра (или её гомоглиф), затем ЗАГЛАВНАЯ или '*', тело > 9 символов.
# Отсекает "4 по чертежу.", "1 0,3 мм на", "2, 3. Прохождение", "12 элементов".
ITEM_RE = re.compile(r'^([\dОOЗз$SбБВЧ+]{1,2})[.)]?(\s*)([А-ЯЁ*].{9,})$')


TO_DIG = {ord(k): v for k, v in {
    "О": "0", "O": "0", "З": "3", "з": "3", "б": "6", "Б": "6",
    "В": "8", "Ч": "4", "S": "5", "$": "3"}.items()}

CODE_START = re.compile(r'^(Св|ГОСТ|ОСТ|ТУ|ЭА|ПФ|КЛАБ)')
_ABBREV_TOKEN_RE = re.compile(r'^[А-Яа-яЁё]{2,10}\.$')


def is_continuation_line(line):
    """Строка очевидно продолжает пункт, а не начинает новый.

    Признаки: начинается со строчной буквы («отверстиями +0,5 мм.»),
    с дефиса (перечисление), состоит из сокращений («Обеспеч. инстр.»)
    или начинается с обозначения стандарта («ГОСТ 5632-2014 по п. 2…»).
    """
    text = (line or "").strip()
    if not text:
        return False
    if text[0].islower() or text[0] in "-—–":
        return True
    tokens = text.split()
    if 0 < len(tokens) <= 4 and all(_ABBREV_TOKEN_RE.match(t) for t in tokens):
        return True
    return bool(CODE_START.match(text))

def parse_item_number(line):
    """Возвращает (номер, тело пункта) или (None, строка).

    Номер может быть записан гомоглифами («$ Общие допуски», «З Размер»),
    слипшимся со словом («1Гр. КТ 75») или с точкой/скобкой («2. Размер»).
    """
    m = ITEM_RE.match(line)
    if not m:
        return None, line
    raw, sep, body = m.group(1), m.group(2), m.group(3).strip()
    if not (raw[0].isdigit() or sep):      # «ОСТ 5Р…» без пробела — не номер
        return None, line
    digits = raw.translate(TO_DIG)
    if not digits.isdigit():
        return None, line
    return int(digits), body


# --- Римские цифры: контекстная нормализация гомоглифов ---------------------
# В шрифте ГОСТ 2.304 латинские I/X нарисованы теми же контурами, что «|» и «Х»,
# а V обучением почти не набирается (в корпусе единицы примеров). Поэтому модель
# выдаёт кириллические гомоглифы, а римские цифры восстанавливаем по контексту:
# «по Ш категории» → «по III категории», «Исполнение 1У» → «Исполнение IV».
_ROMAN_V = frozenset('VУуY')
_ROMAN_X = frozenset('XХхЖж')
_ROMAN_I = frozenset('I|1l!')
_ROMAN_CHARS = _ROMAN_V | _ROMAN_X | _ROMAN_I
# Слипшиеся штрихи: модель читает «II» как «П»/«И»/«!1», «III» как «Ш»,
# «IV» как «М». Разворачиваются в том числе внутри токена: «ХУШ» → «XVIII».
_ROMAN_SLIPPED = {'Ш': 'III', 'ш': 'III', 'И': 'II', 'П': 'II', 'М': 'IV'}
# Токен-кандидат: гомоглифы, слипшиеся штрихи и разделители перечислений
# («разделов П-У1, 1Х, Х1»). Длина ограничена, чтобы не трогать слова целиком.
_ROMAN_TOKEN_RE = re.compile(
    '^[%s]{1,12}$' % re.escape(
        ''.join(sorted(_ROMAN_CHARS | set(_ROMAN_SLIPPED))) + '-,'))
# Разделители диапазонов и перечислений внутри токена.
_ROMAN_SPLIT_RE = re.compile(r'([-,])')
_ROMAN_VALID_RE = re.compile(r'^(X{0,3})(IX|IV|V?I{0,3})$')
# Ключевые слова перед римской цифрой: «Форма IV», «раздел II», «рис. VI».
_ROMAN_BEFORE = frozenset({
    'форма', 'форме', 'исполнение', 'исполнении', 'вариант', 'варианте',
    'схема', 'схеме', 'тип', 'типе', 'класс', 'класса', 'классу',
    'категория', 'категории', 'степень', 'степени', 'группа', 'группе',
    'серия', 'серии', 'модификация', 'модификации',
    'раздел', 'разделе', 'раздела', 'разделу', 'разделы', 'разделов',
    'рис', 'рисунок', 'табл', 'таблица', 'том', 'часть',
})
# Ключевые слова после римской цифры: «по III категории», «I класс».
_ROMAN_AFTER = frozenset({
    'категории', 'категория', 'класса', 'класс', 'степени', 'степень',
    'группы', 'группа', 'формы', 'форма', 'исполнения', 'исполнение',
    'типа', 'тип', 'комплекс', 'комплекса', 'комплексу', 'комплексе',
    'категорий',
})


def _roman_from_token(core):
    """'(токен) -> (римская запись | None, были ли замены)'.

    Слипшиеся штрихи разворачиваются внутри токена, поэтому длина
    результата может отличаться от длины исходного токена («ХУШ» → «XVIII»).
    """
    out = []
    changed = False
    for ch in core:
        if ch in _ROMAN_SLIPPED:
            out.append(_ROMAN_SLIPPED[ch])
            changed = True
        elif ch in _ROMAN_V:
            out.append('V')
            changed = changed or ch != 'V'
        elif ch in _ROMAN_X:
            out.append('X')
            changed = changed or ch != 'X'
        elif ch in _ROMAN_I:
            out.append('I')
            changed = changed or ch != 'I'
        else:
            return None, False
    roman = ''.join(out)
    if not _ROMAN_VALID_RE.match(roman):
        return None, False
    return roman, changed


def _roman_tokens(core):
    """'(токен) -> (римская запись | None, были ли замены) с диапазонами.

    Каждая часть перечисления нормализуется отдельно, разделители
    сохраняются: «П-У1, 1Х» → «II-VI, IX».
    """
    out = []
    changed = False
    for part in _ROMAN_SPLIT_RE.split(core):
        if part in ('-', ','):
            out.append(part)
            continue
        roman, part_changed = _roman_from_token(part)
        if not roman:
            return None, False
        out.append(roman)
        changed = changed or part_changed
    return ''.join(out), changed


def normalize_roman_numerals(text):
    """Заменяет кириллические гомоглифы на латинские I/V/X в римских цифрах.

    Работает только в явных контекстах («Форма II.», «по III категории»,
    «рис. IV», строка-заголовок «II. Технические требования»), поэтому
    «Хим. Фос. прм.», «Св-04Х19Н1М3», «поз. 5» и «Х = 25 мм» не меняются.
    Иначе цифру от буквы отличить нельзя: в ГОСТ-шрифте X и Х — один контур.

    Контекст берётся по всему тексту, а не внутри строки: на чертеже строка
    часто переносится ровно перед ключевым словом («выполнить по ХУШ» /
    «комплексу контроля»), и тогда соседнее слово оказывается на другой
    строке. Переводы строк при сборке сохраняются.
    """
    if not text:
        return text
    chunks = []
    starts = set()
    for line in str(text).split('\n'):
        chunk = [w for w in line.split(' ') if w]
        if chunk:
            starts.add(len(chunks))
        chunks.extend(chunk)

    out = []
    # Перечисление после ключевого слова: «разделов П-У1, 1Х, Х1».
    chain = False
    for index, word in enumerate(chunks):
        lead = word[:len(word) - len(word.lstrip('('))]
        core = word[len(lead):].rstrip('.,;:')
        tail = word[len(lead) + len(core):]
        prev = chunks[index - 1].rstrip('.,;:').lower() if index else ''
        nxt = chunks[index + 1].rstrip('.,;:').lower() if index + 1 < len(chunks) else ''
        pure_digits = bool(core) and all(ch.isdigit() or ch == '-' for ch in core)
        # Заголовок «II. Технические требования» — только в начале строки.
        strong = prev in _ROMAN_BEFORE or (index in starts and tail in ('.', ')'))
        weak = nxt in _ROMAN_AFTER
        # Продолжение перечисления: элемент идёт за уже распознанной римской
        # цифрой через запятую и сам состоит не из одних цифр (иначе «1, 2, 3»
        # — это номера пунктов, а не римские цифры).
        if chain and not pure_digits:
            strong = True
        chain = False
        if core and _ROMAN_TOKEN_RE.match(core):
            roman, changed = _roman_tokens(core)
            # «1 Тип заготовки» — это пункт 1, а не римская I
            if roman and changed and not (pure_digits and weak) and (strong or weak):
                out.append(f'{lead}{roman}{tail}')
                chain = tail.rstrip().endswith(',')
                continue
        out.append(word)

    result = []
    pos = 0
    for line in str(text).split('\n'):
        chunk = [w for w in line.split(' ') if w]
        result.append(' '.join(out[pos:pos + len(chunk)]))
        pos += len(chunk)
    return '\n'.join(result)


# --- Обозначения стандартов, классы допусков и шероховатость --------------
# Tesseract систематически путает 3 с 5/2/4: «ГОСТ 30893.2-2002» читается
# «30894.2», «535-2005» — «555-2005», «Ra 6,3» — «Ra 6,5». Предобработка
# (масштаб, интерполяция, psm) это не лечит, поэтому чиним по контексту:
# номер стандарта сверяем со списком валидных (codes_seed.txt), класс
# допусков — по шаблону, шероховатость — по ряду ГОСТ 2789-73.
_STANDARD_CODE_RE = re.compile(
    # Номер может содержать буквы: «ОСТ 5Р.9634-2015», «ОСТ В5Р.9374-81».
    r'(?P<prefix>\b(?:ГОСТ|ОСТ|ТУ)\s+)'
    r'(?P<num>(?:[А-ЯA-Z]{1,3})?\d[\d.А-ЯA-Z]{1,9})-(?P<year>\d{2,4})')
# «…-2002-ткК» / «…-2002 - mкK»: модель вставляет лишнюю «к» перед классом.
# Полный номер целиком, в том числе многогрупповой: «29-02-889-93»,
# «2211-022-00203312-2001». _STANDARD_CODE_RE выделяет из такого только
# первую пару («29-02»), поэтому «известным» становился любой номер с
# тем же началом.
_FULL_CODE_RE = re.compile(
    r'(?:[А-ЯA-Z]{1,3})?\d[\d.А-ЯA-Z]{0,9}(?:-\d{1,5}){0,2}-\d{2,4}')
_TOLERANCE_CLASS_RE = re.compile(
    r'(?P<head>\b(?:ГОСТ|ОСТ|ТУ)\s+\d[\d.]{2,9}-\d{2,4}\s*-?\s*)'
    r'(?P<base>[тmмcсT])[кk](?P<grade>[КKHНLЛ])')
_RA_RE = re.compile(r'(?P<prefix>\bRa\s*)(?P<value>\d+(?:[.,]\d+)?)')
# Ряд Ra по ГОСТ 2789-73 (то, что реально встречается в чертежах).
_RA_VALUES = frozenset({
    '0,012', '0,025', '0,05', '0,1', '0,2', '0,4', '0,8', '1,6', '3,2',
    '6,3', '12,5', '25', '50', '100',
})
_CODES_CACHE = {}


def _seed_codes():
    """Валидные номера стандартов и «неприкосновенный» список (кэшируется).

    candidates — codes_seed.txt: эталонные обозначения, по ним ищем опечатку.
    protected  — candidates + codes_confirmed.txt (номера, подтверждённые
    корпусом). Защищённый номер не «исправляется» никогда, иначе
    ГОСТ 7350-77 легко превращается в ГОСТ 7550-77.
    """
    if 'codes' in _CODES_CACHE:
        return _CODES_CACHE['codes']
    base_dir = os.path.dirname(os.path.abspath(__file__))

    def read(path):
        found, full = set(), set()
        try:
            with open(path, encoding='utf-8', errors='replace') as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    match = _STANDARD_CODE_RE.search(line)
                    if match:
                        found.add((match.group('num'), match.group('year')))
                    whole = _FULL_CODE_RE.search(line)
                    if whole:
                        full.add(whole.group(0))
        except OSError:
            pass
        return found, full

    candidates, full = read(os.path.join(base_dir, 'codes_seed.txt'))
    confirmed, full_confirmed = read(os.path.join(base_dir, 'codes_confirmed.txt'))
    # Подтверждённые корпусом номера защищаем от «исправлений»: иначе
    # ГОСТ 7350-77 превращался бы в 7550-77 (оба есть в справочнике).
    _CODES_CACHE['codes'] = {
        'candidates': candidates,
        'protected': candidates | confirmed,
        'full': full | full_confirmed,
    }
    return _CODES_CACHE['codes']


def _one_digit_apart(left, right):
    """Строки той же длины, различающиеся ровно в одной позиции."""
    return (len(left) == len(right)
            and sum(1 for a, b in zip(left, right) if a != b) == 1)


def fix_standard_codes(text):
    """Исправляет номер стандарта по эталонному списку, если ошибка в одной цифре.

    «ГОСТ 555-2005» → «ГОСТ 535-2005», «ГОСТ 30894.2-2002» → «ГОСТ 30893.2-2002»:
    прочитанного номера нет среди эталонных, а кандидат отличается одной
    цифрой при том же годе. Номера из «подтверждённых» (codes_confirmed.txt)
    не трогаются — иначе существующий ГОСТ 7350-77 «исправлялся» бы на 7550-77.
    """
    table = _seed_codes()
    candidates, protected = table['candidates'], table['protected']
    if not candidates or not text:
        return text
    known_nums = {num for num, _year in candidates}

    def repl(match):
        num, year = match.group('num'), match.group('year')
        if (num, year) in protected:
            return match.group(0)
        options = [other for other in known_nums
                   if _one_digit_apart(num, other) and (other, year) in candidates]
        if len(options) != 1:
            return match.group(0)
        return f"{match.group('prefix')}{options[0]}-{year}"

    return _STANDARD_CODE_RE.sub(repl, text)


def normalize_tolerance_class(text):
    """Убирает лишнюю «к» в классе допусков: «-ткК» → «-тК», «mкK» → «mK»."""
    if not text:
        return text

    def repl(match):
        return f"{match.group('head')}{match.group('base')}{match.group('grade')}"

    return _TOLERANCE_CLASS_RE.sub(repl, text)


def normalize_roughness(text):
    """Приводит Ra к ряду ГОСТ 2789-73: «Ra 6,5» → «Ra 6,3».

    Значение вне ряда заменяется, только если есть ровно один кандидат из
    ряда, отличающийся одной цифрой (иначе оставляем как прочитано).
    """
    if not text:
        return text

    def repl(match):
        value = match.group('value').replace('.', ',')
        if value in _RA_VALUES:
            return f"{match.group('prefix')}{value}"
        candidates = [known for known in _RA_VALUES
                      if _one_digit_apart(value, known)]
        if len(candidates) != 1:
            return match.group(0)
        return f"{match.group('prefix')}{candidates[0]}"

    return _RA_RE.sub(repl, text)


# Марка проволоки всегда «Св-» (Св-04Х19Н11М3, Св-10Х16Н25АМ6), но в
# ГОСТ-шрифте «в» легко читается как «6»: «проволокой С6-04Х19Н1ИМ3».
_WIRE_GRADE_RE = re.compile(r'\bС[6б]-(?=\d)')


_CODE_COMMA_RE = re.compile(r'(\b(?:ГОСТ|ОСТ|ТУ)\s+[А-ЯA-Z0-9]{0,4}),(?=\d)')


def normalize_code_dot(text):
    """Возвращает точку в номере стандарта: «ОСТ 5Р,9634» → «ОСТ 5Р.9634»."""
    if not text:
        return text
    return _CODE_COMMA_RE.sub(lambda m: f'{m.group(1)}.', text)


def normalize_wire_grade(text):
    """Возвращает «Св-» в марке проволоки, если рядом есть слово «проволок»."""
    if not text or 'проволок' not in text.lower():
        return text
    return _WIRE_GRADE_RE.sub('Св-', text)


def normalize_technical_text(text):
    """Чинит обозначения, которые OCR стабильно портит в цифрах.

    Порядок важен: сначала номер стандарта (по списку валидных), затем класс
    допусков (он стоит сразу после номера), затем шероховатость Ra.
    """
    if not text:
        return text
    # Сначала восстанавливаем точку в номере («5Р,9633» → «5Р.9633»), иначе
    # словарная сверка номер не увидит.
    text = normalize_code_dot(text)
    text = fix_standard_codes(text)
    text = normalize_tolerance_class(text)
    text = normalize_wire_grade(text)
    return normalize_roughness(text)


def assemble_items(lines, renumber=True, restore_missing=True):
    """Собирает пункты технических требований, опираясь на их номера.

    Номер, который виден в чертеже, сохраняется — он и есть настоящий номер
    пункта. Строка без номера считается продолжением предыдущего пункта,
    если следующий распознанный номер идёт ровно за текущим (значит, между
    ними пунктов не было). Иначе OCR потерял номер, и он восстанавливается.
    """
    parsed = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        number, body = parse_item_number(line)
        parsed.append((line, number, body))

    # Выравниваем распознанные номера. Если номер больше следующего за ним,
    # значит он прочитан неверно (например, «3» как «5») — в этом случае
    # берём ожидаемое значение.
    numbered = [i for i, (_, num, _) in enumerate(parsed) if num is not None]
    previous = 0
    for position, index in enumerate(numbered):
        number = parsed[index][1]
        next_number = None
        for later in numbered[position + 1:]:
            next_number = parsed[later][1]
            break
        if number <= previous or (next_number is not None and next_number < number):
            number = previous + 1
            parsed[index] = (parsed[index][0], number, parsed[index][2])
        previous = number

    out = []
    expected = 1
    for index, (line, number, body) in enumerate(parsed):
        if number is not None:
            # Сами цифры номера в чертеже распознаются ненадёжно (3↔5, 6↔4),
            # поэтому номер всегда сквозной, а распознанный нужен только
            # чтобы понять, где граница пункта.
            sep = '' if body.startswith('*') else ' '
            out.append(f"{expected}{sep}{body}")
            expected += 1
            continue

        next_number = None
        for _line, other, _body in parsed[index + 1:]:
            if other is not None:
                next_number = other
                break

        # Продолжение: строка не похожа на новый пункт по форме, либо
        # следующий номер идёт ровно за текущим (значит, пропуска не было).
        is_continuation = (is_continuation_line(line)
                           or next_number is None
                           or next_number <= expected)
        if is_continuation or not restore_missing or not out:
            out.append(line)
        else:
            out.append(f"{expected} {body}")
            expected += 1
    return out
# === КОНЕЦ ДОБАВЛЕНИЯ 1 ===================================================


class OCRProcessor:
    # Признаки штампа / ЭЦП / основной надписи. Раньше это были подстроки
    # с обязательным пробелом в конце, поэтому «Владелец подписи:»,
    # «Сертификат:» или «Сборочный чертеж» (без хвостового пробела)
    # не отсеивались и попадали в технические требования.
    _STAMP_MARKERS = (
        "документ подписан",
        "сертификат",
        "владелец подписи",
        "действительно с",
        "копировал",
        "копиробал",
        "версия:",
        "эцп",
        "укэп",
        "унэп",
        "сборочный чертеж",
        "формат а",
        # Штампы и основная надпись:
        "т.контр.",
        "н.контр.",
        "разраб.",
        "пров.",
        "утв.",
        "№ докум.",
        "подп.",
    )
    # Короткие поля основной надписи: «Лит.», «Масса», «Масштаб»
    _STAMP_FIELDS_RE = re.compile(r"^(лит\.|масса|масшт\w*\.?)\b", re.IGNORECASE)
    # Строка-пункт: номер (возможны гомоглифы) + пробел + слово с заглавной (или «*»)
    _ITEM_LINE_RE = re.compile(
        r'^\s*[\dОOЗз$SбБВЧ+]{1,2}(?:[.)]\s*|\s*\*\s*|\s+|(?=[А-ЯЁ][а-яё]))[А-ЯЁ]')
    # Строка-сокращение, продолжающая пункт: «Обеспеч. инстр.»
    _ABBREV_TOKEN_RE = re.compile(r'^[А-Яа-яЁё]{2,10}\.$')

    def __init__(self, dpi=300, lang="rus_gost", psm=6, char_whitelist="", min_area_ratio=0.0005, width_tolerance=0.3,
                 save_images=False, save_dir=None, use_advanced=True,
                 kernel_width=40, kernel_height=60, dilation_iterations=2,
                 debug=False, production_mode=True, frac_height_ratio=2.0, word_merge_kernel_width=15,
                 format_settings=None, auto_format=True):
        self.dpi = dpi
        self.lang = lang
        self.psm = psm
        self.min_area_ratio = min_area_ratio
        self.width_tolerance = width_tolerance
        self.save_images = save_images
        self.save_dir = save_dir or "ocr_debug"
        self.use_advanced = use_advanced
        self.kernel_width = kernel_width
        self.kernel_height = kernel_height
        self.dilation_iterations = dilation_iterations
        self.debug = debug
        self.production_mode = production_mode
        self.char_whitelist = char_whitelist
        self.frac_height_ratio = frac_height_ratio
        self.word_merge_kernel_width = word_merge_kernel_width
        self.format_settings = format_settings or {}
        self.auto_format = auto_format
        if self.save_images or not self.production_mode:
            os.makedirs(self.save_dir, exist_ok=True)

    @classmethod
    def from_env(cls, **overrides):
        """Собирает движок из config_env — единый источник настроек OCR.

        Все точки входа (CLI `python3 tt_extractor.py`, `pdf_processors`,
        `main.py`, `code_masks`) должны создавать движок только так. Иначе
        общие kernel_* расходятся с per-format настройками: при kernel 30x90
        вертикальная дилатация слипает надпись в один блок, дробная черта
        внутри него не находится и вместо «Круг …-70 ГОСТ 2590-2006/Ст3пс1-3ГП
        ГОСТ 535-2005» читается «Круг ВН-НЛ-/0 ГОГГ 2220-2008»
        (чертёж К7856-12014). При per-format A3 (30x60) блоки мелкие и
        дробь распознаётся.
        """
        import config_env as cfg
        params = dict(
            dpi=cfg.OCR_DPI,
            lang=cfg.OCR_LANG,
            psm=cfg.OCR_PSM,
            min_area_ratio=cfg.OCR_MIN_AREA_RATIO,
            width_tolerance=cfg.OCR_WIDTH_TOLERANCE,
            save_images=cfg.SAVE_IMAGES,
            save_dir=cfg.RESULTS_DIR,
            use_advanced=cfg.OCR_USE_ADVANCED_RECOGNITION,
            kernel_width=cfg.OCR_KERNEL_WIDTH,
            kernel_height=cfg.OCR_KERNEL_HEIGHT,
            dilation_iterations=cfg.OCR_DILATION_ITERATIONS,
            debug=cfg.DEBUG,
            production_mode=cfg.IS_PRODUCTION,
            char_whitelist=cfg.OCR_CHAR_WHITELIST,
            format_settings=cfg.OCR_FORMAT_SETTINGS,
            auto_format=cfg.OCR_AUTO_FORMAT,
        )
        params.update(overrides)
        return cls(**params)

    def _detect_page_format(self, image):
        """Определяет формат страницы по длинной стороне в мм.
        DPI-нормализация: max(w, h) / dpi * 25.4 = длинная сторона в мм.
        Диапазоны подобраны так, чтобы захватывать обрезки/рамки:
        A4: < 350 мм   (A4 = 297 мм)
        A3: 350–480    (A3 = 420 мм)
        A2: 480–650    (A2 = 594 мм)
        A1: 650–900    (A1 = 841 мм)
        A0: >= 900     (A0 = 1189 мм)
        """
        h, w = image.shape[:2]
        max_dim_mm = max(w, h) / self.dpi * 25.4
        if max_dim_mm < 350:
            return "A4"
        if max_dim_mm < 480:
            return "A3"
        if max_dim_mm < 650:
            return "A2"
        if max_dim_mm < 900:
            return "A1"
        return "A0"

    def _resolve_kernel_params(self, image):
        """Возвращает (kernel_width, kernel_height, dilation_iterations) для страницы.
        Приоритет:
        1. per-format настройка (если auto_format=True и формат определён);
        2. общие self.kernel_* (fallback).
        """
        if not self.auto_format or not self.format_settings:
            return self.kernel_width, self.kernel_height, self.dilation_iterations
        fmt = self._detect_page_format(image)
        settings = self.format_settings.get(fmt) or {}
        kw = settings.get("kernel_width", self.kernel_width)
        kh = settings.get("kernel_height", self.kernel_height)
        di = settings.get("dilation_iterations", self.dilation_iterations)
        if self.debug:
            print(f"[auto_format] формат={fmt}, kernel={kw}x{kh}, iter={di}")
        return kw, kh, di

    def pdf_to_images(self, pdf_bytes):
        try:
            pil_images = convert_from_bytes(pdf_bytes, dpi=self.dpi)
            images = [np.array(img) for img in pil_images]
            logger.debug(f"PDF преобразован в {len(images)} изображений")
            return images
        except Exception as e:
            logger.error(f"Ошибка конвертации PDF: {e}")
            return []

    def preprocess_image(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        sharpen_kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
        binary = cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        return binary

    def _is_real_text_block(self, roi):
        if roi.size == 0:
            return False
        try:
            data = pytesseract.image_to_data(
                roi, lang=self.lang, output_type=Output.DICT, config='--psm 6'
            )
        except Exception:
            return False
        good_words = 0
        total_conf = 0
        n_conf = 0
        for i in range(len(data['text'])):
            text = data['text'][i].strip()
            if not text:
                continue
            try:
                conf = int(float(data['conf'][i]))
            except (ValueError, TypeError):
                continue
            if conf < 0:
                continue
            total_conf += conf
            n_conf += 1
            stripped = text.rstrip('.,:;!?')
            if re.fullmatch(r'[А-Яа-яЁёA-Za-z]{3,}', stripped) and conf >= 60:
                good_words += 1
                continue
            if (len(stripped) >= 4
                    and re.fullmatch(r'[А-Яа-яЁёA-Za-z0-9\-./,№()]+', stripped)
                    and re.search(r'[А-Яа-яЁёA-Za-z]{2,}', stripped)
                    and conf >= 50):
                good_words += 1
        avg_conf = (total_conf / n_conf) if n_conf else 0
        return good_words >= 2 or (good_words >= 1 and avg_conf >= 75)

    def is_likely_drawing(self, roi, block_info=None):
        if roi.size == 0:
            return False
        h, w = roi.shape[:2]
        area_total = h * w
        if area_total == 0:
            return False
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_contour_area = sum(cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 50)
        contour_ratio = large_contour_area / area_total
        min_line_len = max(30, int(min(w, h) * 0.5))
        lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi/180, threshold=30,
                                minLineLength=min_line_len, maxLineGap=3)
        line_mask = np.zeros_like(binary)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
                if length < min_line_len:
                    continue
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, 2)
        hough_ratio = cv2.countNonZero(line_mask) / area_total
        # Если контуров/линий очень много — это точно чертёж, даже если есть текст
        if contour_ratio > 0.4 and hough_ratio > 0.1:
            if self.debug and block_info:
                print(f"  Блок {block_info} отброшен как чертёж (много линий)")
            return True
        # Если текста нет — тоже отбрасываем
        if not self._is_real_text_block(roi):
            if self.debug and block_info:
                print(f"  Блок {block_info} отброшен (нет текста)")
            return True
        # Если текста много и линий мало — оставляем
        if self.debug and block_info:
            print(f"  Блок {block_info} оставлен как текст")
        return False

    def _is_stamp_block(self, text):
        if not text:
            return False
        low = re.sub(r"\s+", " ", text.lower()).strip()
        if any(marker in low for marker in self._STAMP_MARKERS):
            return True
        # «Лит. | Масса | Масштаб» — поля основной надписи, но только в
        # короткой строке: в требованиях слово «масса» бывает в предложении.
        if len(low.split()) <= 4 and self._STAMP_FIELDS_RE.match(low):
            return True
        return False

    def _find_fraction_line(self, word_roi):
        """Ищет горизонтальную линию-разделитель дроби внутри ROI.
        Возвращает Y-координату центра линии или None.
        Отсекает линии рамки чертежа, которые на маленьких A4 проходят
        вплотную к тексту и ложно интерпретируются как дробная черта:
        - рамка обычно занимает > 85% ширины ROI;
        - рамка часто идёт по самому краю ROI (top/bottom);
        - у настоящей дробной черты высота 1–2 px, у контура рамки
            высота может разъезжаться при Otsu/морфологии.
        """
        gray = cv2.cvtColor(word_roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        roi_w = word_roi.shape[1]
        roi_h = word_roi.shape[0]
        if roi_w < 10 or roi_h < 10:
            return None
        line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (roi_w // 3, 1))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, line_kernel)
        contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        best_cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(best_cnt)
        # 1) Слишком короткая — не дробь
        if w < roi_w * 0.3:
            return None
        # 2) Слишком длинная (почти на всю ширину) — это рамка, а не дробная черта
        if w > roi_w * 0.85:
            return None
        # 3) Контур «толстый» по вертикали — это не линия, а закрашенная область
        if h > max(8, int(roi_h * 0.10)):
            return None
        line_center_y = y + h // 2
        # 4) Линия на самом краю ROI — это рамка/подчёркивание, не дробь
        if line_center_y < roi_h * 0.15 or line_center_y > roi_h * 0.85:
            return None
        return line_center_y

    def filter_drawing_from_roi(self, roi):
        if roi.size == 0:
            return roi
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        drawing_mask = np.zeros_like(binary)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            # Удаляем только длинные линии (рамки, границы таблиц).
            # Буквы и дефисы (длина до 150px) остаются нетронутыми.
            if max(w, h) > 150 and (min(w, h) < 10 or area < 1000):
                drawing_mask[labels == i] = 255
        cleaned = roi.copy()
        cleaned[drawing_mask > 0] = (255, 255, 255)
        return cleaned

    @staticmethod
    def _looks_like_real_fraction(num_text, den_text):
        """True, если num/den — действительно дробь ('1', '2', '5/16', 'Ø8'),
        а не куски длинного обозначения стали/ГОСТа.
        """
        num = (num_text or "").strip()
        den = (den_text or "").strip()
        if not num or not den:
            return False
        # Дробь — это одно короткое «слово» сверху и одно снизу, без длинных фраз
        if len(num.split()) > 1 or len(den.split()) > 1:
            return False
        # Ни числитель, ни знаменатель не должны быть длинными
        if len(num) > 12 or len(den) > 12:
            return False
        # В дроби обычно только цифры/латиница/°, не должно быть «ГОСТ», «МПа», «мм»
        if re.search(r'[А-Яа-яЁё]{3,}', num) or re.search(r'[А-Яа-яЁё]{3,}', den):
            return False
        return True

    def _is_text_fragment(self, fragment):
        if fragment.size == 0:
            return False
        try:
            config = '--psm 7 -c tessedit_char_whitelist=0123456789АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя.,:;()"'
            res = pytesseract.image_to_string(fragment, lang=self.lang, config=config).strip()
            return len(res) > 0
        except Exception:
            return False

    def _extract_as_fraction(self, block_image):
        """Ищет горизонтальную линию, режет блок на 2 части, распознаёт их 
        и склеивает в вид 'числитель/знаменатель'.
        Возвращает (text, is_fraction).
        """
        gray = cv2.cvtColor(block_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Ищем длинную горизонтальную линию
        h, w = block_image.shape[:2]
        if h > 200 or w > 400:
            return None, False
        lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi/180, threshold=30,
                                minLineLength=w * 0.3, maxLineGap=5)
        if lines is None:
            return None, False
        # Находим саму длинную горизонтальную линию
        best_y = None
        best_len = 0
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) > 3:  # не горизонтальная
                continue
            length = abs(x2 - x1)
            if length > best_len:
                best_len = length
                best_y = (y1 + y2) // 2
        if best_y is None or best_y < h * 0.15 or best_y > h * 0.85:
            return None, False
        # Режем
        top_part = block_image[0:best_y - 2, :]
        bot_part = block_image[best_y + 2:, :]
        if top_part.size == 0 or bot_part.size == 0:
            return None, False
        # Распознаём по отдельности
        config = '--psm 7'
        top_text = pytesseract.image_to_string(top_part, lang=self.lang, config=config).strip()
        bot_text = pytesseract.image_to_string(bot_part, lang=self.lang, config=config).strip()
        # Чистим от мусора
        top_clean = re.sub(r'[^\w.,\-]', '', top_text)
        bot_clean = re.sub(r'[^\w.,\-]', '', bot_text)
        # Если обе части содержат текст — это дробь
        if top_clean and bot_clean:
            return f"{top_clean}/{bot_clean}", True
        return None, False

    def get_merged_word_boxes(self, roi):
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, lang=self.lang,
                                         output_type=Output.DICT,
                                         config='--psm 6')
        mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        for i in range(len(data['level'])):
            text = data['text'][i].strip()
            if not text:
                continue
            w, h = data['width'][i], data['height'][i]
            if w <= 0 or h <= 0:
                continue
            x, y = data['left'][i], data['top'][i]
            mask[y:y+h, x:x+w] = 255
        merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                                                 (self.word_merge_kernel_width, 1))
        dilated = cv2.dilate(mask, merge_kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        words = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 5 or h < 5:
                continue
            words.append({'x': x, 'y': y, 'w': w, 'h': h})
        return words

    def analyze_block_for_fractions(self, block_image, frac_height_ratio=None,
                                    min_text_len=2, debug_words=False, debug_image_path=None):
        if frac_height_ratio is None:
            frac_height_ratio = self.frac_height_ratio
        words = self.get_merged_word_boxes(block_image)
        if not words:
            return block_image, [], []
        heights = [wd['h'] for wd in words]
        median_h = np.median(heights)
        if median_h < 5:
            return block_image, [], []
        high_words = [wd for wd in words if wd['h'] >= median_h * frac_height_ratio]
        if debug_words and debug_image_path:
            debug_img = block_image.copy()
            for wd in words:
                color = (0, 255, 0) if wd['h'] < median_h * frac_height_ratio else (0, 0, 255)
                cv2.rectangle(debug_img, (wd['x'], wd['y']),
                              (wd['x']+wd['w'], wd['y']+wd['h']), color, 1)
                cv2.putText(debug_img, f"{wd['h']}", (wd['x'], wd['y']-2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            cv2.imwrite(debug_image_path, debug_img)
            print(f"[DEBUG] Слова блока сохранены: {debug_image_path}")
        fraction_texts = []
        high_word_boxes = []
        if high_words:
            cleaned_img = block_image.copy()
            for wd in high_words:
                x, y, w, h = wd['x'], wd['y'], wd['w'], wd['h']
                x1 = max(0, x - 2)
                y1 = max(0, y - 2)
                x2 = min(block_image.shape[1], x + w + 2)
                y2 = min(block_image.shape[0], y + h + 2)
                word_roi = block_image[y1:y2, x1:x2]
                line_y = self._find_fraction_line(word_roi)
                if line_y is None:
                    # линии-разделителя нет — это не дробь (например, высокий логотип)
                    continue
                top_part = word_roi[0:line_y, :]
                bot_part = word_roi[line_y:, :]
                num_text = pytesseract.image_to_string(top_part, lang=self.lang, config='--psm 7').strip()
                den_text = pytesseract.image_to_string(bot_part, lang=self.lang, config='--psm 7').strip()
                num_clean = re.sub(r'[^\w.,\-]', '', num_text)
                den_clean = re.sub(r'[^\w.,\-]', '', den_text)
                if not num_clean or not den_clean:
                    continue
                # <<< ГЛАВНЫЙ ФИКС >>>
                # Если это не дробь, а длинный текст (обозначение стали), оставляем
                # high_word на месте — пусть image_to_string прочитает его как обычный
                # текст блока в правильном порядке. НЕ вырезаем, НЕ приклеиваем как "num/den".
                if not self._looks_like_real_fraction(num_clean, den_clean):
                    continue
                fraction_texts.append(f"{num_clean}/{den_clean}")
                cleaned_img[y1:y2, x1:x2] = (255, 255, 255)
                high_word_boxes.append((wd['x'], wd['y'], wd['w'], wd['h']))
            return cleaned_img, fraction_texts, high_word_boxes
        return block_image, [], []

    def _extract_ordered_text(self, block_image):
        if block_image.size == 0:
            return ""
        # 1. Увеличиваем блок в 2 раза (спасает буквы и мелкие дефисы)
        h, w = block_image.shape[:2]
        if h < 400:
            block_image = cv2.resize(block_image, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        # 2. Используем PSM 6 (сплошной блок текста)
        config = r'--psm 6 -c preserve_interword_spaces=1'
        text = pytesseract.image_to_string(block_image, lang=self.lang, config=config).strip()
        # 3. Если PSM 6 вдруг прочитал мало текста, пробуем PSM 4 (колонка)
        if len(text) < 50:
            config4 = r'--psm 4 -c preserve_interword_spaces=1'
            text4 = pytesseract.image_to_string(block_image, lang=self.lang, config=config4).strip()
            if len(text4) > len(text):
                text = text4
        return text

    def _is_stamp_roi(self, roi):
        """Проверка: блок целиком — это штамп/подпись?

        Раньше блок отбрасывался, если в нём встретилось хотя бы одно
        «штамповое» слово. Из-за этого терялись блоки, которые захватывают
        и требования, и основную надпись. Теперь блок считается штампом,
        только если таких строк большинство — отдельные служебные строки
        отсеиваются позже, в _filter_garbage_lines.
        """
        try:
            text = pytesseract.image_to_string(roi, lang=self.lang, config='--psm 6')
        except Exception:
            return False
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            return False
        stamp_lines = sum(1 for line in lines if self._is_stamp_block(line))
        if not stamp_lines:
            return False
        # Короткий блок (основная надпись, ЭЦП) — это штамп целиком.
        # Большой блок, где штамповых строк мало, оставляем: требования
        # внутри него нужны, а служебные строки отсеются построчно.
        return len(lines) <= 3 or stamp_lines >= max(2, int(len(lines) * 0.6))

    def detect_text_blocks(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        binary = self.preprocess_image(img_rgb)
        data = pytesseract.image_to_data(img_rgb, lang=self.lang, output_type=Output.DICT,
                                         config='--psm 11')
        mask = np.zeros_like(binary)
        for i in range(len(data["level"])):
            if data["text"][i].strip():
                x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                mask[y:y+h, x:x+w] = 255
        kw, kh, di = self._resolve_kernel_params(image)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        dilated = cv2.dilate(mask, kernel, iterations=di)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        min_area = image.shape[0] * image.shape[1] * self.min_area_ratio
        logger.debug(f"min_area = {min_area:.0f} (изображение {image.shape[1]}x{image.shape[0]})")
        text_blocks = []
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            if area < min_area:
                logger.debug(f"  Блок #{idx} ({w}x{h}) отброшен: площадь {area:.0f} < {min_area:.0f}")
                continue
            # Рамка/полоса по краю листа: OCR такого блока даёт дубли текста
            # (он «накрывает» соседние блоки и повторяет их содержимое обрезками).
            # Отбрасываем только вытянутые полосы — обычный блок текста,
            # занимающий почти весь лист, трогать нельзя.
            img_h, img_w = image.shape[:2]
            spans_page = w > img_w * 0.9 or h > img_h * 0.9
            if spans_page and min(w, h) < 0.5 * min(img_w, img_h):
                if self.debug:
                    print(f"  Блок #{idx} ({w}x{h}) отброшен как рамка/полоса листа")
                continue
            roi = image[y:y+h, x:x+w]
            if self.use_advanced and self.is_likely_drawing(roi, block_info=f"#{idx} ({w}x{h})"):
                continue
            if self._is_stamp_roi(roi):
                if self.debug:
                    print(f"  Блок #{idx} отброшен как ЭЦП/штамп")
                continue
            text_blocks.append({
                "bbox": (x, y, w, h),
                "area": area,
                "width": w,
                "height": h,
                "aspect_ratio": w / h if h > 0 else 1,
            })
        if self.debug:
            print(f"Найдено {len(text_blocks)} текстовых блоков из {len(contours)} контуров")
        return text_blocks

    @staticmethod
    def _is_sheet_container(block, page_area):
        """Блок-«контейнер»: покрывает почти весь лист.

        После дилатации требования, основная надпись и ЭЦП иногда склеиваются
        в один блок на весь лист. Сам по себе он не бесполезен (иногда только
        в нём и есть текст), но он не должен «съедать» компактные блоки.
        """
        if not page_area:
            return False
        return block['width'] * block['height'] >= 0.6 * page_area

    def _drop_redundant_containers(self, block_results, page_area):
        """Убирает контейнеры на весь лист, если внутри есть компактный блок с пунктами.

        Такой компактный блок — это и есть технические требования, и строки в
        нём распознаются точнее (в частности, строка с «дробью» в обозначении
        материала). Если компактного блока с пунктами нет, контейнер остаётся:
        иногда требования есть только в нём.
        """
        if not block_results or not page_area:
            return block_results

        def bbox_inside(inner, outer):
            ix, iy, iw, ih = inner
            ox, oy, ow, oh = outer
            return (ix >= ox - 5 and iy >= oy - 5
                    and ix + iw <= ox + ow + 5 and iy + ih <= oy + oh + 5)

        def is_container(bbox):
            return bbox[2] * bbox[3] >= 0.6 * page_area

        compact_with_items = [b for b in block_results
                              if not is_container(b[0]) and b[2] >= 2]
        if not compact_with_items:
            return block_results
        return [b for b in block_results
                if not is_container(b[0])
                or not any(bbox_inside(compact[0], b[0]) for compact in compact_with_items)]

    def _merge_adjacent_boxes(self, blocks):
        if not blocks:
            return []
        sorted_blocks = sorted(blocks, key=lambda b: b['bbox'][1])
        merged = []
        # === ДОБАВЛЕНО 2: горизонтальный порог от ширины ядра, а не 1000 px ===
        # 1000 px при 300 dpi = 84 мм — склеивало две колонки ТТ в один блок,
        # из-за чего строки соседних колонок читались вперемешку.
        gap_limit_x = 3 * self.kernel_width
        # === КОНЕЦ ДОБАВЛЕНИЯ 2 ===
        for block in sorted_blocks:
            x, y, w, h = block['bbox']
            merged_into_existing = False
            for i, existing in enumerate(merged):
                ex_x, ex_y, ex_w, ex_h = existing['bbox']
                # Вычисляем расстояние между краями
                gap_x = max(0, max(x, ex_x) - min(x + w, ex_x + ex_w))
                gap_y = max(0, max(y, ex_y) - min(y + h, ex_y + ex_h))
                # Если блоки находятся рядом (ближе 200 px по Y и ближе gap_limit_x по X)
                if gap_y < 200 and gap_x < gap_limit_x:
                    # Не склеиваем, если один из блоков — это огромный чертёж
                    if max(w, h) > 2000 or max(ex_w, ex_h) > 2000:
                        continue
                    new_x = min(x, ex_x)
                    new_y = min(y, ex_y)
                    new_w = max(x + w, ex_x + ex_w) - new_x
                    new_h = max(y + h, ex_y + ex_h) - new_y
                    merged[i]['bbox'] = (new_x, new_y, new_w, new_h)
                    merged[i]['width'] = new_w
                    merged[i]['height'] = new_h
                    merged_into_existing = True
                    break
            if not merged_into_existing:
                merged.append(block)
        return merged

    def sort_blocks_by_columns(self, text_blocks, x_tolerance=None):
        """
        Сортирует блоки в порядке чтения по правилу:
          1. Сначала по X по УБЫВАНИЮ (справа налево).
          2. Блоки с близкими X объединяются в одну «колонку» (x_tolerance).
          3. Внутри колонки — по Y по ВОЗРАСТАНИЮ (сверху вниз).
        """
        if not text_blocks:
            return []
        if x_tolerance is None:
            x_tolerance = 100
        # Шаг 1: сортируем по X по убыванию (справа налево)
        sorted_by_x = sorted(text_blocks, key=lambda b: b['bbox'][0], reverse=True)
        # Шаг 2: группируем в колонки по X (сравниваем с первым блоком колонки)
        columns = []
        current_column = [sorted_by_x[0]]
        for block in sorted_by_x[1:]:
            column_x = current_column[0]['bbox'][0]
            if abs(block['bbox'][0] - column_x) <= x_tolerance:
                current_column.append(block)
            else:
                # Внутри колонки сортируем по Y по возрастанию
                current_column.sort(key=lambda b: b['bbox'][1])
                columns.append(current_column)
                current_column = [block]
        current_column.sort(key=lambda b: b['bbox'][1])
        columns.append(current_column)
        # Шаг 3: разворачиваем колонки в плоский список
        result = []
        for col in columns:
            result.extend(col)
        return result

    def find_main_blocks_by_width(self, text_blocks, width_tolerance=None):
        """Оставлен для обратной совместимости. В основном потоке не используется."""
        if not text_blocks:
            return [], None
        if width_tolerance is None:
            width_tolerance = self.width_tolerance
        widths = [b['width'] for b in text_blocks]
        median_width = float(np.median(widths))
        min_width = median_width * (1 - width_tolerance)
        matching_blocks = [b for b in text_blocks if b['width'] >= min_width]
        if self.debug:
            print(f"Медианная ширина блоков: {median_width:.0f}, мин. ширина: {min_width:.0f}")
            for i, b in enumerate(text_blocks):
                status = "✓" if b['width'] >= min_width else "✗"
                print(f"  Блок {i}: {b['width']}x{b['height']} {status}")
            print(f"Основных блоков: {len(matching_blocks)} из {len(text_blocks)}")
        return matching_blocks, None

    def _count_max_words_per_row(self, image, bbox, conf_threshold=40):
        x, y, w, h = bbox
        roi = image[y:y+h, x:x+w]
        if roi.size == 0:
            return 0, 0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        try:
            data = pytesseract.image_to_data(
                gray, lang=self.lang, output_type=Output.DICT, config='--psm 6'
            )
        except Exception:
            return 0, 0
        rows = {}
        for i in range(len(data['text'])):
            text = data['text'][i].strip()
            if not text:
                continue
            try:
                conf = int(float(data['conf'][i]))
            except (ValueError, TypeError):
                continue
            if conf < conf_threshold:
                continue
            key = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
            rows.setdefault(key, []).append(text)
        if not rows:
            return 0, 0
        max_words = 0
        max_word_len = 0
        for tokens in rows.values():
            max_words = max(max_words, len(tokens))
            for tok in tokens:
                letters = re.findall(r'[А-Яа-яЁёA-Za-z]', tok)
                max_word_len = max(max_word_len, len(letters))
        return max_words, max_word_len

    def filter_noise_blocks(self, image, blocks,
                            min_words_per_row=2,
                            min_width_ratio=0.15,
                            min_word_len=4,
                            debug=False):
        if not blocks:
            return blocks
        max_width = max(b['width'] for b in blocks)
        width_threshold = max_width * min_width_ratio
        if debug:
            print(f"[filter_noise] max_width={max_width}, "
                  f"width_threshold={width_threshold:.0f}, "
                  f"min_words_per_row={min_words_per_row}, "
                  f"min_word_len={min_word_len}")
        result = []
        for b in blocks:
            n_words, max_word_len = self._count_max_words_per_row(image, b['bbox'])
            wide_enough = b['width'] >= width_threshold
            long_word_present = max_word_len >= min_word_len
            many_words = n_words >= min_words_per_row and long_word_present
            if wide_enough or many_words:
                result.append(b)
            elif debug:
                print(f"  Блок {b['bbox']} отброшен: "
                      f"слов/ряд={n_words}, longest={max_word_len}, "
                      f"ширина={b['width']} (порог {width_threshold:.0f})")
        if debug:
            print(f"[filter_noise] оставлено {len(result)} из {len(blocks)}")
        return result

    def _remove_horizontal_lines(self, img):
        """Удаляет длинные горизонтальные линии (рамки, дроби), чтобы они не мешали OCR."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Инвертируем цвета: текст и линии станут белыми, фон черным
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Ядро для поиска горизонтальных линий (шириной в 1/5 от ширины блока)
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, img.shape[1] // 5), 1))
        lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
        # Вычитаем линии из оригинального изображения
        clean_thresh = cv2.subtract(thresh, lines)
        # Возвращаем нормальные цвета (черный текст на белом фоне)
        result = cv2.bitwise_not(clean_thresh)
        return result
    def _ocr(self, img, psm=6):
        """ЕДИНСТВЕННАЯ точка вызова Tesseract для текста.
        Whitelist применяется ВСЕГДА, даже если self.char_whitelist пустой."""
        if img is None or img.size == 0:
            return ""
        wl = self.char_whitelist or TESS_WL
        cfg = f'--psm {psm} {TESS_BASE} -c tessedit_char_whitelist="{wl}"'
        if self.debug:
            print(f"    [ocr] psm={psm} wl={'+' in wl and 'ЕСТЬ +' or 'без +'}")
        return pytesseract.image_to_string(img, lang=self.lang, config=cfg).strip()
    # ===== УСТОЙЧИВОЕ РАСПОЗНАВАНИЕ СТРОКИ =================================
    # Tesseract чувствителен к предобработке: на одном и том же фрагменте
    # разные бинаризации дают разные ошибки в цифрах («3...5-Пр3» против
    # «4...5-Пр5»). Поэтому строка распознаётся в трёх вариантах, а итог
    # собирается голосованием по токенам.
    # ======================================================================
    @staticmethod
    def _vote_texts(texts):
        """Выбирает итоговый вариант распознавания по голосам вариантов.

        Если во всех вариантах одинаковое число токенов — берётся
        по-токенное большинство (гасит случайные ошибки в цифрах),
        иначе выбирается вариант с максимумом «осмысленных» символов.
        """
        token_lists = [t.split() for t in texts]
        if len({len(t) for t in token_lists}) == 1 and token_lists[0]:
            result = []
            for i in range(len(token_lists[0])):
                counter = Counter(t[i] for t in token_lists)
                best = max(counter.values())
                for tokens in token_lists:
                    if counter[tokens[i]] == best:
                        result.append(tokens[i])
                        break
            return " ".join(result)

        def score(text):
            value = 2 * len(re.findall(r"[А-Яа-яЁё]{3,}", text))
            value += len(re.findall(r"\d", text))
            value -= 4 * len(re.findall(r"[|\[\]{}<>\\^~=_!]", text))
            return value

        return max(texts, key=score)

    def _ocr_region_voted(self, block_image, y0, y1, x0, x1):
        """OCR области: три варианта предобработки + голосование."""
        h, w = block_image.shape[:2]
        pad = 4
        roi = block_image[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
        if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
            return ""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adap1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 31, 10)
        adap2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 51, 20)
        prepared = [
            cv2.resize(otsu, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC),
            cv2.resize(adap1, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_LANCZOS4),
            cv2.resize(adap2, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_LANCZOS4),
        ]
        texts = [t for t in (self._ocr(img, psm=7) for img in prepared) if t]
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]
        return self._vote_texts(texts)

    @staticmethod
    def _text_quality(text):
        """Оценка «осмысленности» распознанного текста.

        Используется, чтобы выбрать лучший результат из нескольких стратегий:
        больше слов и цифр — лучше, «мусорные» символы (|, ==, <> и т.п.) — хуже.
        """
        if not text:
            return -1000
        words = len(re.findall(r"[А-Яа-яЁёA-Za-z]{3,}", text))
        digits = len(re.findall(r"\d", text))
        junk = len(re.findall(r"[|\[\]{}<>\\^~=!$]", text))
        return 2 * words + digits - 6 * junk

    def _ocr_region_gray(self, block_image, y0, y1, x0, x1):
        """OCR области без бинаризации и без whitelist — как в ocr_processor.

        Мелкий «узкий» шрифт на чертежах иногда читается лучше без пороговой
        обработки: Otsu на тонких штрихах сливает соседние символы, а
        whitelist отбрасывает нужные знаки. Так распознаётся, например,
        материал «Лист Б-О-ПН-8 ГОСТ 19905-2015/08Х18Н10Т-М4б ГОСТ 7350-77».
        """
        h, w = block_image.shape[:2]
        pad = 4
        roi = block_image[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
        if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
            return ""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        upscaled = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        return pytesseract.image_to_string(upscaled, lang=self.lang, config='--psm 7').strip()

    def _count_valid_codes(self, text):
        """Сколько в тексте корректно записанных обозначений ГОСТ/ОСТ/ТУ.

        «ГОСТ 19905-2015» — корректно, «ГОСТ 199054-2015» — нет: в номере
        лишняя цифра, значит вариант распознавания испорчен.
        """
        count = 0
        for match in re.finditer(r'(?:ГОСТ|ОСТ|ТУ)\s+([0-9.]{2,10})-([0-9]{2,4})', text):
            if 4 <= len(match.group(1)) <= 5:
                count += 1
        return count

    def _ocr_region_best(self, block_image, y0, y1, x0, x1):
        """Лучший из двух способов распознавания области: с бинаризацией и без."""
        voted = self._ocr_region_voted(block_image, y0, y1, x0, x1)
        gray = self._ocr_region_gray(block_image, y0, y1, x0, x1)
        if not gray:
            return voted
        if not voted:
            return gray
        # Приоритет варианту с более корректными обозначениями стандартов:
        # на мелком шрифте бинаризация иногда склеивает лишнюю цифру в номере.
        gray_codes = self._count_valid_codes(gray)
        voted_codes = self._count_valid_codes(voted)
        if gray_codes != voted_codes:
            return gray if gray_codes > voted_codes else voted
        # Стандарты распознаны одинаково — берём grayscale: он меньше
        # «склеивает» соседние символы, но только если в нём нет мусора.
        if not re.search(r'[|\[\]{}<>\\^~=!$]', gray):
            return gray
        if self._text_quality(gray) > self._text_quality(voted):
            return gray
        return voted

    @staticmethod
    def _looks_like_fraction(left_txt, num_txt, den_txt, line_width, block_width):
        """Похоже ли, что найденная линия — дробная черта, а не рамка чертежа.

        «Дробь» здесь — не только числа: материал записывают как
        «Лист Б-О-ПН-8 ГОСТ 19905-2015/08Х18Н10Т-М4б ГОСТ 7350-77».
        Поэтому требуем лишь непустые зоны разумной длины; линию, растянутую
        почти на весь блок (рамка листа), отбрасываем.
        """
        if not left_txt or not num_txt or not den_txt:
            return False
        if line_width > 0.9 * block_width:
            return False

        def plausible(text):
            return len(text) <= 60 and len(text.split()) <= 8

        return len(left_txt) <= 60 and plausible(num_txt) and plausible(den_txt)

    def _extract_with_complex_layout(self, block_image):
        """Ищет дробную черту и режет блок на зоны: подпись / числитель / знаменатель."""
        gray = cv2.cvtColor(block_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        lines_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(lines_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        lx, ly, lw, lh = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if lw < 50 or lx < 20:
            return None
        return self._split_block_by_line(block_image, lx, ly, lw, lh)

    def _split_block_by_line(self, block_image, lx, ly, lw, lh):
        """Режет блок по найденной линии и распознаёт зоны по отдельности."""
        h, w = block_image.shape[:2]
        # Берем полосу высотой +-40 пикселей от линии, чтобы не захватить чертеж сверху
        left_y0, left_y1 = max(0, ly - 40), min(h, ly + 40)
        num_y0, num_y1 = max(0, ly - 60), max(0, ly - 2)
        den_y0, den_y1 = min(h, ly + lh + 1), min(h, ly + lh + 60)
        # Нижняя часть начинается сразу под знаменателем
        bottom_start = min(h, ly + lh + 60)

        # Подпись/числитель/знаменатель пробуем двумя способами: с бинаризацией
        # (и голосованием вариантов) и без неё — выбираем более осмысленный.
        left_txt = self._ocr_region_best(block_image, left_y0, left_y1, 0, lx)
        num_txt = self._ocr_region_best(block_image, num_y0, num_y1, lx, w)
        den_txt = self._ocr_region_best(block_image, den_y0, den_y1, lx, w)
        if not self._looks_like_fraction(left_txt, num_txt, den_txt, lw, w):
            return None

        bottom_txt = ""
        bottom_part = block_image[bottom_start:h, 0:]
        if bottom_part.size:
            gray_bottom = cv2.cvtColor(bottom_part, cv2.COLOR_BGR2GRAY)
            _, thresh_bottom = cv2.threshold(gray_bottom, 0, 255,
                                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bottom_up = cv2.resize(thresh_bottom, None, fx=2.5, fy=2.5,
                                   interpolation=cv2.INTER_CUBIC)
            bottom_txt = self._ocr(bottom_up, psm=6)

        num_txt = re.sub(r'\s+', ' ', num_txt).strip()
        den_txt = re.sub(r'\s+', ' ', den_txt).strip()
        # Висячая пунктуация на стыке зон: «Лист,» + «Б-О-ПН-8…»
        left_txt = left_txt.strip().rstrip(',;:')
        num_txt = num_txt.strip(' ,;:')
        den_txt = den_txt.strip(' ,;:')
        first_line = f"{left_txt} {num_txt}/{den_txt}"
        if bottom_txt:
            return f"{first_line}\n{bottom_txt}"
        return first_line

    # ===== УТОЧНЕНИЕ ЧИСЛОВЫХ ТОКЕНОВ =====================================
    # Общий проход (psm 4/6) путает 3 с 5: «шрифтом 3-Пр3» читается как
    # «5-Пр5», «ГОСТ 30893.1» — «50894.1». На кропе ОДНОГО слова (psm 8)
    # те же цифры читаются верно, но не всегда: на настоящем «5...5-Пр5»
    # psm 8 даёт «3...5-Пр3». Поэтому заменяем токен только тогда, когда
    # psm 6 (общий проход) и psm 8 (одиночное слово) согласны по цифрам.
    _REFINE_MAX_HEIGHT = 3400    # блоки требований (не штамп/лист целиком)
    _REFINE_DEEP_HEIGHT = 1200    # до этой высоты — полное уточнение
    _REFINE_MAX_TOKENS = 40      # ограничение по времени распознавания
    # Номер стандарта: «19903-2015», «7550-77», «30893.2-2002», «2.105-95»,
    # а также многогрупповые «29-02-889-93» (ТУ).
    _STANDARD_NUMBER_RE = re.compile(
        r'(?:\d{1,5}\.\d{1,3}|\d{3,5})-\d{2,4}'      # 19903-2015, 2.105-95
        r'|\d{1,5}(?:-\d{1,5}){2,3}-\d{2,4}')         # 29-02-889-93 (ТУ)
    # Обозначение шрифта «3-Пр3» / «4...5-Пр3»: по корпусу (170 вхождений)
    # после «Пр» всегда стоит 3, варианта «-Пр5» не встречается ни разу.
    _TYPEFONT_SUFFIX_RE = re.compile(r'(-Пр)(\d)')
    _REFINE_MIN_RATIO = 0.6      # сходство строки текста и строки psm 6

    @staticmethod
    def _digits_of(text):
        return ''.join(ch for ch in (text or '') if ch.isdigit())

    @staticmethod
    def _letters_of(text):
        return ''.join(ch.lower() for ch in (text or '') if ch.isalpha())

    @staticmethod
    def _junk_count(text):
        return len(re.findall(r'[|\[\]{}<>\\^~=!$]', text or ''))

    @classmethod
    def _is_numberish(cls, core):
        """Токен стоит перечитывать: в нём цифры или маркировка «3-Пр3»."""
        if not core or len(core) > 26:
            return False
        if sum(ch.isdigit() for ch in core) >= 2:
            return True
        return bool(re.search(r'^\d-?Пр\d', core))

    @staticmethod
    def _is_subsequence(needle, haystack):
        """Все символы needle идут в haystack в том же порядке."""
        it = iter(haystack)
        return all(ch in it for ch in needle)

    @staticmethod
    def _is_known_code(token):
        """Токен — номер стандарта из эталонного списка."""
        core = (token or '').strip('.,;:()')
        if not core:
            return False
        table = _seed_codes()
        if core in table['full']:
            return True
        # Многогрупповые ТУ («29-02-889-93») сверяем только целиком: иначе
        # _STANDARD_CODE_RE выделит «29-02», и известным станет любой номер
        # с тем же началом.
        if _FULL_CODE_RE.fullmatch(core) and core.count('-') >= 3:
            return False
        match = _STANDARD_CODE_RE.search(f'ГОСТ {core}')
        if not match:
            return False
        return (match.group('num'), match.group('year')) in table['candidates']

    def _accept_refined(self, candidate, candidate_digits, data_digits,
                        data_word='', current=''):
        """Стоит ли заменять токен результатом одиночного перечитывания.

        Принимаем только подтверждённые случаи: цифры совпали; data потерял
        одну цифру, подменив её мусором («$-Пр3» → «3-Пр3»); либо исправлена
        ровно одна цифра и результат — известный номер стандарта, а исходный
        токен таким номером не был.
        Иначе на настоящем «5...5-Пр5» psm 8 даёт «3...5-Пр3» и портит текст,
        а «29-02-889-93» (в справочнике есть и -93, и -94) — «29-02-889-94».
        """
        if not candidate_digits or not data_digits:
            return False
        if candidate_digits == data_digits:
            return True
        if (len(candidate_digits) == len(data_digits) + 1
                and self._is_subsequence(data_digits, candidate_digits)):
            return True
        if (len(candidate_digits) == len(data_digits)
                and sum(1 for a, b in zip(candidate_digits, data_digits) if a != b) == 1
                and self._is_known_code(candidate)
                and not self._is_known_code(data_word)
                and not (current and self._is_known_code(current))):
            return True
        return False

    def _refine_word(self, gray, x, y, w, h):
        """Перечитывает слово как одиночный токен с двумя отступами.

        Возвращает только согласованный результат: если отступы 6 и 10 px
        дали одинаковый цифровой скелет, слово подтверждено двумя проходами.
        """
        limit_h, limit_w = gray.shape[:2]
        variants = []
        for pad in (6, 10):
            y1, y2 = max(0, y - pad), min(limit_h, y + h + pad)
            x1, x2 = max(0, x - pad), min(limit_w, x + w + pad)
            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            text = pytesseract.image_to_string(
                roi, lang=self.lang, config='--psm 8').strip()
            if text:
                variants.append(text)
        if not variants:
            return ''
        # Возвращаем самый «чистый» вариант; принимать ли его — решают
        # _accept_refined и правило обозначения шрифта ниже.
        best = min(variants, key=self._junk_count)
        return best if self._junk_count(best) == 0 else ''

    @classmethod
    def _fix_typefont_suffix(cls, text, candidate):
        """Правит тип шрифта: «6-Пр5» → «6-Пр3» (высота не трогается).

        В корпусе все обозначения — «-Пр3» (170 вхождений, «-Пр5» нет ни
        одного), поэтому суффикс приводится к 3, но только если одиночное
        чтение того же кропа тоже дало «-Пр3». Высота шрифта при этом не
        меняется: «4...5-Пр5» → «4...5-Пр3».
        """
        if not text or not candidate or '-Пр' not in text:
            return text
        if not re.search(r'-Пр3(?!\d)', candidate):
            return text
        return cls._TYPEFONT_SUFFIX_RE.sub(lambda m: f'{m.group(1)}3', text)

    # --- Голосование по одиночным чтениям для «троек» ---------------------
    # Ошибки 3↔4/5 видны на смешанных токенах («Ст5пс1-3ГП», «4...5-Пр5»,
    # «26.0З.2024»). Одиночное чтение тоже ошибается, поэтому голосуем по
    # шести независимым: rus_gost и eng (цифровой whitelist) при трёх
    # отступах. Голосование дорогое (6 вызовов на токен), поэтому берём не
    # более 8 подозрительных токенов на страницу — время растёт на ~2-3 с.
    _SUSPECT_MAX_TOKENS = 8
    _SUSPECT_MIN_VOTES = 3
    _SUSPECT_DIGITS = frozenset('345')
    # Одиночные чтения для голосования: отступ × модель. Порядок важен —
    # первый rus и первый eng дают ранний выход, если оба подтвердили токен.
    _VOTE_READS = (
        (10, 'rus', '--psm 8'),
        (10, 'eng', '--psm 8 -c tessedit_char_whitelist=0123456789.,-'),
        (12, 'rus', '--psm 8'),
        (12, 'eng', '--psm 8 -c tessedit_char_whitelist=0123456789.,-'),
    )

    def _is_suspect_token(self, core):
        if not core or len(core) > 16:
            return False
        digits = self._digits_of(core)
        if not digits or not self._SUSPECT_DIGITS & set(digits):
            return False
        if self._STANDARD_NUMBER_RE.fullmatch(core):
            return False                      # номера чинит _page_number_fixes
        if '-Пр' in core or re.search(r'\d{2}[.\-]\d{2}[.\-]\d{2,4}', core):
            return True
        letters = sum(ch.isalpha() for ch in core)
        ratio = len(digits) / len(core)
        return bool(letters) and 0.2 <= ratio <= 0.85

    @staticmethod
    def _suspect_priority(core):
        """Порядок обработки: сначала шрифт, потом даты, потом остальное."""
        if '-Пр' in core:
            return 0
        if re.search(r'\d{2}[.\-]\d{2}[.\-]\d{2,4}', core):
            return 1
        return 2

    def _read_token(self, gray, item, pad, lang, config):
        limit_h, limit_w = gray.shape[:2]
        y1 = max(0, item['y'] - pad)
        y2 = min(limit_h, item['y'] + item['h'] + pad)
        x1 = max(0, item['x'] - pad)
        x2 = min(limit_w, item['x'] + item['w'] + pad)
        roi = gray[y1:y2, x1:x2]
        if roi.size == 0:
            return ''
        try:
            return pytesseract.image_to_string(
                roi, lang=lang, config=config).strip()
        except Exception:
            return ''

    def _vote_token(self, gray, item):
        """Шесть чтений токена; возвращает уверенный вариант или пустую строку."""
        # Четыре чтения (два отступа × две модели) при пороге 3 из 4 дают
        # тот же результат, что шесть, но заметно быстрее на больших листах.
        variants = []
        for pad in (10, 12):
            rus = self._read_token(gray, item, pad, self.lang, '--psm 8')
            if rus:
                variants.append(('rus', rus))
            eng = self._read_token(
                gray, item, pad, 'eng',
                '--psm 8 -c tessedit_char_whitelist=0123456789.,-')
            if eng:
                variants.append(('eng', eng))
        if not variants:
            return ''
        votes = Counter(self._digits_of(text) for _lang, text in variants
                        if self._digits_of(text))
        if not votes:
            return ''
        ranked = votes.most_common(2)
        best_skeleton, best_votes = ranked[0]
        second_votes = ranked[1][1] if len(ranked) > 1 else 0
        if best_votes < self._SUSPECT_MIN_VOTES or best_votes <= second_votes:
            return ''
        same = [text for lang, text in variants
                if lang == 'rus' and self._digits_of(text) == best_skeleton]
        if not same:
            same = [text for _lang, text in variants
                    if self._digits_of(text) == best_skeleton]
        same = [text for text in same if self._junk_count(text) == 0]
        if not same:
            return ''
        return min(same, key=len)

    def _page_words(self, image):
        """Один проход image_to_data по странице для всех точечных правок."""
        if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
            return None, None
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            data = pytesseract.image_to_data(
                gray, lang=self.lang, output_type=Output.DICT, config='--psm 6')
        except Exception:
            return None, None
        return gray, data

    def _page_token_fixes(self, gray, data):
        """Исправления подозрительных токенов по всей странице.

        Возвращает {прочитанный_токен: исправленный}. Обрабатывается не более
        `_SUSPECT_MAX_TOKENS` слов, чтобы не росло время обработки.
        """
        if gray is None or data is None:
            return {}
        suspects = []
        for index in range(len(data['text'])):
            word = data['text'][index].strip()
            core = word.strip('.,;:()')
            if not self._is_suspect_token(core):
                continue
            w, h = data['width'][index], data['height'][index]
            if w < 12 or h < 12:
                continue
            suspects.append({
                'text': word,
                'x': data['left'][index],
                'y': data['top'][index],
                'w': w,
                'h': h,
            })
        suspects.sort(key=lambda item: self._suspect_priority(
            item['text'].strip('.,;:()')))
        fixes = {}
        for item in suspects[:self._SUSPECT_MAX_TOKENS]:
            core = item['text'].strip('.,;:()')
            candidate = self._vote_token(gray, item)
            candidate = candidate.strip('.,;:()')
            if candidate and candidate != core:
                fixes[core] = candidate
        return fixes

    def _apply_token_fixes(self, text, fixes):
        """Подставляет исправленные токены (точно или по буквенному скелету)."""
        if not text or not fixes:
            return text
        for wrong, right in fixes.items():
            if wrong in text:
                text = text.replace(wrong, right)
                continue
            skeleton = self._letters_of(wrong)
            if not skeleton:
                continue
            # Слово может стоять внутри составного токена («…2006/Ст5пс1-3ГП»),
            # поэтому делим не только по пробелам, но и по слэшу.
            for found in re.split(r'[\s/]+', text):
                core = found.strip('.,;:()')
                if core == wrong or self._junk_count(core) > 0:
                    continue
                if abs(len(core) - len(wrong)) > 2:
                    continue
                ratio = difflib.SequenceMatcher(
                    None, skeleton, self._letters_of(core)).ratio()
                if ratio >= 0.75:
                    text = text.replace(core, right, 1)
                    break
        return text

    def _needs_vote(self, core):
        """Токен стоит перечитывать: в нём есть 3/4/5 и он не длинный ID."""
        if not core or len(core) > 18:
            return False
        digits = self._digits_of(core)
        if not digits or not (self._SUSPECT_DIGITS & set(digits)):
            return False
        # Номера стандартов чинит словарь (fix_standard_codes): голосование
        # не должно перезаписывать уже исправленное значение.
        if fix_standard_codes('ГОСТ ' + core) != 'ГОСТ ' + core:
            return False
        letters = sum(ch.isalpha() for ch in core)
        if letters and not (0.2 <= len(digits) / len(core) <= 0.85):
            return False
        return True

    def _vote_with_context(self, gray, item, data_word, current=''):
        """Голосование: data-слово плюс четыре одиночных чтения.

        `current` — цифры токена из текста блока. Если цифры подтвердили две
        разные модели (rus-семейство и eng с цифровым whitelist), остальные
        чтения ничего не изменят и не выполняются. Одной модели мало: psm 6 и
        `rus` ошибаются одинаково («0,5» вместо «0,3»), а `eng` даёт верное
        значение.
        """
        votes = Counter()
        agree_models = set()
        if data_word:
            data_digits = self._digits_of(data_word)
            votes[data_digits] += 1
            if current and data_digits == current:
                agree_models.add('rus')      # data идёт на модели self.lang
        for pad, model, config in self._VOTE_READS:
            lang = self.lang if model == 'rus' else model
            text = self._read_token(gray, item, pad, lang, config)
            if not text:
                continue
            digits = self._digits_of(text)
            if digits:
                votes[digits] += 1
            if current and digits == current:
                agree_models.add('rus' if model == 'rus' else 'eng')
                # Совпали две разные модели — перечитать больше нечего.
                if len(agree_models) == 2:
                    return ''
        if not votes:
            return ''
        ranked = votes.most_common(2)
        best_skeleton, best_votes = ranked[0]
        second_votes = ranked[1][1] if len(ranked) > 1 else 0
        if best_votes < self._SUSPECT_MIN_VOTES or best_votes <= second_votes:
            return ''
        return best_skeleton

    @staticmethod
    def _replace_digits(token, new_digits):
        """Меняет цифры токена, сохраняя буквы и пунктуацию («5Р.9654» → «5Р.9634»)."""
        if not token or not new_digits:
            return token
        current = ''.join(ch for ch in token if ch.isdigit())
        if len(current) != len(new_digits):
            return token
        out = []
        index = 0
        for ch in token:
            if ch.isdigit():
                out.append(new_digits[index])
                index += 1
            else:
                out.append(ch)
        return ''.join(out)

    def _page_number_fixes(self, image, gray=None, data=None):
        """Исправления номеров стандартов по всей странице.

        Строка материала в блоке часто склеена, поэтому `image_to_data` по
        блоку номер не находит. По странице же целые номера находятся, и для
        них можно перечитать кроп одиночным словом. Замена принимается только
        при согласии двух голосов (rus_gost и eng) против общего прохода.
        Возвращает {прочитанный_номер: исправленный_номер}.
        """
        if gray is None or data is None:
            gray, data = self._page_words(image)
            if gray is None or data is None:
                return {}
        limit_h, limit_w = gray.shape[:2]
        fixes = {}
        checked = 0
        for index in range(len(data['text'])):
            word = data['text'][index].strip('.,;:()')
            if checked >= 20 or not self._STANDARD_NUMBER_RE.fullmatch(word):
                continue
            if word in fixes:
                continue
            checked += 1
            x, y = data['left'][index], data['top'][index]
            w, h = data['width'][index], data['height'][index]
            if w < 10 or h < 10:
                continue
            pad = 8
            roi = gray[max(0, y - pad):min(limit_h, y + h + pad),
                       max(0, x - pad):min(limit_w, x + w + pad)]
            if roi.size == 0:
                continue
            try:
                rus = pytesseract.image_to_string(
                    roi, lang=self.lang, config='--psm 8').strip().strip('.,;:')
                eng = pytesseract.image_to_string(
                    roi, lang='eng',
                    config='--psm 8 -c tessedit_char_whitelist=0123456789.,-').strip().strip('.,;:')
            except Exception:
                continue
            word_digits = self._digits_of(word)
            # Голос принимается, только если он похож на номер и совпал по
            # количеству цифр (иначе это лишняя/потерянная цифра, а не 3↔5).
            votes = []
            for value in (rus, eng):
                if (value and self._STANDARD_NUMBER_RE.fullmatch(value)
                        and len(self._digits_of(value)) == len(word_digits)
                        and self._digits_of(value) != word_digits):
                    votes.append(value)
            if not votes:
                continue
            # Обычный номер (одна группа-год): нужны ДВА согласных голоса,
            # иначе eng легко выдаёт «7350-71» вместо «7350-77».
            if word.count('-') <= 1:
                if len(votes) < 2:
                    continue
                if self._digits_of(votes[0]) != self._digits_of(votes[1]):
                    continue
            else:
                # Многогрупповой номер (ТУ 29-02-889-93): rus_gost на таких
                # кропах нестабилен, доверяем eng, но только при отличии в
                # одну цифру от прочитанного.
                if sum(1 for a, b in zip(self._digits_of(votes[0]), word_digits)
                       if a != b) != 1:
                    continue
            fixes[word] = votes[0]
        return fixes

    @staticmethod
    def _apply_number_fixes(text, fixes):
        """Подстрочная замена номеров (строка материала бывает склеена)."""
        if not text or not fixes:
            return text
        for wrong, right in fixes.items():
            if wrong == right:
                continue
            if wrong in text:
                text = text.replace(wrong, right)
                continue
            # В тексте номер мог быть прочитан иначе (на одну цифру):
            # ищем ближайший номер той же длины и заменяем его.
            for found in re.findall(r'[\d.]+(?:-[\d]+)+', text):
                if (len(found) == len(wrong)
                        and sum(1 for a, b in zip(found, wrong) if a != b) == 1):
                    text = text.replace(found, right, 1)
                    break
        return text

    def _refine_numbers(self, block_image, text):
        """Уточняет числовые токены блока по одиночному перечитыванию.

        Строки текста сопоставляются со строками psm 6 по числу слов и
        буквенному скелету; номер пункта (первый токен строки) не трогается.
        """
        if not text or block_image is None or block_image.size == 0:
            return text
        height = block_image.shape[0]
        if height > self._REFINE_MAX_HEIGHT:
            return text
        # Глубокое уточнение (одиночное перечитывание слова) — только для
        # небольших блоков; на больших остаётся лишь голосование.
        deep = height <= self._REFINE_DEEP_HEIGHT
        gray = cv2.cvtColor(block_image, cv2.COLOR_BGR2GRAY)
        try:
            data = pytesseract.image_to_data(
                gray, lang=self.lang, output_type=Output.DICT, config='--psm 6')
        except Exception:
            return text
        data_lines = {}
        for index in range(len(data['text'])):
            word = data['text'][index].strip()
            if not word:
                continue
            key = (data['block_num'][index], data['par_num'][index],
                   data['line_num'][index])
            data_lines.setdefault(key, []).append({
                'text': word,
                'x': data['left'][index],
                'y': data['top'][index],
                'w': data['width'][index],
                'h': data['height'][index],
            })
        ordered = [data_lines[key] for key in sorted(data_lines)]

        budget = self._REFINE_MAX_TOKENS
        used = set()
        result = []
        for line in text.split('\n'):
            words = line.split()
            if not words:
                result.append(line)
                continue
            best_index, best_ratio = None, 0.0
            line_letters = self._letters_of(line)
            for index, data_line in enumerate(ordered):
                if index in used or len(data_line) != len(words):
                    continue
                joined = ' '.join(item['text'] for item in data_line)
                ratio = difflib.SequenceMatcher(
                    None, line_letters, self._letters_of(joined)).ratio()
                if ratio > best_ratio:
                    best_index, best_ratio = index, ratio
            if best_index is None or best_ratio < self._REFINE_MIN_RATIO:
                result.append(line)
                continue
            used.add(best_index)
            new_words = []
            for position, (word, item) in enumerate(zip(words, ordered[best_index])):
                core = word.strip('.,;:()')
                data_core = item['text'].strip('.,;:()')
                if position == 0 and re.fullmatch(r'\d{1,2}[.)*]?', core):
                    new_words.append(word)      # номер пункта не трогаем
                    continue
                # Однозначные цифры («поз. 5», «швы № 5») _is_numberish не
                # пропускает, поэтому добавляем _needs_vote: в них есть 3/4/5.
                if budget <= 0 or not (self._is_numberish(core)
                                       or self._is_numberish(data_core)
                                       or self._needs_vote(core)):
                    new_words.append(word)
                    continue
                budget -= 1
                digits_core = self._digits_of(core)
                digits_data = self._digits_of(data_core)
                # Токены с 3/4/5 голосуются: слово psm 6 плюс четыре
                # одиночных чтения (rus_gost и eng при двух отступах).
                vote_ok = (self._needs_vote(core) and '-Пр' not in core
                           and len(digits_core) == len(digits_data))
                if vote_ok:
                    voted = self._vote_with_context(
                        gray, item, data_core, digits_core)
                    voted_core = (self._replace_digits(core, voted)
                                  if voted else '')
                    if voted_core and voted_core != core:
                        new_words.append(word.replace(core, voted_core, 1))
                        continue
                # Глубокое уточнение (перечитывание слова psm 8) — только для
                # небольших блоков: на больших оно даёт лишние срабатывания
                # («ЭА-400/10Т» → «ЭА-4007/10Т», «Н11М5» → «Н1ИМ5»).
                if not deep or vote_ok or '-Пр' in core:
                    new_words.append(word)
                    continue
                candidate = self._refine_word(
                    gray, item['x'], item['y'], item['w'], item['h'])
                if candidate:
                    if self._accept_refined(
                            candidate, self._digits_of(candidate),
                            digits_data, data_core, core):
                        refined = candidate
                        # Кандидат мог сохранить путаницу 3/4/5 («-934» →
                        # «-94», а на кропе читается «-93»): переголосуем.
                        cand_core = candidate.strip('.,;:()')
                        cand_digits = self._digits_of(cand_core)
                        if (self._needs_vote(cand_core)
                                and len(cand_digits) == len(digits_data)):
                            second = self._vote_with_context(
                                gray, item, data_core, cand_digits)
                            fixed_core = (self._replace_digits(cand_core, second)
                                          if second else '')
                            if fixed_core and fixed_core != cand_core:
                                refined = candidate.replace(
                                    cand_core, fixed_core, 1)
                        new_words.append(refined)
                        continue
                    fixed = fix_standard_codes(candidate)
                    if fixed != candidate:
                        # psm 8 дал валидный номер стандарта
                        new_words.append(fixed)
                        continue
                    # Обозначение шрифта: «6-Пр5» → «6-Пр3» (в корпусе после
                    # «Пр» всегда 3), высота шрифта не меняется.
                    fixed_word = self._fix_typefont_suffix(word, candidate)
                    if fixed_word != word:
                        new_words.append(fixed_word)
                        continue
                new_words.append(word)
            result.append(' '.join(new_words))
        return '\n'.join(result)

    def _ocr_block_plain(self, block_image):
        """Обычное распознавание блока целиком (psm 4)."""
        gray = cv2.cvtColor(block_image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        upscaled = cv2.resize(thresh, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        config = r'--psm 4 -c preserve_interword_spaces=1'
        if self.char_whitelist:
            config += f' -c tessedit_char_whitelist="{self.char_whitelist}"'
        return pytesseract.image_to_string(upscaled, lang=self.lang, config=config).strip()

    def extract_text_from_block(self, image, block_bbox, debug_words=False, **kwargs):
        x, y, w, h = block_bbox
        pad = 15
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(image.shape[1], x + w + pad)
        y2 = min(image.shape[0], y + h + pad)
        block_image = image[y1:y2, x1:x2].copy()

        if debug_words and self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
            debug_path = os.path.join(self.save_dir, f"words_{x}_{y}.png")
            cv2.imwrite(debug_path, block_image)

        # Две стратегии распознавания блока:
        #  1) разрез по найденной линии — выручает, когда длинная строка
        #     записана подписью слева и значением справа (и когда линия
        #     рамки проходит через текст);
        #  2) обычное распознавание блока целиком.
        # Берём результат, который «осмысленнее» (больше слов и цифр,
        # меньше мусорных символов) — так линии не теряются.
        by_layout = self._extract_with_complex_layout(block_image)
        plain = self._ocr_block_plain(block_image)
        if by_layout and self._text_quality(by_layout) > self._text_quality(plain):
            if self.debug:
                print("    [block] выбран разбор по линии")
            text = by_layout
        else:
            text = plain
        # Точечное уточнение числовых токенов (3↔5): общий проход путает
        # «3-Пр3» с «5-Пр5», а одиночное слово читается верно.
        return self._refine_numbers(block_image, text), False, []

    # === ДОБАВЛЕНО 4: строки не склеиваются в абзацы ======================
    def clean_text(self, text):
        if not text:
            return ""
        raw = [re.sub(r'\s+', ' ', l).strip() for l in text.split('\n')]
        raw = [l for l in raw if l]

        # одинокий номер пункта ("4", "4.", "+") приклеиваем к следующей строке
        lines, i = [], 0
        while i < len(raw):
            cur = raw[i]
            if (re.fullmatch(r'[\dОOЗз$SбБВЧ+]{1,2}[.)]?', cur)
                    and i + 1 < len(raw)
                    and re.match(r'^[А-ЯЁ*]', raw[i + 1])):
                lines.append(cur.rstrip('.') + ' ' + raw[i + 1])
                i += 2
                continue
            lines.append(cur)
            i += 1

        out = []
        for t in lines:
            t = t.replace('—', '-').replace('–', '-')
            # OCR иногда приклеивает к номеру пункта лишнюю строчную букву
            # («5о Необработанные…») — убираем её, номер восстановит assemble_items
            t = re.sub(r'^([\dОOЗз$SбБВЧ+]{1,2})[.)]?\s*[оаиеыуяюь]{1,2}\s+(?=[А-ЯЁ*])', r'\1 ', t)
            # Мусорный обрывок перед номером пункта: «е 2 *Размер», «те $ Общие»
            t = re.sub(r'^[А-Яа-яЁё]{1,3}\s+(?=[\dОOЗз$SбБВЧ+]{1,2}[.)]?\s*[А-ЯЁ*])', '', t)
            # Номер пункта слипся со словом: «1Гр. КТ 75»
            t = re.sub(r'^(\d{1,2})([А-ЯЁ][а-яё])', r'\1 \2', t)
            t = re.sub(r'\s+([,.;:)])', r'\1', t)
            t = re.sub(r'\(\s+', '(', t)
            t = re.sub(r'(?<=\d)(и|в|по|на|из|с|мм|м)(?=[\s.,;:]|$)', r' \1', t)
            # вертикальные черты — остатки линий рамки/таблицы, смысла в тексте не несут
            t = re.sub(r'\s*\|\s*', ' ', t).strip()
            # лишнее двоеточие в конце строки («…ГОСТ 555-2005:»)
            if t.endswith(':') and t.count(':') > 1:
                t = t[:-1].rstrip()
            out.append(t)
        return '\n'.join(out)
    # === КОНЕЦ ДОБАВЛЕНИЯ 4 ================================================

    def _filter_garbage_lines(self, text):
        if not text:
            return ""
        result = []
        for line in text.split('\n'):
            stripped = line.strip()
            if not stripped:
                continue
            if len(stripped) <= 2:
                continue
            if len(stripped) < 20 and not re.search(r'[А-Яа-яЁёA-Za-z]{2,}', stripped):
                continue
            if re.fullmatch(r'[А-ЯA-Z]?\s*\(\d+:\d+\)', stripped):
                continue
            # Аннотации на чертеже вида «2 фаски», «3 радиус» — это не пункт ТТ
            if re.fullmatch(r'\d{1,2}\s+[А-Яа-яЁё]{2,8}', stripped):
                continue
            # Символы, которых в тексте требований не бывает: остатки линий
            # рамки, кавычки-артефакты и т.п. — строка почти наверняка мусорная.
            if re.search(r'''[\[\]{}<>\\^~|_`'"]''', stripped):
                continue
            if stripped.count('$') >= 2 and len(stripped) < 40:
                continue
            alnum = len(re.findall(r'[А-Яа-яЁёA-Za-z0-9]', stripped))
            if len(stripped) < 40 and alnum / len(stripped) < 0.6:
                continue
            if self._is_stamp_block(stripped):
                continue
            # ЖЕСТКИЙ ФИЛЬТР ШТАМПА (основная надпись)
            # Отсекает строки вроде "Изм|Лист| № докум.", "Разраб.", "Подп."
            if re.match(r'^(Изм|Разраб|Пров|Т\.контр|Н\.контр|Утв)\b', stripped, re.IGNORECASE):
                continue
            # Отсекаем "Лист 1", "Лист 2", но НЕ трогаем "Лист Б-0-ПН-8..."
            if re.match(r'^Лист\s*\d+\s*$', stripped, re.IGNORECASE):
                continue
            if re.search(r'([А-Яа-яЁёA-Za-z])\1\1', stripped):
                if not re.search(r'(\.{3,}|-{3,}|_{3,})', stripped):
                    continue
            garbage_words = 0
            for w in re.findall(r'[А-Яа-яЁёA-Za-z]{4,}', stripped):
                if not re.search(r'[аеёиоуыэюяАЕЁИОУЫЭЮЯaeiouyAEIOUY]', w):
                    garbage_words += 1
            if garbage_words >= 2:
                continue
            if (len(stripped) < 15
                    and not re.search(r'[.:;]$', stripped)
                    and not re.match(r'^[\d\-*]', stripped)):
                continue
            result.append(line)
        return '\n'.join(result)

    def _suppress_overlapping_boxes(self, blocks, page_area=None):
        """Удаляет блоки, которые сильно накладываются друг на друга (IoU > 0.3).

        Исключение: блок-«контейнер» на весь лист не должен вытеснять
        компактный блок, лежащий внутри него. Иначе на чертежах, где после
        дилатации всё склеилось в один блок, теряются компактные блоки
        технических требований (в них строка с дробью читается корректно).
        """
        if not blocks:
            return []
        # Сортируем по площади (от больших к меньшим)
        sorted_blocks = sorted(blocks, key=lambda b: b['width'] * b['height'], reverse=True)
        result = []
        for block in sorted_blocks:
            x1, y1, w1, h1 = block['bbox']
            x2, y2 = x1 + w1, y1 + h1
            keep = True
            for existing in result:
                ex1, ey1, ew1, eh1 = existing['bbox']
                ex2, ey2 = ex1 + ew1, ey1 + eh1
                inter_x1 = max(x1, ex1)
                inter_y1 = max(y1, ey1)
                inter_x2 = min(x2, ex2)
                inter_y2 = min(y2, ey2)
                if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                    area1 = w1 * h1
                    area2 = ew1 * eh1
                    # Компактный блок внутри контейнера — не дубль, а уточнение
                    if (self._is_sheet_container(existing, page_area)
                            and not self._is_sheet_container(block, page_area)):
                        continue
                    # Если блок на 30% лежит внутри другого, считаем его дублем
                    if inter_area / min(area1, area2) > 0.3:
                        keep = False
                        break
            if keep:
                result.append(block)
        return result

    @classmethod
    def _is_abbrev_line(cls, text):
        """Строка из сокращений: «Обеспеч. инстр.»"""
        tokens = text.split()
        return 0 < len(tokens) <= 4 and all(cls._ABBREV_TOKEN_RE.match(t) for t in tokens)

    def _is_continuation_line(self, prev_line, line):
        """Похоже ли, что строка продолжает пункт, а не является новой надписью."""
        text = line.strip()
        if not text:
            return False
        if is_continuation_line(text):
            return True
        # Предыдущая строка не закончила мысль — текущая продолжает её.
        if prev_line and not prev_line.rstrip().endswith(('.', ';', ':')) \
                and len(text.split()) >= 3:
            return True
        return False

    @staticmethod
    def _would_restore_item(prev_line, line):
        """Строка похожа на пункт, у которого OCR потерял номер.

        Условия те же, что использует assemble_items при восстановлении
        нумерации: предыдущая строка закончила мысль, а новая начинается
        с заглавной буквы и содержит не меньше трёх слов.
        """
        return bool(
            prev_line
            and prev_line.rstrip().endswith(('.', ':', ';'))
            and re.match(r'^[А-ЯЁ][а-яё]', line)
            and len(line) >= 15
            and len(line.split()) >= 3
            # Похоже на обычный текст, а не на «Итлост Б-0-ПН-8 ГОСТ … АО ж,»
            and len(re.findall(r'[а-яё]{2,}', line)) >= 2
            and not CODE_START.match(line)
        )

    def _trim_to_items(self, lines):
        """Оставляет только технические требования: пункты и их продолжения.

        Всё остальное — заголовки таблиц, выноски на чертеже, материал из
        основной надписи — отбрасывается: такие строки не начинают новый
        пункт и не продолжают предыдущий.
        """
        if not any(self._ITEM_LINE_RE.match(line) for line in lines):
            return lines
        result = []
        for line in lines:
            prev_line = result[-1] if result else ""
            if self._ITEM_LINE_RE.match(line) or self._would_restore_item(prev_line, line):
                result.append(line)
            elif prev_line and self._is_continuation_line(prev_line, line):
                result.append(line)
        return result

    # === ДОБАВЛЕНО 5: сбор строк страницы + нумерация пунктов =============
    def extract_with_blocks(self, pdf_bytes, file_name):
        images = self.pdf_to_images(pdf_bytes)
        if not images:
            return "", []
        full_text = []
        all_blocks = []
        for page_idx, image in enumerate(images):
            if self.debug:
                print(f"\n--- Страница {page_idx+1} ---")
            page_area = float(image.shape[0] * image.shape[1])
            text_blocks = self.detect_text_blocks(image)
            if not text_blocks:
                continue
            text_blocks = self._merge_adjacent_boxes(text_blocks)
            text_blocks = self._suppress_overlapping_boxes(
                text_blocks, page_area=page_area)
            main_blocks = self.filter_noise_blocks(
                image, text_blocks,
                min_words_per_row=2,
                min_width_ratio=0.15,
                min_word_len=4,
                debug=self.debug,
            )
            if not main_blocks:
                continue
            sorted_blocks = self.sort_blocks_by_columns(main_blocks, 50)
            if self.debug:
                for b in sorted_blocks:
                    print(f"  [sort] bbox={b['bbox']}")
            # Номера стандартов ищем по всей странице: в блоке строка
            # материала часто склеена и номер в словах не выделяется.
            page_gray, page_data = self._page_words(image)
            number_fixes = self._page_number_fixes(image, page_gray, page_data)
            token_fixes = self._page_token_fixes(page_gray, page_data)
            if self.debug and (number_fixes or token_fixes):
                print(f"  [numbers] {number_fixes}")
                print(f"  [tokens] {token_fixes}")

            # === ДОБАВЛЕНО 5a: распознаём блоки и чистим строки ===
            block_results = []
            for block_info in sorted_blocks:
                block_text, _, _ = self.extract_text_from_block(
                    image,
                    block_info['bbox'],
                    apply_drawing_filter=False)
                cleaned = self.clean_text(block_text)
                if not cleaned:
                    continue
                cleaned = self._filter_garbage_lines(cleaned)
                if not cleaned:
                    if self.debug:
                        print(f"  Блок {block_info['bbox']} полностью отфильтрован как мусор")
                    continue
                if self._is_stamp_block(cleaned):
                    if self.debug:
                        print(f"  Блок {block_info['bbox']} отброшен как штамп/служебное")
                    continue
                # Римские цифры: в ГОСТ-шрифте X и Х — один контур, поэтому
                # восстанавливаем латинские I/V/X по контексту («Форма IV»,
                # «по III категории»), см. normalize_roman_numerals.
                cleaned = normalize_roman_numerals(cleaned)
                cleaned = self._apply_number_fixes(cleaned, number_fixes)
                cleaned = self._apply_token_fixes(cleaned, token_fixes)
                # Цифры 3/5/2 модель путает стабильно (30893→30894,
                # Ra 6,3→Ra 6,5, класс «тК»→«ткК»): чиним по списку
                # валидных стандартов, шаблону класса и ряду Ra.
                cleaned = normalize_technical_text(cleaned)
                lines = [l for l in cleaned.split('\n') if l.strip()]
                items = sum(1 for l in lines if self._ITEM_LINE_RE.match(l))
                if self.debug:
                    print(f"  [block] bbox={block_info['bbox']} строк={len(lines)} пунктов={items}")
                    for l in lines:
                        print("     |", l)
                block_results.append((block_info['bbox'], lines, items, cleaned))

            # Оставляем только блоки с нумерованными пунктами: технические
            # требования. Одиночный «пункт» — это выноска или обозначение
            # чертежа, поэтому такие блоки берём лишь когда других нет.
            if block_results:
                # Контейнер на весь лист дублирует компактный блок требований —
                # если такой компактный блок есть, контейнер не нужен.
                block_results = self._drop_redundant_containers(block_results, page_area)
                max_items = max(items for _, _, items, _ in block_results)
                if max_items >= 2:
                    block_results = [b for b in block_results
                                     if b[2] == max_items or b[2] >= 2]

            page_lines = []
            for bbox, lines, _items, cleaned in block_results:
                page_lines.extend(lines)
                # bbox нужен админке для рамок блоков на превью (как в ocr_processor)
                all_blocks.append({"text": cleaned, "bbox": bbox})

            if page_lines:
                page_lines = self._trim_to_items(page_lines)
            # === КОНЕЦ ДОБАВЛЕНИЯ 5a ===

            # === ДОБАВЛЕНО 5c: нумерация пунктов через assemble_items ===
            if page_lines:
                full_text.append('\n'.join(assemble_items(page_lines)))
            # === КОНЕЦ ДОБАВЛЕНИЯ 5c ===

            if not self.production_mode or self.save_images:
                result_image = image.copy()
                for i, block in enumerate(sorted_blocks):
                    _, has_fraction, fraction_boxes = self.extract_text_from_block(
                        image, block['bbox'], debug_words=self.debug
                    )
                    x_blk, y_blk, w_blk, h_blk = block['bbox']
                    blk_color = (255, 0, 255) if has_fraction else (255, 0, 0)
                    cv2.rectangle(result_image, (x_blk, y_blk),
                                  (x_blk + w_blk, y_blk + h_blk), blk_color, 3)
                    label = f'{i+1}'
                    if has_fraction:
                        label += ' (F)'
                    cv2.putText(result_image, label, (x_blk, y_blk - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, blk_color, 3)
                    for (fx, fy, fw, fh) in fraction_boxes:
                        abs_x = x_blk + fx
                        abs_y = y_blk + fy
                        cv2.rectangle(result_image, (abs_x, abs_y),
                                      (abs_x + fw, abs_y + fh), (255, 0, 255), 2)
                save_path = os.path.join(
                    self.save_dir,
                    f"{file_name}_{page_idx+1}_{datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f')}.png"
                )
                cv2.imwrite(save_path, result_image)
                logger.debug(f"Сохранено размеченное изображение: {save_path}")
        return '\n\n'.join(full_text), all_blocks

    def extract_text(self, pdf_bytes, file_name):
        text, _ = self.extract_with_blocks(pdf_bytes, file_name)
        return text


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Визуализация фильтрации блоков OCR")
    parser.add_argument("pdf_path", nargs="?", default=None, help="Путь к PDF-файлу")
    parser.add_argument("--debug", action="store_true", help="Включить отладочный вывод в консоль")
    args = parser.parse_args()

    default_pdf = ""
    pdf_path = args.pdf_path or (default_pdf if os.path.exists(default_pdf) else None)

    if not pdf_path or not os.path.exists(pdf_path):
        pdf_path = input("Введите путь к PDF-файлу: ").strip()

    if not pdf_path or not os.path.exists(pdf_path):
        print(f"❌ Файл не найден: {pdf_path}")
        sys.exit(1)

    with open(pdf_path, 'rb') as f:
        pdf_bytes = f.read()

    # Настройки — из .env (per-format kernel), иначе дробь в надписи
    # материала теряется при слипании блока.
    processor = OCRProcessor.from_env(debug=args.debug, production_mode=False)
    text = processor.extract_text(pdf_bytes, "debug")
    print(text)
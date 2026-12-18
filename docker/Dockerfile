FROM python:3.11-slim-bookworm

# Зависимости рантайма:
# - poppler-utils для pdf2image (PDF -> картинки);
# - tesseract-ocr и tesseract-ocr-rus для OCR;
# - libgl1 / libglib2.0-0 нужны opencv-python.
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-rus \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Вся логика проекта: main.py (воркер), admin_app.py, pdf_processors.py, tt_extractor.py и т.д.
COPY *.py ./

# Базы обозначений для normalize_technical_text (номера стандартов):
# codes_seed.txt — эталонные, codes_confirmed.txt — подтверждённые корпусом.
COPY codes_seed.txt codes_confirmed.txt ./

# Дообученная модель rus_gost (OCR_LANG=rus_gost из .env): кладём в системный tessdata,
# иначе в контейнере tesseract не найдёт язык. Путь ищем, т.к. он зависит от дистрибутива.
# Модель берём из trained_data/ (отслеживается в git), а не из сабмодуля sub_modules.
COPY trained_data/rus_gost.traineddata /tmp/rus_gost.traineddata
RUN set -e; \
    TESSDATA_DIR="$(dirname "$(find /usr/share /usr/local/share -name osd.traineddata -path '*tessdata*' 2>/dev/null | head -1)")"; \
    test -n "$TESSDATA_DIR"; \
    cp /tmp/rus_gost.traineddata "$TESSDATA_DIR/"; \
    rm /tmp/rus_gost.traineddata; \
    tesseract --list-langs | grep -qx rus_gost

CMD ["python", "main.py"]

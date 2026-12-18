# ---------- Этап 1: Сборка зависимостей ----------
FROM registry.astralinux.ru/library/astra/ubi18-python311:latest AS builder

# Устанавливаем только то, что нужно для сборки, без recommends
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-rus \
    libgl1 \
    python3-venv \
    python3-pip \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Создаём venv и ставим Python-зависимости
COPY requirements.txt .
RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---------- Этап 2: Минимальный рантайм ----------
FROM registry.astralinux.ru/library/astra/ubi18-python311:latest

# Ставим только рантайм-зависимости, без recommends
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-rus \
    libgl1 \
    libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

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

# Копируем готовое виртуальное окружение из билдера
COPY --from=builder /opt/venv /opt/venv

# Создаём пользователя
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app
COPY --chown=appuser:appuser *.py .
COPY --chown=appuser:appuser codes_seed.txt codes_confirmed.txt ./

# Делаем владельцем appuser
RUN chown -R appuser:appuser /app

USER appuser
ENV PATH="/opt/venv/bin:$PATH"
CMD ["python", "main.py"]
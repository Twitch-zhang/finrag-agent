FROM python:3.11-slim

WORKDIR /app

# LibreOffice 用于 .doc/.ppt 转换与 Word 页面预览；中文字体保证预览不出现方框；
# tesseract 作为 OCR 备选引擎。
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-writer libreoffice-impress libreoffice-calc \
       fonts-noto-cjk tesseract-ocr tesseract-ocr-chi-sim libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
ARG PIP_EXTRA_INDEX_URL
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV FINRAG_HOST=0.0.0.0 \
    FINRAG_PORT=8105 \
    FINRAG_DATA_DIR=/data

RUN mkdir -p /data
VOLUME ["/data"]
EXPOSE 8105

CMD ["python", "app/main.py"]

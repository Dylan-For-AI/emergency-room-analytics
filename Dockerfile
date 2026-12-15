FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip install --no-cache-dir flask

COPY reports/model_summary.json ./reports/model_summary.json
COPY src/api.py ./src/api.py
RUN touch src/__init__.py

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["python", "-m", "src.api"]

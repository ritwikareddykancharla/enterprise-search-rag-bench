FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY bench/data ./bench/data
COPY bench/results ./bench/results
COPY ui ./ui

RUN pip install --no-cache-dir .

EXPOSE 8000
CMD ["uvicorn", "enterprise_search.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

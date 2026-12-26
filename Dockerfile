FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
WORKDIR /service
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 estate
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt && python -m pip check
COPY src/ src/
COPY scripts/serve.py scripts/serve.py
COPY reports/ reports/
COPY models/ models/
COPY app/ app/
COPY .streamlit/ .streamlit/
COPY examples/ examples/
RUN mkdir -p /service/var && chown estate:estate /service/var
USER estate
EXPOSE 8000 8501
CMD ["python","scripts/serve.py"]

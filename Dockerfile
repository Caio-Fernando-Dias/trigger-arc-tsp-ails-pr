FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir "numpy>=2.0.0" "ortools>=9.10.0" "scipy>=1.14.0"

COPY Makefile .
COPY src/ ./src/
COPY instancias/ ./instancias/
RUN for f in instancias/C1/*.gz; do [ -f "$f" ] && [ ! -f "${f%.gz}" ] && gzip -dk -f "$f" || true; done

RUN make clean && make ARCH_FLAGS=""

CMD ["python", "src/main.py", "--help"]


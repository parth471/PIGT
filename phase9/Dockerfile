FROM node:24 AS client
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/main.tsx web/index.html ./
RUN npm run build

FROM python:3.10-slim
WORKDIR /app
COPY service.lock ./
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu130 -r service.lock
COPY *.py ./phase9/
COPY evidence/recent.json ./phase9/evidence/
COPY --from=client /web/dist ./phase9/web/dist
ENV PYTHONDONTWRITEBYTECODE=1
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4)"
CMD ["python","-m","uvicorn","phase9.api:app","--host","0.0.0.0","--workers","1","--limit-concurrency","16","--no-access-log"]

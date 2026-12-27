# LeafScan demo (default) and API in one small CPU image (Phase 11, DEC-018). No PyTorch.
#   demo: docker run -p 7860:10000 leafscan
#   API:  docker run -p 8000:10000 leafscan python -m app.api
ARG PYTHON_IMAGE=python:3.11.17-slim@sha256:b7a9e5f6a93d6d4a31f129bbd4bdee69efccb6ded0fb230d78aafaf37af98377

# --- Stage 1: packages and model files; build leftovers stay here ---
FROM ${PYTHON_IMAGE} AS build
RUN python -m venv /venv
COPY requirements-serve.txt /build/
# Every wheel must match its pinned hash; no source builds, so no compiler is needed.
RUN /venv/bin/pip install --no-cache-dir --require-hashes --only-binary=:all: -r /build/requirements-serve.txt \
    && /venv/bin/pip uninstall -y pip
WORKDIR /build
COPY scripts/fetch_models.py configs/serving.json ./
# models/ is not in Git. The wildcard also matches nothing: then the files come from MODEL_BASE_URL,
# e.g. https://github.com/<user>/<repo>/releases/download/<tag>
COPY configs/serving.json models*/* /build/models/
ARG MODEL_BASE_URL=""
RUN python fetch_models.py --manifest serving.json --root /build --base-url "${MODEL_BASE_URL}" \
    && rm models/serving.json && chmod -R a+rX models

# --- Stage 2: what runs ---
FROM ${PYTHON_IMAGE}
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin leafscan
WORKDIR /srv/leafscan
COPY --from=build /venv /venv
COPY --from=build /build/models ./models
COPY src ./src
COPY app ./app
COPY configs ./configs
# One worker thread: the instance has a fraction of one core, but the libraries see every host core.
# Render's default port is 10000; PORT overrides it. The MALLOC settings give the memory of a decoded
# photo back to the system at once instead of keeping it for later.
ENV PATH=/venv/bin:$PATH \
    PYTHONPATH=/srv/leafscan/src \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    GRADIO_TEMP_DIR=/tmp/gradio \
    GRADIO_ANALYTICS_ENABLED=False \
    LEAFSCAN_HOST=0.0.0.0 \
    LEAFSCAN_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=1000000 \
    PORT=10000
# Bytecode is compiled now because the running user cannot write here (faster cold start).
RUN python -m compileall -q src app
USER leafscan
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD ["python", "-S", "-c", "import os,socket; s=socket.create_connection(('127.0.0.1',int(os.environ['PORT'])),8); s.sendall(b'GET /health HTTP/1.0\\r\\n\\r\\n'); assert b' 200 ' in s.recv(64)"]
CMD ["python", "-m", "app.gradio_app"]

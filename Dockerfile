# SmartDesk AI web app (Chainlit). Secrets are not baked in: the app reads them from Azure Key Vault
# at start-up with the container's managed identity (see docs/deployment.md).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# Install the exact versions tested locally (uv.lock), not whatever is newest today: an unpinned build
# once pulled an OpenTelemetry release that broke Chainlit's start-up.
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv export --frozen --no-hashes --no-dev --extra azure --no-emit-project -o /tmp/constraints.txt

# CPU-only PyTorch first, at the locked version: the default wheel pulls several GB of GPU libraries
# the reranker never uses. The +cpu build still satisfies the lock's torch pin.
RUN pip install "torch==$(grep -E '^torch==' /tmp/constraints.txt | cut -d= -f3 | cut -d' ' -f1)" --index-url https://download.pytorch.org/whl/cpu

COPY app ./app
RUN pip install -c /tmp/constraints.txt -e ".[azure]"

# Bake in the reranker model (about 90 MB) so the container never downloads anything when it starts.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1

COPY kb ./kb
COPY scripts ./scripts
COPY public ./public
COPY .chainlit ./.chainlit
COPY chainlit.md ./

# The keyword index needs no key and no network. The vector index lives in Postgres (built once with
# `make build-kb`, see docs/deployment.md).
RUN python scripts/build_bm25.py

RUN useradd --create-home app && mkdir -p data && chown -R app:app /app
USER app

EXPOSE 8000
CMD ["chainlit", "run", "app/ui/chainlit_app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]

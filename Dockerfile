# SmartDesk AI web app (Chainlit). Secrets are not baked in: the app reads them from Azure Key Vault
# at start-up with the container's managed identity (see docs/deployment.md).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# CPU-only PyTorch first: the default wheel pulls several GB of GPU libraries the reranker never uses.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY app ./app
RUN pip install -e ".[azure]"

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
RUN python -c "from app.core.config import get_settings; \
from app.rag.ingest import build_bm25_index, load_documents; \
from app.rag.retriever import bm25_file; \
print(build_bm25_index(load_documents(), bm25_file(get_settings())), 'chunks')"

RUN useradd --create-home app && mkdir -p data && chown -R app:app /app
USER app

EXPOSE 8000
CMD ["chainlit", "run", "app/ui/chainlit_app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]

"""JustEnough AI: an adaptive inference engine behind an OpenAI-compatible gateway."""

import os as _os
from pathlib import Path as _Path

# The local models (MiniLM embedder, DeBERTa NLI) are loaded from the Hugging
# Face cache. Once both are cached, run the hub offline so a slow or
# unreachable network cannot stall start-up with update checks. Set
# HF_HUB_OFFLINE=0 explicitly to override.
_HUB = _Path(_os.environ.get("HF_HOME", _Path.home() / ".cache" / "huggingface")) / "hub"
_LOCAL_MODELS = ("models--sentence-transformers--all-MiniLM-L6-v2", "models--cross-encoder--nli-deberta-v3-small")
if all((_HUB / m).is_dir() for m in _LOCAL_MODELS):
    _os.environ.setdefault("HF_HUB_OFFLINE", "1")

# PyTorch (embedder, NLI) and LightGBM (need estimator) each bundle their own
# OpenMP runtime. Two runtimes with multi-threaded pools in one process
# deadlock or abort on macOS; one thread per pool avoids it. The models here
# are small and serve batch-size-1 requests, so the cost is negligible.
_os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.4.0"

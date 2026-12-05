"""Build step of the hosted demo (render.yaml at the repository root): fetch the ONNX models, pre-compute the knowledge-base
vectors and build the mock database, so the 512 MB instance starts without the embedding peak."""

import os

os.environ.setdefault("JE_LOCAL_RUNTIME", "onnx")
os.environ["HF_HUB_OFFLINE"] = "0"

from justenough.nodes.embed import get_embedder
from justenough.nodes.mock_db import build_mock_db
from justenough.nodes.rag import KB_ROOT, get_index

get_embedder().encode("warm-up")
for kb in sorted(p.name for p in KB_ROOT.iterdir() if p.is_dir()):
    print(kb, len(get_index(kb).chunks), "chunks embedded")
build_mock_db()
print("build ready")

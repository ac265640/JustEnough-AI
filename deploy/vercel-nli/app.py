"""NLI for the hosted demo: cross-encoder/nli-deberta-v3-small (int8 ONNX export) on ONNX Runtime.

The gateway's 512 MB Render instance cannot hold this model next to everything else, so its claim
checker calls this Vercel function (deploy/vercel-nli, a project of its own) instead (JE_NLI_URL). Same model, same tokeniser and the same
code path as justenough/nodes/onnx_models.py; the weights are fetched from Hugging Face on a cold
start. POST {"pairs": [[premise, hypothesis], ...]} -> {"logits": [[...], ...], "id2label": {...}}.
If JE_NLI_TOKEN is set, requests must carry it as "Authorization: Bearer <token>".
"""

import json
import os
import threading

os.environ.setdefault("HF_HOME", "/tmp/hf")
REPO, FILE = "cross-encoder/nli-deberta-v3-small", "onnx/model_quint8_avx2.onnx"
_model = None
_lock = threading.Lock()


def hf_hub_download(repo, file):
    """Fetch one file of a public Hugging Face repo into /tmp (huggingface_hub would not fit the bundle)."""
    import urllib.request

    dest = os.path.join(os.environ["HF_HOME"], repo.replace("/", "--"), file)
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{file}", dest + ".part")
        os.replace(dest + ".part", dest)
    return dest


def _load():
    global _model
    with _lock:
        if _model is None:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json"))
            tok.enable_truncation(512)
            tok.enable_padding(pad_id=tok.token_to_id("[PAD]") or 0, pad_token="[PAD]")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            sess = ort.InferenceSession(hf_hub_download(REPO, FILE), sess_options=opts, providers=["CPUExecutionProvider"])
            id2label = json.loads(open(hf_hub_download(REPO, "config.json")).read())["id2label"]
            _model = (np, tok, sess, {i.name for i in sess.get_inputs()}, id2label)
    return _model


def predict(pairs):
    np, tok, sess, inputs, id2label = _load()
    out = []
    for i in range(0, len(pairs), 16):
        enc = tok.encode_batch([tuple(p) for p in pairs[i:i + 16]])
        feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        if "token_type_ids" in inputs:
            feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
        out.extend(sess.run(None, feed)[0].tolist())
    return out, id2label


def app(environ, start_response):
    """WSGI entry point: GET warms the model up, POST scores pairs."""
    def send(code, obj):
        body = json.dumps(obj).encode()
        start_response(code, [("Content-Type", "application/json"), ("Content-Length", str(len(body)))])
        return [body]

    if environ["REQUEST_METHOD"] == "GET":
        _load()
        return send("200 OK", {"ok": True, "model": REPO, "file": FILE})
    token = os.environ.get("JE_NLI_TOKEN")
    if token and environ.get("HTTP_AUTHORIZATION") != f"Bearer {token}":
        return send("401 Unauthorized", {"error": "unauthorised"})
    try:
        size = int(environ.get("CONTENT_LENGTH") or 0)
        pairs = json.loads(environ["wsgi.input"].read(size))["pairs"]
        if not isinstance(pairs, list) or len(pairs) > 256:
            return send("400 Bad Request", {"error": "pairs must be a list of at most 256 [premise, hypothesis]"})
        logits, id2label = predict(pairs)
        return send("200 OK", {"logits": logits, "id2label": id2label})
    except Exception as exc:  # noqa: BLE001
        return send("500 Internal Server Error", {"error": str(exc)[:300]})

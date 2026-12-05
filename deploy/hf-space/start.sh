#!/bin/sh
# Start Ollama, warm the small model, then the gateway on the Space's port.
ollama serve > /tmp/ollama.log 2>&1 &
for i in $(seq 1 60); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 1; done
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"qwen3:1.7b","prompt":"hi","stream":false,"keep_alive":"2h"}' >/dev/null &
exec justenough-gateway

"""Servidor falso compatible con la API de OpenAI (chat + embeddings), sin red.

Sirve para probar de extremo a extremo (ingesta → RAG → Ragas) sin gastar cuota:
- /embeddings: bolsa de palabras con hashing, normalizada (determinista).
- /chat/completions:
    * con `tools` (Instructor/Ragas): devuelve una tool_call con argumentos que cumplen el esquema;
    * sin `tools` (generación del RAG): responde con la primera frase del primer fragmento y su cita,
      o NO_HAY_EVIDENCIA si la pregunta no comparte palabras con los fragmentos.

Las respuestas NO son de calidad: sólo validan el cableado. Uso: python tests/mock_openai_server.py 8765
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STOP = set("de la el en y a los las del que se con por para un una es al lo como mas o su sus hay cual cuanto cuantos que".split())


def embed(text: str, dim: int) -> list[float]:
    v = [0.0] * dim
    for w in re.findall(r"\w{3,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def fill(schema: dict, defs: dict) -> object:
    if "$ref" in schema:
        return fill(defs[schema["$ref"].split("/")[-1]], defs)
    if "anyOf" in schema:
        return fill(next((s for s in schema["anyOf"] if s.get("type") != "null"), schema["anyOf"][0]), defs)
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "object":
        return {k: (0 if k == "noncommittal" else fill(v, defs)) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return [fill(schema.get("items", {"type": "string"}), defs)]
    if t == "integer":
        return 1
    if t == "number":
        return 1.0
    if t == "boolean":
        return True
    return "Respuesta simulada sobre el club"


def schema_in(messages: list[dict]) -> dict | None:
    """Modo JSON de Instructor: el esquema va en el mensaje de sistema tras 'json_schema:'."""
    for m in messages:
        c = str(m.get("content") or "")
        if "json_schema" in c:
            start = c.find("{", c.find("json_schema"))
            depth = 0
            for i in range(start, len(c)):
                depth += {"{": 1, "}": -1}.get(c[i], 0)
                if depth == 0:
                    return json.loads(c[start:i + 1])
    return None


def rag_answer(messages: list[dict]) -> str:
    user = next((m["content"] for m in messages if m["role"] == "user"), "")
    q = user.split("Pregunta:")[-1]
    qwords = {w for w in re.findall(r"\w{4,}", q.lower()) if w not in STOP}
    best = None
    for doc_id, body in re.findall(r"\[(cdb-\d{2})\]\n(.*?)(?=\n\n\[cdb-|\n\nPregunta:)", user, re.S):
        overlap = len(qwords & set(re.findall(r"\w{4,}", body.lower())))
        if overlap and (best is None or overlap > best[0]):
            best = (overlap, doc_id, body)
    if best is None or best[0] < 2:
        return "NO_HAY_EVIDENCIA"
    lines = [l for l in best[2].splitlines() if l.strip() and not l.startswith("#")]
    return f"{lines[-1].strip()} [{best[1]}]"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silencio
        pass

    def _send(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path.endswith("/embeddings"):
            inputs = req["input"] if isinstance(req["input"], list) else [req["input"]]
            dim = int(req.get("dimensions") or 768)
            data = [{"object": "embedding", "index": i, "embedding": embed(t, dim)} for i, t in enumerate(inputs)]
            toks = sum(len(t.split()) for t in inputs)
            return self._send({"object": "list", "data": data, "model": req.get("model"),
                               "usage": {"prompt_tokens": toks, "total_tokens": toks}})
        if self.path.endswith("/chat/completions"):
            msgs = req.get("messages", [])
            ptoks = sum(len(str(m.get("content", "")).split()) for m in msgs)
            if req.get("tools"):
                fn = req["tools"][0]["function"]
                params = fn.get("parameters", {})
                args = json.dumps(fill(params, params.get("$defs", {})), ensure_ascii=False)
                msg = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": fn["name"], "arguments": args}}]}
                ctoks = len(args.split())
            elif schema_in(msgs) is not None:
                sch = schema_in(msgs)
                text = json.dumps(fill(sch, sch.get("$defs", {})), ensure_ascii=False)
                msg = {"role": "assistant", "content": text}
                ctoks = len(text.split())
            else:
                text = rag_answer(msgs)
                msg = {"role": "assistant", "content": text}
                ctoks = len(text.split())
            n = int(req.get("n") or 1)
            return self._send({"id": "mock", "object": "chat.completion", "created": 0, "model": req.get("model"),
                               "choices": [{"index": i, "message": msg, "finish_reason": "stop"} for i in range(n)],
                               "usage": {"prompt_tokens": ptoks, "completion_tokens": ctoks, "total_tokens": ptoks + ctoks}})
        self._send({"error": {"message": "not found"}}, 404)


def serve(port: int) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    threading.Event().wait()

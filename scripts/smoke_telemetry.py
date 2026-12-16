"""Smoke end-to-end de la telemetría, sin salir del localhost.

Los tests unitarios prueban las piezas; esto prueba el camino completo: el
servidor de verdad, arrancado como lo arranca un cliente MCP (proceso aparte,
JSON-RPC por stdio), llamando una tool de lectura, con un collector OTLP falso
escuchando en un puerto local.

Levanta dos servidores de juguete y no toca nada real:

    dashAI falso   responde GET /api/v1/dataset/ con un dataset inventado
    collector      recibe POST /v1/traces y guarda lo que llega

Y revisa tres cosas:

    1. Con MCP_TELEMETRY=1 llega exactamente un span por tools/call, con el
       nombre y los atributos de la convención.
    2. En ese span no hay valores de argumentos ni contenido de la respuesta.
    3. Sin MCP_TELEMETRY no llega nada, y stdout sigue siendo JSON-RPC puro
       en los dos casos (una línea de telemetría ahí rompe el protocolo).

Uso:
    python scripts/smoke_telemetry.py

Código de salida 0 solo si pasan las tres.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Valores testigo: si alguno aparece en la telemetría, se está filtrando algo.
SENTINEL_LIMIT = 137  # valor de un argumento
SENTINEL_NAME = "dataset-testigo-no-debe-salir"  # contenido de la respuesta

PROTOCOL_VERSION = "2025-06-18"


# ─────────────────────────────────────────────────────────────────────────────
# Servidores de juguete
# ─────────────────────────────────────────────────────────────────────────────

class _Quiet(BaseHTTPRequestHandler):
    def log_message(self, *args):  # el log de http.server no aporta acá
        pass


def _collector():
    received: list = []

    class Handler(_Quiet):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append(
                {"path": self.path, "content_type": self.headers.get("Content-Type"),
                 "body": json.loads(body)}
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler), received


def _fake_dashai():
    class Handler(_Quiet):
        def do_GET(self):
            payload = (
                [{"id": 1, "name": SENTINEL_NAME, "created": "2026-12-15", "status": 0}]
                if self.path.startswith("/api/v1/dataset/")
                else []
            )
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def _serve(server) -> int:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1]


# ─────────────────────────────────────────────────────────────────────────────
# El servidor MCP, hablado como lo habla un cliente
# ─────────────────────────────────────────────────────────────────────────────

def _call_tool(env: dict, *, timeout: float = 60.0) -> list:
    """Arranca dashai-mcp, hace un tools/call y devuelve las líneas de stdout.

    stdin se cierra recién después de leer la respuesta: cerrarlo antes le
    llega al servidor como fin de conexión y cancela la llamada en vuelo.
    """
    messages = [
        {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "claude-code", "version": "smoke"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "dashai_list_datasets",
                "arguments": {"params": {"limit": SENTINEL_LIMIT}},
            },
        },
    ]
    proc = subprocess.Popen(
        [os.path.join(os.path.dirname(sys.executable), "dashai-mcp")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **env},
    )
    watchdog = threading.Timer(timeout, proc.kill)
    watchdog.start()
    try:
        for message in messages:
            proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

        lines = []
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            lines.append(line.strip())
            try:
                if json.loads(line).get("id") == 2:
                    break
            except json.JSONDecodeError:
                pass

        # Ahora sí: EOF ordenado, para que el proceso cierre y vacíe la cola.
        proc.stdin.close()
        proc.wait(timeout=15)
        lines += [line.strip() for line in proc.stdout.read().splitlines()]
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
    return [line for line in lines if line]


def _spans(received: list) -> list:
    out = []
    for post in received:
        for resource in post["body"].get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    out.append((resource, span))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Verificación
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    collector, received = _collector()
    dashai = _fake_dashai()
    otlp_port = _serve(collector)
    dashai_port = _serve(dashai)

    base = {"DASHAI_BASE_URL": f"http://127.0.0.1:{dashai_port}"}
    on = {
        **base,
        "MCP_TELEMETRY": "1",
        "MCP_TELEMETRY_MODE": "otlp",
        "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{otlp_port}",
    }

    failures: list[str] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        print(f"  [{'ok' if condition else 'FAIL':>4}] {label}{f': {detail}' if detail else ''}")
        if not condition:
            failures.append(label)

    # ── 1. encendida ─────────────────────────────────────────────────────────
    print("\n── MCP_TELEMETRY=1, tools/call dashai_list_datasets ──")
    stdout_lines = _call_tool(on)
    for _ in range(100):  # el export va en un hilo aparte
        if received:
            break
        time.sleep(0.05)

    check("el servidor respondió el tools/call", len(stdout_lines) >= 2, f"{len(stdout_lines)} líneas")
    check("stdout es JSON-RPC puro", all(_is_jsonrpc(line) for line in stdout_lines))

    spans = _spans(received)
    check("llegó exactamente un span", len(spans) == 1, f"{len(spans)} spans")
    if len(spans) != 1:
        return _verdict(failures)

    resource, span = spans[0]
    post = received[0]
    attrs = {a["key"]: next(iter(a["value"].values())) for a in span["attributes"]}
    res_attrs = {
        a["key"]: next(iter(a["value"].values()))
        for a in resource["resource"]["attributes"]
    }

    check("va a /v1/traces como JSON", post["path"] == "/v1/traces"
          and post["content_type"] == "application/json", f"{post['path']} {post['content_type']}")
    check("service.name", res_attrs.get("service.name") == "dashai-mcp", str(res_attrs))
    check("nombre del span", span["name"] == "tools/call dashai_list_datasets", span["name"])
    check("kind INTERNAL (stdio)", span["kind"] == 1, str(span["kind"]))
    check("status OK", span["status"] == {"code": 1}, str(span["status"]))
    check("traceId 32 hex / spanId 16 hex",
          len(span["traceId"]) == 32 and len(span["spanId"]) == 16)
    check("tiempos en nanosegundos como string",
          isinstance(span["startTimeUnixNano"], str) and isinstance(span["endTimeUnixNano"], str)
          and int(span["endTimeUnixNano"]) > int(span["startTimeUnixNano"]))

    expected = {
        "mcp.server": "dashai-mcp",
        "mcp.method": "tools/call",
        "mcp.tool": "dashai_list_datasets",
        "mcp.transport": "stdio",
        "mcp.tool.kind": "read",
        "mcp.caller": "claude",
        "mcp.args.count": "1",
    }
    for key, value in expected.items():
        check(f"atributo {key}", attrs.get(key) == value, f"{attrs.get(key)!r}")
    check("mcp.response.bytes es un número", str(attrs.get("mcp.response.bytes", "")).isdigit(),
          str(attrs.get("mcp.response.bytes")))

    from dashai_mcp.telemetry import ALLOWED_ATTRIBUTES
    extra = set(attrs) - set(ALLOWED_ATTRIBUTES)
    check("ningún atributo fuera de la lista blanca", not extra, str(sorted(extra)))

    # "datasets" no entra acá a propósito: el nombre de la tool lo lleva, y el
    # nombre de la tool sí se registra.
    raw = json.dumps(post["body"])
    leaks = [s for s in (str(SENTINEL_LIMIT), "limit", SENTINEL_NAME, "created") if s in raw]
    check("sin valores de argumentos ni contenido de respuesta", not leaks, str(leaks))

    # ── 2. apagada ───────────────────────────────────────────────────────────
    print("\n── sin MCP_TELEMETRY ──")
    received.clear()
    stdout_lines = _call_tool(base)
    time.sleep(0.5)
    check("el servidor respondió igual", len(stdout_lines) >= 2, f"{len(stdout_lines)} líneas")
    check("stdout es JSON-RPC puro", all(_is_jsonrpc(line) for line in stdout_lines))
    check("no llegó nada al collector", not received, f"{len(received)} POST")

    return _verdict(failures)


def _is_jsonrpc(line: str) -> bool:
    try:
        return json.loads(line).get("jsonrpc") == "2.0"
    except (json.JSONDecodeError, AttributeError):
        return False


def _verdict(failures: list) -> int:
    print()
    if failures:
        print(f"{len(failures)} comprobaciones fallaron: {', '.join(failures)}")
        return 1
    print("todo ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

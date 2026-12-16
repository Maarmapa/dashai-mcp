"""Telemetría por llamada: un span por cada ``tools/call``.

Apagada por defecto. Sin ``MCP_TELEMETRY=1`` este módulo no registra nada, no
abre hilos y no toca la red: ``install()`` revisa la variable y se devuelve sin
hacer nada, así que el servidor se comporta exactamente igual que antes.

Qué se registra
---------------
Un span por llamada, con la convención compartida de los servidores MCP de
Map, para que todos caigan en el mismo dashboard:

    nombre   "tools/call <tool>"
    kind     INTERNAL (este servidor es stdio, no HTTP)
    resource service.name = "dashai-mcp", service.version
    atributos solo los de ``ALLOWED_ATTRIBUTES``, nada más

Qué NO se registra
------------------
Valores de argumentos, contenido de respuestas, headers, rutas de archivo,
mensajes de error libres. La única puerta de salida de atributos es
``redact()``: lista blanca, deny-by-default. Lo que no esté en la lista se cae,
aunque alguien lo agregue más arriba por descuido.

Dos reglas que no se negocian
-----------------------------
1. Nunca stdout. Este servidor habla JSON-RPC por stdout; una línea de
   telemetría ahí rompe el protocolo. El modo ``log`` escribe a stderr y el
   modo ``otlp`` sale por HTTP.
2. Un fallo del exportador no cambia ni retrasa la respuesta. El span se
   encola y lo manda un hilo demonio aparte; si la cola está llena se bota, y
   si el POST falla se traga la excepción.

No depende de ``opentelemetry``: emite OTLP/HTTP en JSON con ``urllib``, que es
el mismo formato que acepta cualquier collector en ``/v1/traces``. Tampoco
configura un ``TracerProvider`` global, así que el middleware OTel que trae el
SDK de MCP sigue siendo un no-op y no ensucia el dashboard con spans de otra
forma.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import random
import secrets
import sys
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SERVICE_NAME = "dashai-mcp"

# Este paquete solo corre sobre stdio (ver server.main). Si algún día expone
# Streamable HTTP, esto pasa a "http" y el span kind a SERVER.
TRANSPORT = "stdio"

# Los únicos atributos que pueden salir. Agregar uno acá es una decisión
# consciente; cualquier otra clave se descarta en redact().
ALLOWED_ATTRIBUTES = (
    "mcp.server",
    "mcp.method",
    "mcp.tool",
    "mcp.transport",
    "mcp.tool.kind",
    "mcp.session.id",
    "mcp.caller",
    "mcp.args.count",
    "mcp.response.bytes",
    "mcp.guard.blocked",
    "rpc.jsonrpc.error_code",
    "mcp.error.class",
)

# Códigos del protocolo OTLP (opentelemetry/proto/trace/v1/trace.proto).
SPAN_KIND_INTERNAL = 1
SPAN_KIND_SERVER = 2
STATUS_CODE_OK = 1
STATUS_CODE_ERROR = 2

# Tope de largo para cualquier string que salga. Un nombre de tool es corto;
# esto es un cinturón por si llega algo raro desde el cliente.
MAX_VALUE_CHARS = 120

# Familias de cliente que reconocemos. El user-agent crudo nunca sale.
_CALLER_FAMILIES = (("claude", "claude"), ("mcpjam", "mcpjam"), ("cursor", "cursor"))

# Clasificación por nombre, solo como respaldo cuando la tool no declara
# annotations. La fuente real es read_only_hint, que este servidor ya pone.
_WRITE_TOKENS = frozenset(
    {"train", "predict", "upload", "delete", "remove", "create", "update", "write", "drop"}
)
_READ_TOKENS = frozenset(
    {"list", "get", "info", "status", "describe", "read", "search", "show"}
)

# Marca con la que se reconoce una llamada frenada por la guardia de red de
# config.api_url (el servidor se niega a apuntar a un dashAI no local). Solo se
# busca la marca: el texto del error no se registra.
_GUARD_MARKER = "DASHAI_ALLOW_REMOTE"

# Prefijo con el que este servidor devuelve un fallo de tool. No usa
# ``isError``: los errores viajan como texto (ver server._error), así que para
# la convención eso cuenta como result.isError.
_TOOL_ERROR_PREFIX = "Error:"


# ─────────────────────────────────────────────────────────────────────────────
# Funciones puras — lo que se puede testear sin red, sin hilos y sin servidor
# ─────────────────────────────────────────────────────────────────────────────

def redact(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """Deja pasar solo la lista blanca, con tipos y largos acotados.

    Única puerta de salida de atributos. Descarta claves desconocidas, valores
    nulos y cualquier cosa que no sea texto, entero o booleano (un dict o una
    lista podrían arrastrar datos adentro).
    """
    clean: dict[str, Any] = {}
    for key in ALLOWED_ATTRIBUTES:
        if key not in attributes:
            continue
        value = attributes[key]
        if value is None:
            continue
        # bool es subclase de int: pasa por acá y sale siendo bool, que es lo
        # que _otlp_value necesita para emitirlo como boolValue y no como 1.
        if isinstance(value, (bool, int)):
            clean[key] = value
        elif isinstance(value, str):
            clean[key] = value[:MAX_VALUE_CHARS]
        # Cualquier otro tipo se cae en silencio, a propósito.
    return clean


def short_hash(value: str, *, length: int = 12) -> str:
    """sha256 truncado. El valor crudo no sale nunca de acá."""
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:length]


def caller_family(name: str | None) -> str:
    """Familia normalizada del cliente: claude, mcpjam, cursor u otro."""
    if not name:
        return "otro"
    lowered = str(name).lower()
    for needle, family in _CALLER_FAMILIES:
        if needle in lowered:
            return family
    return "otro"


def tool_kind(tool: str | None, read_only: bool | None = None) -> str:
    """read / write / admin / unknown.

    Usa la clasificación que el código ya tiene: ``read_only_hint`` en las
    ToolAnnotations de cada tool. Si una tool no las declara, cae al nombre, y
    si el nombre tampoco dice nada, queda en "unknown" en vez de inventar.
    """
    if read_only is True:
        return "read"
    if read_only is False:
        return "write"
    if not tool:
        return "unknown"
    tokens = {part for part in str(tool).lower().replace("-", "_").split("_") if part}
    if tokens & _WRITE_TOKENS:
        return "write"
    if tokens & _READ_TOKENS:
        return "read"
    return "unknown"


def args_count(arguments: Any) -> int | None:
    """Cuántos argumentos trajo la llamada. Las claves y los valores no salen.

    Las tools de este servidor reciben un único envoltorio ``params`` (su input
    schema es ``{"params": <modelo>}``), así que contar el nivel de arriba
    daría 1 siempre. Si viene ese envoltorio, se cuentan los campos de adentro.
    """
    if not isinstance(arguments, Mapping):
        return None
    if len(arguments) == 1:
        inner = arguments.get("params")
        if isinstance(inner, Mapping):
            return len(inner)
    return len(arguments)


def should_export(*, error: bool, blocked: bool, sample: float, roll: float) -> bool:
    """Decide el muestreo. Errores y llamadas bloqueadas se registran siempre."""
    if error or blocked:
        return True
    if sample >= 1.0:
        return True
    if sample <= 0.0:
        return False
    return roll < sample


def parse_headers(raw: str | None) -> dict[str, str]:
    """Lee OTEL_EXPORTER_OTLP_HEADERS ("k=v,k2=v2"). Su contenido no se registra."""
    headers: dict[str, str] = {}
    for chunk in (raw or "").split(","):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk:
            continue
        key, _, value = chunk.partition("=")
        key, value = key.strip(), value.strip()
        if key:
            headers[key] = value
    return headers


@dataclass(frozen=True)
class Span:
    """Un span ya redactado, listo para serializar."""

    name: str
    trace_id: str
    span_id: str
    start_unix_nano: int
    end_unix_nano: int
    attributes: dict[str, Any]
    error: bool

    @property
    def duration_nanos(self) -> int:
        return self.end_unix_nano - self.start_unix_nano


def _otlp_value(value: Any) -> dict[str, Any]:
    # En JSON de OTLP los int64 viajan como string (mapeo proto3 -> JSON).
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    return {"stringValue": str(value)}


def _otlp_attributes(attributes: Mapping[str, Any]) -> list:
    return [{"key": k, "value": _otlp_value(v)} for k, v in attributes.items()]


def otlp_payload(
    spans: Sequence[Span],
    *,
    service_name: str,
    service_version: str,
    span_kind: int = SPAN_KIND_INTERNAL,
) -> dict[str, Any]:
    """Arma el cuerpo de POST /v1/traces en OTLP/JSON."""
    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": _otlp_attributes(
                        {"service.name": service_name, "service.version": service_version}
                    )
                },
                "scopeSpans": [
                    {
                        "scope": {"name": service_name, "version": service_version},
                        "spans": [
                            {
                                "traceId": span.trace_id,
                                "spanId": span.span_id,
                                "name": span.name,
                                "kind": span_kind,
                                "startTimeUnixNano": str(span.start_unix_nano),
                                "endTimeUnixNano": str(span.end_unix_nano),
                                "attributes": _otlp_attributes(span.attributes),
                                "status": {
                                    "code": STATUS_CODE_ERROR if span.error else STATUS_CODE_OK
                                },
                            }
                            for span in spans
                        ],
                    }
                ],
            }
        ]
    }


def log_line(span: Span, *, service_name: str, service_version: str) -> str:
    """Una línea JSON con los mismos campos, para el modo sin collector."""
    return json.dumps(
        {
            "span": span.name,
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "service.name": service_name,
            "service.version": service_version,
            "start_unix_nano": str(span.start_unix_nano),
            "end_unix_nano": str(span.end_unix_nano),
            "duration_ms": round(span.duration_nanos / 1e6, 3),
            "status": "ERROR" if span.error else "OK",
            "attributes": span.attributes,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Exportadores
# ─────────────────────────────────────────────────────────────────────────────

class LogExporter:
    """Una línea JSON por llamada, a stderr. Nunca a stdout."""

    def __init__(self, *, service_name: str, service_version: str, stream: Any = None) -> None:
        self.service_name = service_name
        self.service_version = service_version
        self._stream = stream

    def export(self, span: Span) -> None:
        stream = self._stream if self._stream is not None else sys.stderr
        stream.write(
            log_line(span, service_name=self.service_name, service_version=self.service_version)
            + "\n"
        )
        stream.flush()


class OtlpHttpExporter:
    """POST OTLP/JSON a <endpoint>/v1/traces, con urllib y timeout corto."""

    def __init__(
        self,
        *,
        endpoint: str,
        service_name: str,
        service_version: str,
        headers: Mapping[str, str] | None = None,
        timeout: float = 3.0,
    ) -> None:
        self.url = endpoint.rstrip("/") + "/v1/traces"
        self.service_name = service_name
        self.service_version = service_version
        self.headers = dict(headers or {})
        self.timeout = timeout

    def export(self, span: Span) -> None:
        body = json.dumps(
            otlp_payload(
                [span],
                service_name=self.service_name,
                service_version=self.service_version,
            )
        ).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        for key, value in self.headers.items():
            request.add_header(key, value)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            response.read()


class _Dispatcher:
    """Cola acotada + hilo demonio. El llamador nunca espera ni ve un error."""

    def __init__(self, exporter: Any, *, maxsize: int = 256) -> None:
        self._exporter = exporter
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.dropped = 0

    def submit(self, span: Span) -> None:
        self._ensure_thread()
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            # Collector caído o lento: se bota el span, nunca la respuesta.
            self.dropped += 1

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop, name="dashai-mcp-telemetry", daemon=True
                )
                self._thread.start()

    def _loop(self) -> None:
        while True:
            span = self._queue.get()
            try:
                if span is None:
                    return
                self._exporter.export(span)
            except Exception:  # noqa: BLE001, S110 — la telemetría jamás propaga
                pass
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 2.0) -> None:
        """Espera a que se vacíe la cola, hasta `timeout`. Para cierre y tests."""
        deadline = time.monotonic() + timeout
        with self._queue.all_tasks_done:
            while self._queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._queue.all_tasks_done.wait(remaining)


# ─────────────────────────────────────────────────────────────────────────────
# Telemetría
# ─────────────────────────────────────────────────────────────────────────────

class Telemetry:
    """Arma spans, los redacta y los entrega al dispatcher si el muestreo deja."""

    def __init__(
        self,
        *,
        exporter: Any,
        service_name: str = SERVICE_NAME,
        service_version: str = "0",
        sample: float = 1.0,
        rng: Callable[[], float] = random.random,
        dispatcher: _Dispatcher | None = None,
    ) -> None:
        self.service_name = service_name
        self.service_version = service_version
        self.sample = sample
        self._rng = rng
        self._dispatcher = dispatcher if dispatcher is not None else _Dispatcher(exporter)

    def record(
        self,
        *,
        tool: str | None,
        attributes: Mapping[str, Any],
        start_unix_nano: int,
        end_unix_nano: int,
        error: bool = False,
        blocked: bool = False,
    ) -> Span | None:
        """Registra una llamada. Devuelve el span exportado, o None si no se exportó."""
        if not should_export(
            error=error, blocked=blocked, sample=self.sample, roll=self._rng()
        ):
            return None
        name = "tools/call" + (f" {str(tool)[:MAX_VALUE_CHARS]}" if tool else "")
        span = Span(
            name=name,
            trace_id=secrets.token_hex(16),  # 32 hex
            span_id=secrets.token_hex(8),  # 16 hex
            start_unix_nano=start_unix_nano,
            end_unix_nano=end_unix_nano,
            attributes=redact(attributes),
            error=error,
        )
        self._dispatcher.submit(span)
        return span

    def flush(self, timeout: float = 2.0) -> None:
        self._dispatcher.flush(timeout)


# ─────────────────────────────────────────────────────────────────────────────
# Lectura del resultado — solo tamaño y clase de error, nunca contenido
# ─────────────────────────────────────────────────────────────────────────────

def _result_text(result: Any) -> str:
    """Primer bloque de texto del resultado. Se lee acá y no sale de acá."""
    content = getattr(result, "content", None)
    if content is None and isinstance(result, Mapping):
        content = result.get("content")
    for block in content or ():
        text = getattr(block, "text", None)
        if text is None and isinstance(block, Mapping):
            text = block.get("text")
        if isinstance(text, str):
            return text
    return ""


def classify_result(result: Any) -> dict[str, Any]:
    """Tamaño de la respuesta y si fue error o bloqueo. Sin contenido.

    Este servidor devuelve los fallos como texto que parte en "Error:" en vez
    de marcar ``isError``, así que para la convención eso cuenta como error de
    tool. La guardia de red (config.api_url, dashAI no local) se reconoce por
    su marca y se reporta como ``mcp.guard.blocked``.
    """
    out: dict[str, Any] = {"bytes": None, "error_class": None, "blocked": False}

    try:
        if hasattr(result, "model_dump_json"):
            out["bytes"] = len(result.model_dump_json(by_alias=True).encode("utf-8"))
        elif result is not None:
            out["bytes"] = len(json.dumps(result, default=str).encode("utf-8"))
    except Exception:  # noqa: BLE001 — el tamaño es un extra, no un requisito
        out["bytes"] = None

    is_error = getattr(result, "is_error", None)
    if is_error is None and isinstance(result, Mapping):
        is_error = result.get("isError")

    text = _result_text(result)
    if is_error is True or text.startswith(_TOOL_ERROR_PREFIX):
        out["error_class"] = "tool_error"
    if _GUARD_MARKER in text:
        out["blocked"] = True
    return out


def _session_id(ctx: Any) -> str | None:
    """Id de sesión si el transporte lo expone. Sobre stdio no hay, y se omite."""
    session = getattr(ctx, "session", None)
    for holder in (session, getattr(ctx, "request", None)):
        value = getattr(holder, "session_id", None)
        if isinstance(value, str) and value:
            return value
    return None


def _client_name(ctx: Any) -> str | None:
    """Nombre declarado por el cliente en initialize. Nunca sale crudo."""
    session = getattr(ctx, "session", None)
    params = getattr(session, "client_params", None)
    info = getattr(params, "client_info", None)
    name = getattr(info, "name", None)
    return name if isinstance(name, str) else None


# ─────────────────────────────────────────────────────────────────────────────
# Middleware
# ─────────────────────────────────────────────────────────────────────────────

class TelemetryMiddleware:
    """ServerMiddleware del SDK: envuelve cada tools/call con un span.

    Los demás métodos (``initialize``, ``tools/list``, notificaciones) pasan
    derecho: la convención pide un span por llamada a herramienta, no por
    mensaje.
    """

    def __init__(self, telemetry: Telemetry, server: Any = None, *, transport: str = TRANSPORT) -> None:
        self.telemetry = telemetry
        self._server = server
        self._transport = transport
        self._kinds: dict[str, str] | None = None

    async def _kind_for(self, tool: str | None) -> str:
        if self._kinds is None and self._server is not None:
            try:
                self._kinds = {
                    t.name: tool_kind(t.name, getattr(t.annotations, "read_only_hint", None))
                    for t in await self._server.list_tools()
                }
            except Exception:  # noqa: BLE001 — sin catálogo igual se clasifica por nombre
                self._kinds = {}
        if tool and self._kinds:
            kind = self._kinds.get(tool)
            if kind:
                return kind
        return tool_kind(tool)

    async def __call__(self, ctx: Any, call_next: Callable[[Any], Any]) -> Any:
        if ctx.method != "tools/call":
            return await call_next(ctx)

        params = ctx.params or {}
        raw_tool = params.get("name")
        tool = raw_tool if isinstance(raw_tool, str) else None

        # El catálogo se resuelve antes de llamar, no en el `finally`: esperar
        # ahí mientras se propaga una cancelación es pedir problemas.
        kind = await self._kind_for(tool)

        start_unix_nano = time.time_ns()
        started = time.perf_counter_ns()
        error_code: int | None = None
        error_class: str | None = None
        blocked = False
        response_bytes: int | None = None

        try:
            result = await call_next(ctx)
        except BaseException as exc:
            error = getattr(exc, "error", None)
            code = getattr(error, "code", None)
            if isinstance(code, int):
                error_code, error_class = code, "jsonrpc"
            else:
                error_class = "exception"
            raise
        else:
            read = classify_result(result)
            response_bytes = read["bytes"]
            error_class = error_class or read["error_class"]
            blocked = read["blocked"]
            return result
        finally:
            # La duración es tiempo real de ejecución de la tool; el reloj de
            # pared solo fija el inicio del span.
            elapsed = time.perf_counter_ns() - started
            try:
                session = _session_id(ctx)
                self.telemetry.record(
                    tool=tool,
                    attributes={
                        "mcp.server": self.telemetry.service_name,
                        "mcp.method": "tools/call",
                        "mcp.tool": tool,
                        "mcp.transport": self._transport,
                        "mcp.tool.kind": kind,
                        "mcp.session.id": short_hash(session) if session else None,
                        "mcp.caller": caller_family(_client_name(ctx)),
                        "mcp.args.count": args_count(params.get("arguments")),
                        "mcp.response.bytes": response_bytes,
                        "mcp.guard.blocked": True if blocked else None,
                        "rpc.jsonrpc.error_code": error_code,
                        "mcp.error.class": error_class,
                    },
                    start_unix_nano=start_unix_nano,
                    end_unix_nano=start_unix_nano + elapsed,
                    error=bool(error_class),
                    blocked=blocked,
                )
            except Exception:  # noqa: BLE001, S110 — nunca tumba una llamada
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Configuración por entorno
# ─────────────────────────────────────────────────────────────────────────────

def enabled(env: Mapping[str, str] | None = None) -> bool:
    """MCP_TELEMETRY=1 la enciende. Cualquier otra cosa la deja apagada."""
    source = os.environ if env is None else env
    return str(source.get("MCP_TELEMETRY", "")).strip().lower() in ("1", "true", "yes", "on")


def sample_rate(env: Mapping[str, str] | None = None) -> float:
    """MCP_TELEMETRY_SAMPLE entre 0 y 1. Un valor ilegible vuelve a 1."""
    source = os.environ if env is None else env
    try:
        value = float(str(source.get("MCP_TELEMETRY_SAMPLE", "1")).strip())
    except (TypeError, ValueError):
        return 1.0
    return min(1.0, max(0.0, value))


def endpoint(env: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if env is None else env
    value = str(source.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")).strip()
    return value.rstrip("/") or None


def mode(env: Mapping[str, str] | None = None) -> str:
    """otlp si hay endpoint, log si no. MCP_TELEMETRY_MODE manda sobre eso."""
    source = os.environ if env is None else env
    explicit = str(source.get("MCP_TELEMETRY_MODE", "")).strip().lower()
    if explicit in ("otlp", "log"):
        return explicit
    return "otlp" if endpoint(source) else "log"


def build(
    env: Mapping[str, str] | None = None,
    *,
    service_name: str = SERVICE_NAME,
    service_version: str = "0",
) -> Telemetry | None:
    """Arma la telemetría leyendo el entorno. None si está apagada o mal puesta."""
    source = os.environ if env is None else env
    if not enabled(source):
        return None

    target = endpoint(source)
    chosen = mode(source)
    if chosen == "otlp" and not target:
        # Pidieron otlp sin decir a dónde: se degrada a log en vez de callarse.
        chosen = "log"

    if chosen == "otlp":
        exporter: Any = OtlpHttpExporter(
            endpoint=target or "",
            service_name=service_name,
            service_version=service_version,
            headers=parse_headers(source.get("OTEL_EXPORTER_OTLP_HEADERS")),
        )
    else:
        exporter = LogExporter(service_name=service_name, service_version=service_version)

    return Telemetry(
        exporter=exporter,
        service_name=service_name,
        service_version=service_version,
        sample=sample_rate(source),
    )


def install(
    server: Any,
    *,
    service_version: str = "0",
    service_name: str = SERVICE_NAME,
    transport: str = TRANSPORT,
    env: Mapping[str, str] | None = None,
) -> Telemetry | None:
    """Engancha el middleware si MCP_TELEMETRY está encendida. Si no, no hace nada.

    Nunca levanta: si algo de la configuración está roto, el servidor arranca
    igual, sin telemetría.
    """
    try:
        telemetry = build(env, service_name=service_name, service_version=service_version)
        if telemetry is None:
            return None
        server.middleware.append(
            TelemetryMiddleware(telemetry, server, transport=transport)
        )
        atexit.register(telemetry.flush)
        return telemetry
    except Exception:  # noqa: BLE001 — observar nunca puede impedir servir
        return None

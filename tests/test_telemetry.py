"""Tests de la telemetría por llamada.

Nada acá toca la red: el exportador OTLP se prueba con ``urlopen`` reemplazado
y el middleware con un contexto falso. Lo que se fija es lo que importa — que
apagada no haga nada, que la lista blanca no deje pasar nada de más, que el
formato OTLP sea válido y que un exportador caído no rompa ni demore la
respuesta.

La prueba end-to-end contra un collector real (local y falso) vive aparte, en
``scripts/smoke_telemetry.py``.
"""

import json
import threading
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent

from dashai_mcp import telemetry as tm

# ─────────────────────────────────────────────────────────────────────────────
# Dobles
# ─────────────────────────────────────────────────────────────────────────────

class CapturingExporter:
    """Guarda los spans en vez de mandarlos."""

    def __init__(self):
        self.spans = []

    def export(self, span):
        self.spans.append(span)


class BrokenExporter:
    """El collector está caído y revienta en cada intento."""

    def __init__(self):
        self.attempts = 0

    def export(self, span):
        self.attempts += 1
        raise RuntimeError("collector caído")


class SyncDispatcher:
    """Dispatcher sin hilo, para que los tests sean deterministas."""

    def __init__(self, exporter):
        self.exporter = exporter
        self.dropped = 0

    def submit(self, span):
        self.exporter.export(span)

    def flush(self, timeout=2.0):
        pass


def make_telemetry(exporter=None, *, sample=1.0, rng=lambda: 0.0, version="9.9.9"):
    exporter = exporter if exporter is not None else CapturingExporter()
    return tm.Telemetry(
        exporter=exporter,
        service_version=version,
        sample=sample,
        rng=rng,
        dispatcher=SyncDispatcher(exporter),
    )


def fake_ctx(
    *,
    method="tools/call",
    tool="dashai_list_datasets",
    arguments=None,
    client="claude-code",
    session_id=None,
):
    session = SimpleNamespace(
        client_params=SimpleNamespace(client_info=SimpleNamespace(name=client))
    )
    if session_id is not None:
        session.session_id = session_id
    params = {}
    if tool is not None:
        params["name"] = tool
    if arguments is not None:
        params["arguments"] = arguments
    return SimpleNamespace(method=method, params=params, request_id=1, session=session)


def text_result(text, *, is_error=False):
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)


async def run_middleware(middleware, ctx, result=None, raises=None):
    async def call_next(_ctx):
        if raises is not None:
            raise raises
        return result if result is not None else text_result('{"count": 0}')

    return await middleware(ctx, call_next)


# ─────────────────────────────────────────────────────────────────────────────
# Apagada por defecto
# ─────────────────────────────────────────────────────────────────────────────

def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MCP_TELEMETRY", raising=False)
    assert tm.enabled() is False
    assert tm.build() is None


@pytest.mark.parametrize("value", ["", "0", "no", "false", "off", "   "])
def test_only_an_explicit_flag_turns_it_on(monkeypatch, value):
    monkeypatch.setenv("MCP_TELEMETRY", value)
    assert tm.enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "YES", "On"])
def test_the_flag_accepts_the_usual_spellings(monkeypatch, value):
    monkeypatch.setenv("MCP_TELEMETRY", value)
    assert tm.enabled() is True


def test_install_does_nothing_while_the_flag_is_off():
    """Apagada: ni middleware, ni hilos, ni red."""
    server = SimpleNamespace(middleware=[])
    before = threading.active_count()

    assert tm.install(server, env={}) is None

    assert server.middleware == []
    assert threading.active_count() == before


def test_install_hooks_exactly_one_middleware():
    server = SimpleNamespace(middleware=["ya-estaba"])
    out = tm.install(server, env={"MCP_TELEMETRY": "1"}, service_version="0.3.2")

    assert out is not None
    assert len(server.middleware) == 2
    assert isinstance(server.middleware[-1], tm.TelemetryMiddleware)


def test_install_never_raises_on_a_broken_server():
    """Observar no puede impedir servir."""
    assert tm.install(object(), env={"MCP_TELEMETRY": "1"}) is None


# ─────────────────────────────────────────────────────────────────────────────
# Redacción: lista blanca, deny-by-default
# ─────────────────────────────────────────────────────────────────────────────

def test_redact_drops_everything_outside_the_whitelist():
    out = tm.redact(
        {
            "mcp.tool": "dashai_predict",
            "mcp.args.count": 2,
            # Todo lo de abajo es exactamente lo que no puede salir.
            "mcp.args": {"dataset_id": 7, "email": "alguien@ejemplo.cl"},
            "mcp.response.body": '{"rows": [["alice@x", "Placed"]]}',
            "http.request.header.authorization": "Bearer secreto",
            "client.address": "192.168.1.14",
            "file.path": "/home/map/predictions/abc",
            "error.message": "No response from dashAI at http://localhost:8000",
            "db.statement": "SELECT * FROM clientes",
        }
    )

    assert out == {"mcp.tool": "dashai_predict", "mcp.args.count": 2}
    dumped = json.dumps(out)
    for leak in ("alguien@", "Bearer", "192.168", "/home/map", "SELECT", "rows"):
        assert leak not in dumped


def test_redact_is_the_only_gate_the_whitelist_has():
    """Si mañana alguien agrega un atributo arriba, igual se cae acá."""
    noisy = {key: "x" for key in tm.ALLOWED_ATTRIBUTES}
    noisy["mcp.tool.arguments"] = {"secreto": 1}
    noisy["un.atributo.nuevo"] = "inventado"

    out = tm.redact(noisy)
    assert set(out) == set(tm.ALLOWED_ATTRIBUTES)


def test_redact_refuses_values_that_could_carry_data_inside():
    out = tm.redact(
        {
            "mcp.tool": ["dashai_predict", {"dataset_id": 3}],
            "mcp.args.count": {"dataset_id": 3},
            "mcp.caller": None,
            "mcp.guard.blocked": True,
        }
    )
    assert out == {"mcp.guard.blocked": True}


def test_redact_caps_the_length_of_strings():
    out = tm.redact({"mcp.tool": "t" * 5000})
    assert len(out["mcp.tool"]) == tm.MAX_VALUE_CHARS


def test_redact_keeps_booleans_as_booleans():
    """bool es subclase de int: si se confunde el orden, sale 1 en vez de true."""
    out = tm.redact({"mcp.guard.blocked": False, "mcp.args.count": 0})
    assert out["mcp.guard.blocked"] is False
    assert out["mcp.args.count"] == 0


# ─────────────────────────────────────────────────────────────────────────────
# Piezas puras
# ─────────────────────────────────────────────────────────────────────────────

def test_session_id_is_hashed_never_raw():
    raw = "sesion-de-un-cliente-real-123"
    out = tm.short_hash(raw)
    assert len(out) == 12
    assert all(c in "0123456789abcdef" for c in out)
    assert raw not in out
    assert tm.short_hash(raw) == out  # estable


@pytest.mark.parametrize(
    "name,family",
    [
        ("claude-code", "claude"),
        ("Claude Desktop", "claude"),
        ("mcpjam-inspector", "mcpjam"),
        ("Cursor", "cursor"),
        ("algun-cliente-raro/1.2.3 (Mozilla)", "otro"),
        (None, "otro"),
        ("", "otro"),
    ],
)
def test_caller_is_a_family_not_a_user_agent(name, family):
    assert tm.caller_family(name) == family


@pytest.mark.parametrize(
    "tool,read_only,kind",
    [
        ("dashai_train_model", False, "write"),
        ("dashai_predict", False, "write"),
        ("dashai_list_datasets", True, "read"),
        ("dashai_get_run", True, "read"),
        # Sin annotations, el nombre decide.
        ("dashai_upload_dataset", None, "write"),
        ("dashai_delete_dataset", None, "write"),
        ("dashai_list_runs", None, "read"),
        ("dashai_server_info", None, "read"),
        # Y si el nombre tampoco dice nada, no se inventa.
        ("dashai_zarandajas", None, "unknown"),
        (None, None, "unknown"),
    ],
)
def test_tool_kind_classification(tool, read_only, kind):
    assert tm.tool_kind(tool, read_only) == kind


def test_args_count_counts_without_naming():
    # Las tools de este servidor reciben el envoltorio `params`.
    assert tm.args_count({"params": {"dataset_id": 7, "include_sample": True}}) == 2
    assert tm.args_count({"params": {}}) == 0
    assert tm.args_count({"a": 1, "b": 2}) == 2
    assert tm.args_count(None) is None
    assert tm.args_count("no es un mapa") is None


@pytest.mark.parametrize(
    "error,blocked,sample,roll,expected",
    [
        (False, False, 1.0, 0.99, True),
        (False, False, 0.0, 0.0, False),
        (False, False, 0.5, 0.49, True),
        (False, False, 0.5, 0.51, False),
        # Errores y bloqueos se registran siempre, aunque el muestreo sea 0.
        (True, False, 0.0, 0.99, True),
        (False, True, 0.0, 0.99, True),
    ],
)
def test_sampling(error, blocked, sample, roll, expected):
    assert tm.should_export(error=error, blocked=blocked, sample=sample, roll=roll) is expected


def test_sample_rate_is_clamped_and_survives_garbage():
    assert tm.sample_rate({"MCP_TELEMETRY_SAMPLE": "0.25"}) == 0.25
    assert tm.sample_rate({"MCP_TELEMETRY_SAMPLE": "7"}) == 1.0
    assert tm.sample_rate({"MCP_TELEMETRY_SAMPLE": "-3"}) == 0.0
    assert tm.sample_rate({"MCP_TELEMETRY_SAMPLE": "ñ"}) == 1.0
    assert tm.sample_rate({}) == 1.0


def test_mode_defaults_to_otlp_only_when_there_is_an_endpoint():
    assert tm.mode({}) == "log"
    assert tm.mode({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:4318"}) == "otlp"
    assert tm.mode({"MCP_TELEMETRY_MODE": "log", "OTEL_EXPORTER_OTLP_ENDPOINT": "x"}) == "log"
    assert tm.mode({"MCP_TELEMETRY_MODE": "tonterias"}) == "log"


def test_otlp_without_an_endpoint_degrades_to_log():
    built = tm.build({"MCP_TELEMETRY": "1", "MCP_TELEMETRY_MODE": "otlp"})
    assert isinstance(built._dispatcher._exporter, tm.LogExporter)


def test_headers_are_parsed_but_never_logged():
    assert tm.parse_headers("x-api-key=secreto,x-scope=mcp") == {
        "x-api-key": "secreto",
        "x-scope": "mcp",
    }
    assert tm.parse_headers("") == {}
    assert tm.parse_headers(None) == {}
    assert tm.parse_headers("basura-sin-igual") == {}


# ─────────────────────────────────────────────────────────────────────────────
# Formato OTLP
# ─────────────────────────────────────────────────────────────────────────────

def test_otlp_payload_is_well_formed():
    span = tm.Span(
        name="tools/call dashai_list_datasets",
        trace_id="a" * 32,
        span_id="b" * 16,
        start_unix_nano=1_700_000_000_000_000_000,
        end_unix_nano=1_700_000_000_123_000_000,
        attributes={"mcp.tool": "dashai_list_datasets", "mcp.args.count": 1, "mcp.guard.blocked": False},
        error=False,
    )
    payload = tm.otlp_payload([span], service_name="dashai-mcp", service_version="0.3.2")

    # Serializable tal cual: es lo que viaja en el POST.
    assert json.loads(json.dumps(payload)) == payload

    resource = payload["resourceSpans"][0]
    attrs = {a["key"]: a["value"] for a in resource["resource"]["attributes"]}
    assert attrs["service.name"] == {"stringValue": "dashai-mcp"}
    assert attrs["service.version"] == {"stringValue": "0.3.2"}

    out = resource["scopeSpans"][0]["spans"][0]
    assert out["name"] == "tools/call dashai_list_datasets"
    assert len(out["traceId"]) == 32 and len(out["spanId"]) == 16
    # Los uint64 viajan como string en el mapeo proto3 -> JSON.
    assert out["startTimeUnixNano"] == "1700000000000000000"
    assert isinstance(out["endTimeUnixNano"], str)
    assert out["kind"] == tm.SPAN_KIND_INTERNAL
    assert out["status"] == {"code": tm.STATUS_CODE_OK}

    span_attrs = {a["key"]: a["value"] for a in out["attributes"]}
    assert span_attrs["mcp.args.count"] == {"intValue": "1"}
    assert span_attrs["mcp.guard.blocked"] == {"boolValue": False}


def test_an_error_span_carries_the_error_status():
    span = tm.Span(
        name="tools/call dashai_predict",
        trace_id="c" * 32,
        span_id="d" * 16,
        start_unix_nano=1,
        end_unix_nano=2,
        attributes={},
        error=True,
    )
    payload = tm.otlp_payload([span], service_name="dashai-mcp", service_version="0.3.2")
    out = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert out["status"] == {"code": tm.STATUS_CODE_ERROR}


def test_ids_are_hex_of_the_right_length_and_do_not_repeat():
    telemetry = make_telemetry()
    spans = [
        telemetry.record(tool="t", attributes={}, start_unix_nano=1, end_unix_nano=2)
        for _ in range(5)
    ]
    for span in spans:
        assert len(span.trace_id) == 32 and len(span.span_id) == 16
        int(span.trace_id, 16)
        int(span.span_id, 16)
    assert len({s.trace_id for s in spans}) == 5


def test_log_mode_writes_one_json_line_to_stderr(capsys):
    exporter = tm.LogExporter(service_name="dashai-mcp", service_version="0.3.2")
    exporter.export(
        tm.Span(
            name="tools/call dashai_get_run",
            trace_id="e" * 32,
            span_id="f" * 16,
            start_unix_nano=1_700_000_000_000_000_000,
            end_unix_nano=1_700_000_000_500_000_000,
            attributes={"mcp.tool": "dashai_get_run"},
            error=False,
        )
    )

    captured = capsys.readouterr()
    # stdio habla JSON-RPC por stdout: una línea de telemetría ahí rompe todo.
    assert captured.out == ""
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["span"] == "tools/call dashai_get_run"
    assert record["status"] == "OK"
    assert record["duration_ms"] == 500.0
    assert record["start_unix_nano"] == "1700000000000000000"
    assert record["attributes"] == {"mcp.tool": "dashai_get_run"}


# ─────────────────────────────────────────────────────────────────────────────
# El exportador no puede romper ni demorar nada
# ─────────────────────────────────────────────────────────────────────────────

def test_a_failing_exporter_does_not_propagate():
    broken = BrokenExporter()
    telemetry = tm.Telemetry(exporter=broken, service_version="0.3.2")

    span = telemetry.record(tool="dashai_get_run", attributes={}, start_unix_nano=1, end_unix_nano=2)
    telemetry.flush(timeout=2.0)

    assert span is not None, "el span se arma igual: el fallo es del transporte"
    assert broken.attempts == 1


def test_a_full_queue_drops_spans_instead_of_blocking():
    """Collector lento: se pierde telemetría, nunca la respuesta."""
    released = threading.Event()

    class StuckExporter:
        def export(self, span):
            released.wait(timeout=5)

    dispatcher = tm._Dispatcher(StuckExporter(), maxsize=2)
    try:
        for _ in range(50):
            dispatcher.submit(
                tm.Span(
                    name="tools/call t",
                    trace_id="a" * 32,
                    span_id="b" * 16,
                    start_unix_nano=1,
                    end_unix_nano=2,
                    attributes={},
                    error=False,
                )
            )
        assert dispatcher.dropped > 0
    finally:
        released.set()


def test_the_otlp_exporter_posts_json_to_v1_traces(monkeypatch):
    """Sin red: se intercepta urlopen y se mira lo que habría viajado."""
    sent = {}

    class FakeResponse:
        def read(self):
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        sent["url"] = request.full_url
        sent["body"] = json.loads(request.data)
        sent["headers"] = dict(request.header_items())
        sent["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(tm.urllib.request, "urlopen", fake_urlopen)

    exporter = tm.OtlpHttpExporter(
        endpoint="http://127.0.0.1:4318/",
        service_name="dashai-mcp",
        service_version="0.3.2",
        headers={"x-api-key": "secreto"},
    )
    exporter.export(
        tm.Span(
            name="tools/call dashai_list_runs",
            trace_id="1" * 32,
            span_id="2" * 16,
            start_unix_nano=1,
            end_unix_nano=2,
            attributes={"mcp.tool": "dashai_list_runs"},
            error=False,
        )
    )

    assert sent["url"] == "http://127.0.0.1:4318/v1/traces"
    assert sent["headers"]["Content-type"] == "application/json"
    assert sent["headers"]["X-api-key"] == "secreto"
    assert sent["timeout"] == 3.0
    span = sent["body"]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["name"] == "tools/call dashai_list_runs"


# ─────────────────────────────────────────────────────────────────────────────
# El middleware, con un contexto falso
# ─────────────────────────────────────────────────────────────────────────────

async def test_a_tool_call_produces_one_span_with_the_expected_attributes():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    out = await run_middleware(
        middleware,
        fake_ctx(arguments={"params": {"limit": 50}}, session_id="sesion-cruda-123"),
        result=text_result('{"count": 2, "datasets": []}'),
    )

    assert out is not None, "el resultado de la tool pasa intacto"
    assert len(exporter.spans) == 1
    span = exporter.spans[0]
    assert span.name == "tools/call dashai_list_datasets"
    assert span.error is False
    assert span.attributes == {
        "mcp.server": "dashai-mcp",
        "mcp.method": "tools/call",
        "mcp.tool": "dashai_list_datasets",
        "mcp.transport": "stdio",
        "mcp.tool.kind": "read",
        "mcp.session.id": tm.short_hash("sesion-cruda-123"),
        "mcp.caller": "claude",
        "mcp.args.count": 1,
        "mcp.response.bytes": span.attributes["mcp.response.bytes"],
    }
    assert isinstance(span.attributes["mcp.response.bytes"], int)
    assert span.duration_nanos >= 0


async def test_the_span_carries_no_argument_values_and_no_response_content():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    await run_middleware(
        middleware,
        fake_ctx(
            tool="dashai_describe_dataset",
            arguments={"params": {"dataset_id": 424242, "include_sample": True}},
        ),
        result=text_result('{"sample": [["alice@ejemplo.cl", "Placed"]]}'),
    )

    dumped = json.dumps(exporter.spans[0].attributes)
    for leak in ("424242", "dataset_id", "include_sample", "alice@", "Placed", "sample"):
        assert leak not in dumped, f"se filtró {leak!r}"


async def test_other_methods_do_not_produce_a_span():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    for method in ("initialize", "tools/list", "notifications/initialized", "ping"):
        await run_middleware(middleware, fake_ctx(method=method, tool=None))

    assert exporter.spans == []


async def test_a_tool_error_is_an_error_span():
    """Este servidor devuelve los fallos como texto "Error: ...", no con isError."""
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    await run_middleware(
        middleware,
        fake_ctx(tool="dashai_get_run"),
        result=text_result("Error: dashAI could not find the resource (run 9 does not exist)."),
    )

    span = exporter.spans[0]
    assert span.error is True
    assert span.attributes["mcp.error.class"] == "tool_error"
    # El mensaje en sí no viaja.
    assert "does not exist" not in json.dumps(span.attributes)


async def test_is_error_is_honoured_too():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    await run_middleware(
        middleware,
        fake_ctx(),
        result=text_result("lo que sea", is_error=True),
    )
    assert exporter.spans[0].attributes["mcp.error.class"] == "tool_error"


async def test_a_blocked_call_is_flagged_and_always_recorded():
    """La guardia de red de config.api_url, con el muestreo en 0."""
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter, sample=0.0, rng=lambda: 0.99))

    await run_middleware(
        middleware,
        fake_ctx(tool="dashai_server_info"),
        result=text_result(
            "Error: DASHAI_BASE_URL points to 'ml.example.com', which is not local... "
            "enable it explicitly with DASHAI_ALLOW_REMOTE=1."
        ),
    )

    assert len(exporter.spans) == 1, "una llamada bloqueada se registra siempre"
    span = exporter.spans[0]
    assert span.attributes["mcp.guard.blocked"] is True
    assert span.error is True
    assert "ml.example.com" not in json.dumps(span.attributes)


async def test_sampling_drops_ordinary_calls_but_never_errors():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter, sample=0.0, rng=lambda: 0.0))

    await run_middleware(middleware, fake_ctx(), result=text_result("ok"))
    assert exporter.spans == []

    await run_middleware(middleware, fake_ctx(), result=text_result("Error: se cayó"))
    assert len(exporter.spans) == 1


async def test_a_jsonrpc_error_is_recorded_and_re_raised():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    with pytest.raises(MCPError):
        await run_middleware(
            middleware,
            fake_ctx(tool="dashai_inventada"),
            raises=MCPError(-32602, "Unknown tool: dashai_inventada"),
        )

    span = exporter.spans[0]
    assert span.error is True
    assert span.attributes["rpc.jsonrpc.error_code"] == -32602
    assert span.attributes["mcp.error.class"] == "jsonrpc"
    assert "Unknown tool" not in json.dumps(span.attributes)


async def test_an_exception_is_recorded_and_re_raised():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    with pytest.raises(ZeroDivisionError):
        await run_middleware(middleware, fake_ctx(), raises=ZeroDivisionError("boom"))

    span = exporter.spans[0]
    assert span.error is True
    assert span.attributes["mcp.error.class"] == "exception"
    assert "boom" not in json.dumps(span.attributes)
    assert "ZeroDivisionError" not in json.dumps(span.attributes)


async def test_a_broken_telemetry_does_not_break_the_tool_call():
    """Si la telemetría misma falla, la respuesta sale igual."""

    class ExplodingTelemetry:
        service_name = "dashai-mcp"

        def record(self, **kwargs):
            raise RuntimeError("telemetría rota")

    middleware = tm.TelemetryMiddleware(ExplodingTelemetry())
    out = await run_middleware(middleware, fake_ctx(), result=text_result("intacto"))
    assert out.content[0].text == "intacto"


async def test_the_kind_comes_from_the_real_tool_annotations():
    """La clasificación sale de read_only_hint, que el servidor ya declara."""
    from dashai_mcp.server import mcp

    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter), mcp)

    await run_middleware(middleware, fake_ctx(tool="dashai_train_model"))
    await run_middleware(middleware, fake_ctx(tool="dashai_predict"))
    await run_middleware(middleware, fake_ctx(tool="dashai_list_datasets"))
    await run_middleware(middleware, fake_ctx(tool="dashai_server_info"))

    assert [s.attributes["mcp.tool.kind"] for s in exporter.spans] == [
        "write",
        "write",
        "read",
        "read",
    ]


async def test_an_unknown_client_is_otro_and_a_missing_session_is_omitted():
    exporter = CapturingExporter()
    middleware = tm.TelemetryMiddleware(make_telemetry(exporter))

    await run_middleware(middleware, fake_ctx(client="un-cliente-cualquiera/9.9"))

    span = exporter.spans[0]
    assert span.attributes["mcp.caller"] == "otro"
    # Sobre stdio no hay id de sesión: el atributo no se inventa.
    assert "mcp.session.id" not in span.attributes


# ─────────────────────────────────────────────────────────────────────────────
# El servidor sin telemetría es el de siempre
# ─────────────────────────────────────────────────────────────────────────────

def test_the_module_does_not_need_opentelemetry():
    """El paquete funciona idéntico sin librerías de telemetría instaladas."""
    import inspect

    source = inspect.getsource(tm)
    assert "import opentelemetry" not in source
    assert "from opentelemetry" not in source


def test_server_main_installs_telemetry_behind_the_flag(monkeypatch):
    from dashai_mcp import server as server_module

    seen = {}
    monkeypatch.setattr(server_module.mcp, "run", lambda **kw: seen.update(kw))
    monkeypatch.delenv("MCP_TELEMETRY", raising=False)
    before = len(server_module.mcp.middleware)

    server_module.main()

    assert seen == {"transport": "stdio"}
    assert len(server_module.mcp.middleware) == before, "apagada no engancha nada"

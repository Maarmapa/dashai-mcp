# dashai-mcp

<!-- mcp-name: io.github.Maarmapa/dashai-mcp -->

An [MCP](https://modelcontextprotocol.io) server for **[dashAI](https://github.com/DashAISoftware/DashAI)**, the open source Machine Learning workbench led by the University of Chile (FCFM), built by students of DCC UChile and UTFSM, with CENIA and IMFD.

> **Unofficial and independent.** This is a third-party project. It is not
> affiliated with, endorsed by, or maintained by the dashAI project or the
> institutions that develop it.

It gives an agent the same surface dashAI gives a person through its GUI: look at datasets, see which models are available, train, follow queued work, and read the metrics.

```
"Train a random forest on dataset 3 predicting 'species' and tell me the F1"
```

## Status

**v0.3.2 — for dashAI 0.11.0.** `dashai_train_model` sends `column_roles` and
`evaluation_strategy`, which that release requires, and it no longer sends
`input_columns` / `output_columns` (`ModelSessionParams` uses `extra=forbid`).
`dashai_server_info` reads `/api/v1/openapi.json` and reports
`compatibility.status` (`ok`, `mismatch`, or `unknown`).

**Older dashAI releases do not train with this package.**

| dashAI | What `POST /model-session/` expects | v0.3.2 |
|---|---|---|
| 0.9.7.post1 | `input_columns` / `output_columns`. No `evaluation_strategy`. v0.3.1 was verified end to end against this release. | Session body is rejected. Stay on **0.3.1**. |
| 0.10.0 | The old column fields, and `evaluation_strategy` is required. | Session body is rejected. There is no published package that trains against 0.10. |
| 0.11.0 | `column_roles` and `evaluation_strategy`. The old column fields are refused. | This is the release v0.3.2 speaks. |

Read tools (list, describe, job status, get run) keep the same GET paths.
The tables under this heading are the 0.9.7.post1 live runs. They are a
record of that release, not a 0.11.0 leaderboard.

Checked on 2026-12-14 against dashAI **0.11.0** from PyPI, in a scratch
data directory: `scripts/smoke_live.py --train` on the seeded `students`
dataset. `dashai_train_model` created the session, the run and the job;
the job finished; `dashai_predict` and `dashai_get_prediction` finished.
`dashai_server_info` reported `compatibility.status = ok`. That check
confirms the path. It is not a new leaderboard: the picker included
`exam_score`, which leaks `placement_status`.

### Live tabular run (seed `students`)

Public dashAI seed only. Target `placement_status` (~83% majority).  
`exam_score` was **left out** of the inputs (it leaks the label). Split 70/15/15. Goal metric: **BalancedAccuracy** — Accuracy and F1 on the majority class are traps.

| model | test BalancedAccuracy | test MCC | test F1 | test Accuracy |
|---|---:|---:|---:|---:|
| `DummyClassifier(most_frequent)` | 0.500 | 0.000 | **0.906** | 0.827 |
| `RandomForestClassifier` (`class_weight=balanced`, depth 8, 100 trees) | 0.851 | 0.591 | 0.900 | 0.845 |
| `LogisticRegression` (`class_weight=balanced`, L2) | **0.873** | **0.624** | 0.905 | 0.853 |

The dummy *wins F1* by always answering the majority class. The linear model beats the forest on the metrics that actually measure separation. Each row is its own 70/15/15 draw (not the same test rows) — still enough to stop treating the forest as the default. If a client reports only F1 here, it is lying.

`dashai_predict` on the finished forest run returned `prediction_id` and the job finished. That scores the **same seed dataset the model was trained on**, not a held-out file — do not read it as a generalization check. `dashai_get_prediction` returns `{n, n_classes, class_counts}` only.

### Live image run (seed `cifar10-subset`)

Public seed: 200 images, frog vs truck (100/100). `LeNet5ImageClassifier`, CPU, 32×32. Split 70/15/15 → **test n=30**. Chance is 0.5.

| run | shuffle/stratify | train BalAcc | val BalAcc | val MCC | test BalAcc | test MCC |
|---|---|---:|---:|---:|---:|---:|
| 10 epochs (poisoned) | off | 0.879* | 0.467* | 0.000 | 0.633* | 0.000 |
| 40 epochs (poisoned) | off | 0.950* | 0.733* | 0.000 | 0.867* | 0.000 |
| 40 epochs (`cifar10-lenet5-40ep-stratified`) | on | 1.000 | 0.767 | 0.544 | 0.900 | 0.816 |

\*Accuracy, not BalancedAccuracy — on the one-class val/test they collapse. Chance on this seed is **0.5**. Dummy tabular does not apply (image task).

The image *path* works. The *0.867 is not a result*: dashAI defaulted `shuffle=False`, so val/test were 30 trucks and zero frogs. MCC 0 is sklearn on a one-class split. After this server sent `shuffle=true` + `stratify=true`, both classes are in val/test and MCC is no longer 0. Train hits 1.0 (140 images memorized). Val 0.767 is the honest-ish number; test 0.900 is a 30-row lottery. Do not publish a leaderboard line.

Verifying against a live instance surfaced **gaps between dashAI's documentation
and its actual behaviour**. Each one has its own regression test. A sixth —
sequential splits with `shuffle=False` — only showed up live because MCC
came back 0 next to a moving Accuracy.
`dashai_predict` sending `run_id` to `PredictJob` — only showed up live
(`KeyError: 'prediction_id'`) because there was no predict test.

## Install

```bash
pip install dashai-mcp
# or: uv pip install dashai-mcp
```

In your MCP client configuration:

```json
{
  "mcpServers": {
    "dashai": {
      "command": "dashai-mcp"
    }
  }
}
```

dashAI has to be running separately (`dashai`, or the desktop app). It is looked up at `http://localhost:8000` by default. This server does not take an API token: dashAI's API has no user login. Do not paste secrets into these snippets. If a client template shows a token field, leave the placeholder `TU_TOKEN` and do not commit a real value.

## Claude Desktop extension (.mcpb) and Claude plugin

Two more ways to install, both described in [docs/USAGE.md](docs/USAGE.md):

- **Desktop extension (`.mcpb`).** `manifest.json` (MCPB manifest_version 0.4, `server.type: "uv"`) packs into a bundle you install in Claude Desktop by double-clicking it. uv resolves the Python dependencies for your platform from `pyproject.toml` and `uv.lock`. Build it with `npx @anthropic-ai/mcpb pack . dashai-mcp-0.3.2.mcpb`.
- **Claude plugin (`plugin/`).** Anthropic's directory no longer takes MCPB submissions; it lists local servers inside a plugin. `plugin/` runs the PyPI release pinned by `plugin/uv.lock`, with the `uv run --frozen` command the directory's checklist prescribes. `claude plugin validate ./plugin` passes.

Neither is listed in, or approved for, Anthropic's directory. Both are prepared for review.

## Instalar en tu cliente

Transporte de este paquete: **stdio**. No publica una URL. ChatGPT, en conectores y en Developer mode, solo acepta servidores remotos por HTTP. Para usarlo ahí hace falta un puente que exponga este proceso como Streamable HTTP, y una URL que tú controles. No hay URL remota en este repositorio. No apuntes `DASHAI_ALLOW_REMOTE=1` a un dashAI alcanzable desde internet: la API no autentica.

### Claude Code

```bash
claude mcp add --transport stdio --scope user dashai -- dashai-mcp
```

Para fijar el backend local:

```bash
claude mcp add --transport stdio --scope user -e DASHAI_BASE_URL=http://localhost:8000 dashai -- dashai-mcp
```

### Claude Desktop

Archivo `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`, Windows: `%APPDATA%\Claude\claude_desktop_config.json`). Reinicia la app completa después de guardarlo.

```json
{
  "mcpServers": {
    "dashai": {
      "command": "dashai-mcp",
      "args": [],
      "env": {
        "DASHAI_BASE_URL": "http://localhost:8000"
      }
    }
  }
}
```

### ChatGPT

No hay snippet de URL. Conectores y Developer mode hablan Streamable HTTP con un servidor remoto. Este paquete es solo stdio. Un puente (por ejemplo un proxy MCP en una máquina tuya) tendría esta forma, con una URL que el puente te dé. El placeholder no es una URL de este proyecto:

```json
{
  "mcpServers": {
    "dashai": {
      "type": "http",
      "url": "https://TU_PUENTE.example/mcp"
    }
  }
}
```

### Cursor

`.cursor/mcp.json` en el proyecto, o la config global de MCP:

```json
{
  "mcpServers": {
    "dashai": {
      "command": "dashai-mcp",
      "args": [],
      "env": {
        "DASHAI_BASE_URL": "http://localhost:8000"
      }
    }
  }
}
```

### Grok

En `~/.grok/config.toml`, o en `.grok/config.toml` del proyecto, para un agente que hable MCP. stdio:

```toml
[mcp_servers.dashai]
command = "dashai-mcp"
args = []
env = { DASHAI_BASE_URL = "http://localhost:8000" }
```

Streamable HTTP, solo si ya tienes un puente y una URL. Este paquete no la trae:

```toml
[mcp_servers.dashai]
url = "https://TU_PUENTE.example/mcp"
```

## Tools

| Tool | What it does |
|---|---|
| `dashai_server_info` | Is dashAI up? How many datasets and runs are there |
| `dashai_list_datasets` | Lists the loaded datasets |
| `dashai_describe_dataset` | Columns, types and a sample — all in one call |
| `dashai_list_components` | Available models, metrics, tasks and optimizers |
| `dashai_train_model` | **Trains.** Enqueues and returns `job_id` + `run_id` |
| `dashai_job_status` | Job progress: `not_started` / `started` / `finished` / `error` |
| `dashai_list_runs` | Recorded runs, for comparing models |
| `dashai_get_run` | Configuration and metrics of a run |
| `dashai_predict` | Predicts using the model of a finished run |
| `dashai_get_prediction` | Class counts of a finished prediction — **never the rows** |

## Six things dashAI's documentation (or defaults) get wrong

Found by running against a real instance. If you are writing a client for this
API, these will bite you:

| What the docs say | What the code does |
|---|---|
| `?select_types=["Model","Metric"]` | Must be **repeated parameters**: `?select_types=Model&select_types=Metric`. The JSON array returns 422. |
| `POST /job/` with a JSON body | It is **form data**, with `kwargs` serialized as a JSON string. Its own `openapi.json` declares no `requestBody` for that route, because the endpoint parses `request` by hand. |
| `splits` as an object | It travels as a **JSON string**: the Pydantic schema declares it `str`. |
| `optimize(model_class, search_space, X, y, n_trials)` | The real signature is `optimize(model, input_dataset, output_dataset, parameters, metric)`, and `model` is an **instance**, not a class. |
| Predict by `run_id` on the job | `PredictJob.run` requires `kwargs["prediction_id"]`. The GUI first `POST /predict/` (`{run_id, dataset_id}`) and only then enqueues. Sending `run_id` to the job raises `KeyError: 'prediction_id'`. |
| Split `shuffle` / `stratify` | `prepare_for_model_session` defaults both to **False**. On a class-sorted seed (`cifar10-subset` is 100 frog then 100 truck) a 70/15/15 cut puts val and test in **one class**. Accuracy still moves; sklearn's MCC is defined as 0. This server sends `shuffle=true` and, on classification tasks, `stratify=true`. |

The component registry also has **13 types**, not the four the documentation
suggests: `Task`, `GenerativeTask`, `Model`, `GenerativeModel`, `DataLoader`,
`DatasetSource`, `Metric`, `Optimizer`, `Job`, `LocalExplainer`,
`GlobalExplainer`, `Explorer`, `Converter`.

And `GET /run/{id}` returns `split_indexes` with the full list of indices: on a
10,000-row dataset that is **59 KB, 99% of the response**. This server replaces
it with the per-split counts, bringing the response down to ~1 KB.

## Three design decisions

### 1. Ten tools, not 142

dashAI exposes 142 REST endpoints. Generating one tool per endpoint is mechanical and it is a mistake: a model with 140 tools burns context reading the catalogue and chooses worse. These ten cover the actual working path.

### 2. `dashai_train_model` collapses three calls

In the raw API, training is a chained sequence:

```
POST /model-session/   → creates the experiment
POST /run/             → creates the run
POST /job/             → enqueues the ModelJob
```

With required fields the GUI fills in on its own and that are undocumented — `plot_history_path`, `plot_slice_path`, `plot_contour_path`, `plot_importance_path`. On top of that, **`splits` travels as a JSON string, not an object**, even though dashAI's documentation shows it as an object: the backend's Pydantic schema declares it `str`. That kind of detail is exactly what makes an agent fail against the raw API.

Here it is a single call, and it **does not block**: training can take hours, so it returns the `job_id` immediately and progress is polled with `dashai_job_status`.

`dashai_predict` does the same for the two-step GUI path: `POST /predict/` then `POST /job/` with `prediction_id`.

### 3. No tool deletes anything

dashAI's API has **no authentication** — checked endpoint by endpoint. That is coherent for something local-first, but it means there is no barrier between a misread sentence and an irreversible `DELETE /dataset/{id}`. Deleting is done from the GUI, looking at what is being deleted.

For the same reason, the server **refuses to point at a non-local host**:

```
DASHAI_BASE_URL points to 'ml.example.com', which is not local, and dashAI's API
has no authentication: exposing it to the network leaves the backend open to
anyone who can reach it.
```

This can be disabled on purpose with `DASHAI_ALLOW_REMOTE=1`, if the target is protected some other way.

## Configuration

| Variable | Default | What for |
|---|---|---|
| `DASHAI_BASE_URL` | `http://localhost:8000` | Where the backend is |
| `DASHAI_ALLOW_REMOTE` | *(no)* | Allow a non-local host (see above) |
| `DASHAI_TIMEOUT` | `30` | Seconds to wait per request |
| `MCP_TELEMETRY` | *(off)* | Telemetry, off unless set to `1` — see below |

`dashai_get_prediction` needs `pyarrow` in the MCP process to turn the Arrow file into class counts (`pip install 'dashai-mcp[counts]'`, or install the MCP into the same env as dashAI). Without it the tool still returns status and refuses to dump rows.

## Telemetría (opcional, apagada por defecto)

El servidor puede emitir **un span por cada `tools/call`**, hacia un collector
OTLP o a stderr como una línea JSON. Está **apagada**: sin `MCP_TELEMETRY=1` no
registra nada, no abre hilos y no toca la red.

| Variable | Default | Para qué |
|---|---|---|
| `MCP_TELEMETRY` | *(apagada)* | `1` la enciende. Nada más la enciende. |
| `MCP_TELEMETRY_SAMPLE` | `1` | Fracción 0–1. Los errores y las llamadas bloqueadas se registran **siempre**. |
| `MCP_TELEMETRY_MODE` | `otlp` si hay endpoint, si no `log` | `otlp` manda a un collector; `log` escribe una línea JSON por llamada a **stderr**. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | — | Base del collector; se le agrega `/v1/traces`. |
| `OTEL_EXPORTER_OTLP_HEADERS` | — | `k=v,k2=v2`, opcional. Su contenido no se registra. |

```bash
MCP_TELEMETRY=1 OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 dashai-mcp
```

**Qué se registra.** Nombre `tools/call <tool>`, kind `INTERNAL` (este servidor
es stdio), `service.name = dashai-mcp`, y nada más que estos atributos:

`mcp.server`, `mcp.method`, `mcp.tool`, `mcp.transport`, `mcp.tool.kind`
(`read` / `write`, tomado del `read_only_hint` que cada tool ya declara),
`mcp.session.id` (sha256 cortado a 12 hex, nunca el valor crudo), `mcp.caller`
(familia del cliente: `claude`, `mcpjam`, `cursor`, `otro`), `mcp.args.count`,
`mcp.response.bytes`, `mcp.guard.blocked`, `rpc.jsonrpc.error_code`,
`mcp.error.class`.

**Qué NO se registra.** Valores de argumentos, contenido de respuestas,
headers, rutas de archivo, mensajes de error libres. La lista de arriba es una
lista blanca con deny-by-default: la función `redact()` es la única salida y
descarta cualquier otra clave, con tests que lo fijan.

Dos invariantes: **nunca escribe en stdout** (ahí viaja el JSON-RPC; una línea
de telemetría rompe el protocolo) y **un fallo del exportador no cambia ni
retrasa la respuesta** — el span se encola y lo manda un hilo demonio aparte;
si el collector no está, se pierde el span, no la llamada.

No agrega dependencias: el exportador habla OTLP/HTTP en JSON con `urllib` de
la biblioteca estándar.

```bash
python scripts/smoke_telemetry.py   # end-to-end contra un collector local falso
```

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q
```

The tests stub the HTTP responses with `respx`: **they need neither a dashAI instance nor credentials**. They test the contract — which calls are made, in what order, with what body, and what the agent is told when something fails.

### Verifying against a live instance

A client tested only against stubs is a hypothesis. `scripts/smoke_live.py`
exercises every tool against a real running dashAI, through the same code
paths an agent uses:

```bash
python scripts/smoke_live.py            # read-only tools
python scripts/smoke_live.py --train    # + a real train -> predict loop
```

The `--train` loop creates a model session, a run and a prediction on the
target instance — point it at a scratch instance, not a production one. Exit
code 0 only if every exercised tool worked. This is how each release gets
verified; the version it was last run against is what
`dashai_server_info` reports under `compatibility.verified_against`.

### API compatibility check

dashAI exposes no version endpoint, so `dashai_server_info` reads the
instance's `openapi.json` and compares the API surface against what this
server actually calls: are the endpoints still there, and does
`POST /model-session/` require fields this server does not send? The verdict
comes back as `compatibility.status` — `ok`, `mismatch` (with the exact
differences named) or `unknown` (schema unreadable; everything else may
still work). On dashAI 0.11.0 the session requires `column_roles` and
`evaluation_strategy`; this server sends both. On 0.10.0 and 0.9.7.post1
the same check reports `mismatch`, because those releases still want
`input_columns` / `output_columns`.

## A note on the SDK

Requires the MCP Python SDK **2.x**. Version 2.0 removed `mcp.server.fastmcp`; it is now `mcp.server.mcpserver.MCPServer`, and annotations are `ToolAnnotations` objects instead of dictionaries. Most tutorials still show the 1.x API.

## Privacy Policy

dashai-mcp collects nothing and has no telemetry. It sends HTTP requests only to the dashAI backend you configure (`DASHAI_BASE_URL`, default `http://localhost:8000`) and refuses non-local hosts unless `DASHAI_ALLOW_REMOTE=1`. Tool results, including up to ~10 sample rows from `dashai_describe_dataset`, go to your MCP client. Full policy: [PRIVACY.md](PRIVACY.md).

## How this is built

AI-first: the maintainer works with coding agents and GenAI platforms (Claude and others) rather than hand-coding from scratch. Changes are verified with the unit tests in `tests/`, live smoke runs against a real dashAI (`scripts/smoke_live.py`), MCPJam evals (36/36 iterations across three of the maintainer's MCP servers on 2026-12-15, 12/12 for this one) and human review before merge.

## License

MIT, same as dashAI. See the note at the top on affiliation.

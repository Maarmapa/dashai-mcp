# Privacy policy: dashai-mcp

_Last updated: 2026-12-15. Applies to dashai-mcp 0.3.2 and the `.mcpb` bundle built from this repository._

dashai-mcp is an **unofficial, independent** local MCP server for
[dashAI](https://github.com/DashAISoftware/DashAI). It runs as a process on your
own computer and talks to your MCP client (for example Claude Desktop) over
**stdio**. The maintainer runs no server, service or database for it.

Everything below comes from reading this repository's source code
(`dashai_mcp/config.py`, `dashai_mcp/client.py`, `dashai_mcp/server.py`). If the
code and this page ever disagree, treat it as a bug and report it.

## What the server collects

**Nothing.** dashai-mcp has no accounts, analytics, telemetry, crash reporting,
advertising or tracking. It does not phone home and it does not check for
updates. Nothing is sent to the maintainer.

## Network connections it makes

The server makes HTTP requests to **one place only: the dashAI backend you
configure**, `DASHAI_BASE_URL`. The default is `http://localhost:8000`, a dashAI
instance on your own machine.

- If `DASHAI_BASE_URL` points to a host that is not local (`localhost`,
  `127.0.0.1`, `::1`, `0.0.0.0`), the server refuses to connect unless you
  explicitly set `DASHAI_ALLOW_REMOTE=1`. dashAI's API has no authentication,
  so this guard is a security control.
- No other host is contacted. The code has a single HTTP client
  (`httpx`, in `dashai_mcp/client.py`), and every URL it requests is built by
  `config.api_url()` on top of `DASHAI_BASE_URL`.

## What it sends to the dashAI backend

Only the parameters of the tool the AI client calls: dataset, run, job and
prediction ids, model/metric/task names, column names, split settings and
hyperparameters. Two tools create records **inside your dashAI instance**:
`dashai_train_model` (model session, run and training job) and `dashai_predict`
(prediction and job). No tool deletes anything.

## What it reads from your disk

`dashai_get_prediction` reads the prediction result file (Arrow format) at the
local path your dashAI backend reports for that prediction. It reads only the
output column and returns **aggregated class counts**, never individual rows.
The server writes no files.

## What goes to your AI client (and its model provider)

Tool results are returned to the MCP client that launched the server. If that
client is Claude, those results become part of your conversation and are
processed under the client's and the model provider's own terms and privacy
policy (for Claude: https://www.anthropic.com/legal/privacy). Results can include:

- dataset names, column names and types, and dataset statistics;
- **about 10 sample rows** from `dashai_describe_dataset`, unless called with
  `include_sample: false`;
- run configurations and metrics, job status and prediction class counts.

Do not load data into dashAI that you are not willing to share with your AI
client, or call `dashai_describe_dataset` with `include_sample: false`.

## Logs

The server does not keep its own log file. The HTTP library logs each request
line (method and URL on your dashAI backend, no bodies) to **stderr**. MCP
clients such as Claude Desktop may store a server's stderr in their local log
files on your computer.

## Retention

dashai-mcp keeps nothing between runs. Data you create through it (training
runs, predictions) stays in your dashAI instance until you remove it from
dashAI itself.

## Third parties

- **dashAI** (your local instance): stores datasets, runs and predictions on
  your machine. See the dashAI project for its own behavior.
- **Your MCP client / model provider**: receives tool results as described
  above.

The maintainer receives no data and shares nothing with anyone.

## Children

dashai-mcp is a developer tool and is not directed at children.

## Changes

Changes to this policy are committed to this file in the public repository, so
the full history is available in git.

## Contact

Open an issue: https://github.com/Maarmapa/dashai-mcp/issues

<!-- TODO(Map): add a support/privacy email address here before submitting. -->

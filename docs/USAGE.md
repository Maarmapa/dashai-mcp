# dashai-mcp: usage guide (Claude Desktop extension and pip/uvx)

dashai-mcp is an **unofficial, independent** local MCP server for
[dashAI](https://github.com/DashAISoftware/DashAI), the open source ML workbench.
It lets Claude (or any MCP client) look at your dashAI datasets, list models,
train, follow jobs, read metrics and get prediction class counts. It runs on
your machine over stdio and only talks to your local dashAI backend.

- Repository: https://github.com/Maarmapa/dashai-mcp
- Privacy policy: [PRIVACY.md](../PRIVACY.md)
- Support: https://github.com/Maarmapa/dashai-mcp/issues

## Requirements

1. **A running dashAI backend.** dashai-mcp does not include dashAI. This
   release targets **dashAI 0.11.0** (see the compatibility table in the
   [README](../README.md#status)). Install and start it:

   ```bash
   python3.12 -m venv venv-dashai
   venv-dashai/bin/pip install "dashai==0.11.0"
   venv-dashai/bin/DashAI --no-browser --no-tours
   ```

   The first start takes about 2 minutes. dashAI listens on
   `http://localhost:8000`. It is ready when
   `curl -s http://localhost:8000/api/v1/dataset/` returns JSON.
2. **For the Claude Desktop extension (.mcpb):** Claude Desktop on macOS or
   Windows. The bundle uses the MCPB `uv` server type (manifest_version 0.4):
   the Python dependencies (`mcp`, `httpx`, `pydantic`) are resolved by uv for
   your platform from `pyproject.toml` and `uv.lock`, not shipped pre-compiled.
   pydantic-core is a compiled wheel, so the older `python` server type with
   bundled `server/lib` would only work on the platform it was built on. The
   MCPB project's uv example says Claude Desktop manages Python and the
   dependencies for uv extensions. If your Claude Desktop reports that uv is
   missing, install [uv](https://docs.astral.sh/uv/).
3. **For the Claude plugin (`plugin/`):** [uv](https://docs.astral.sh/uv/) on
   your PATH and Python 3.10 or newer (the plugin passes
   `--no-python-downloads`).
4. **For the pip/uvx route:** Python 3.10 or newer.

## Install

### Option A: Claude Desktop extension (.mcpb)

1. Build `dashai-mcp-<version>.mcpb` yourself (see
   [Building the bundle](#building-the-bundle)). No prebuilt bundle is
   published yet.
2. Double-click the file, or drag it into Claude Desktop → Settings →
   Extensions, and click **Install**.
3. Optional: change **dashAI backend URL** in the extension settings (the
   default is `http://localhost:8000`).
4. Start dashAI, then ask Claude "Is dashAI running?".

### Option B: Claude plugin (Claude Code, Cowork)

The `plugin/` folder is a Claude plugin that runs the PyPI release pinned by
`plugin/uv.lock`. Local MCP servers in plugins load in Claude Code and in Cowork
sessions on your computer, not in claude.ai chat
([platform support](https://claude.com/docs/plugins/platform-support.md)). To
try it from a clone:

```bash
claude plugin validate ./plugin
claude --plugin-dir ./plugin
```

### Option C: pip / uvx (any MCP client)

```bash
pip install dashai-mcp        # or: uvx dashai-mcp
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "dashai": {
      "command": "uvx",
      "args": ["dashai-mcp"],
      "env": { "DASHAI_BASE_URL": "http://localhost:8000" }
    }
  }
}
```

Claude Code:

```bash
claude mcp add --transport stdio --scope user dashai -- uvx dashai-mcp
```

## Configuration

| Extension setting | Environment variable | Default | Purpose |
|---|---|---|---|
| dashAI backend URL | `DASHAI_BASE_URL` | `http://localhost:8000` | Where the dashAI backend is |
| Request timeout (s) | `DASHAI_TIMEOUT` | `30` | Seconds to wait per HTTP request |
| (not exposed in the extension) | `DASHAI_ALLOW_REMOTE` | off | Allow a non-local backend. dashAI's API has no authentication, so this is off in the bundle on purpose |

## Tools

All ten tools carry MCP tool annotations (`title`, `readOnlyHint`,
`destructiveHint`, `idempotentHint`, `openWorldHint`). No tool deletes anything.

| Tool | Title | Read-only | Destructive | What it does |
|---|---|---|---|---|
| `dashai_server_info` | dashAI server status | yes | no | Is dashAI up, how many datasets/runs, API compatibility check |
| `dashai_list_datasets` | List datasets | yes | no | Loaded datasets |
| `dashai_describe_dataset` | Describe a dataset | yes | no | Columns, types, stats and ~10 sample rows |
| `dashai_list_components` | List available models, metrics and tasks | yes | no | Models, metrics, tasks, optimizers |
| `dashai_train_model` | Train a model | **no** | no | Creates a model session, run and training job in dashAI |
| `dashai_job_status` | Job status | yes | no | Job progress |
| `dashai_list_runs` | List training runs | yes | no | Recorded runs |
| `dashai_get_run` | Results of a run | yes | no | Configuration and train/validation/test metrics |
| `dashai_predict` | Predict with a trained model | **no** | no | Creates a prediction and job in dashAI |
| `dashai_get_prediction` | Prediction class counts | yes | no | Class counts of a finished prediction, never rows |

`dashai_train_model` and `dashai_predict` add records to dashAI. They never
overwrite or delete, so they are marked `readOnlyHint: false`,
`destructiveHint: false`. Claude Desktop asks for your approval before calling
tools unless you allow them.

## Example prompts

The expected behavior below was checked on 2026-12-15 against a local dashAI
0.11.0 instance with the seeded demo datasets (6 datasets, 7 finished runs).
Your numbers depend on your own instance.

### 1. "Is dashAI running? What datasets do I have?"

Claude calls `dashai_server_info`, then `dashai_list_datasets`. Expected:
`reachable: true`, the dataset and run counts, `compatibility.status: "ok"`
(verified against dashAI 0.11.0), and the dataset list (`languages`,
`students`, `spanish-mnist`, `energy`, `auditory-skills`, …). If dashAI is not
running, the tool says so and tells you how to start it, instead of returning
an HTTP error.

### 2. "Describe the students dataset. Which column would be a good classification target?"

Claude calls `dashai_describe_dataset` (dataset 2). Expected: 10,000 rows,
8 columns (`study_hours`, `attendance`, `sleep_hours`, `internet_usage`,
`assignments_completed`, `previous_score`, `exam_score`, `placement_status`),
no missing values, and `placement_status` as the only categorical column
(Placed 8,356 / Not Placed 1,644). Claude should point out that the classes are
imbalanced, so balanced accuracy is a better goal metric than accuracy.

### 3. "Compare my training runs on the students dataset. Which model is best on the test set?"

Claude calls `dashai_list_runs`, then `dashai_get_run` on the student runs.
Expected on the demo instance: `students-logreg-placement-noleak`
(LogisticRegression) has test BalancedAccuracy ≈ 0.873, ahead of
`students-rf-placement-noleak` (RandomForestClassifier, ≈ 0.851). The
DummyClassifier run is the baseline.

### 4. "Train a LogisticRegression on students to predict placement_status, without exam_score, and tell me the test metrics when it's done."

This one **writes** to dashAI. Claude calls `dashai_list_components` to get the
exact model and metric names, then `dashai_train_model`, which returns a
`job_id` and `run_id` at once, then polls `dashai_job_status` and reads the
result with `dashai_get_run`. This train → predict path was last verified end
to end against dashAI 0.11.0 on 2026-12-14 with `scripts/smoke_live.py --train`
(see the README). It was not re-run for this guide, to avoid adding runs to a
shared instance.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "No response from dashAI at http://localhost:8000" | dashAI is not running, or is still starting (first start takes ~2 min). Start it and wait until `curl http://localhost:8000/api/v1/dataset/` answers. |
| "DASHAI_BASE_URL points to '…', which is not local" | The server refuses non-local backends because dashAI has no authentication. Use a local URL or an SSH tunnel to `localhost`. |
| `compatibility.status: "mismatch"` in `dashai_server_info` | Your dashAI is not 0.11.0. Reads keep working; training needs 0.11.0. With dashAI 0.9.7 use dashai-mcp 0.3.1 via pip. |
| The extension does not start in Claude Desktop | Check Claude Desktop → Settings → Extensions → dashAI, and the MCP logs (macOS: `~/Library/Logs/Claude/`). The `uv` server type needs uv; install it from https://docs.astral.sh/uv/ if Claude Desktop reports it missing. |
| `dashai_get_prediction` returns status but no counts | `pyarrow` is not available in the MCP process. Install `dashai-mcp[counts]` via pip, or run the MCP from the same environment as dashAI. The bundle does not ship pyarrow, to stay small. |
| Timeouts on listings | Raise the timeout setting. Training and prediction are never waited on over HTTP; they are queued jobs. |

## Security notes

- **Local only by default.** Network traffic goes only to `DASHAI_BASE_URL`,
  and non-local hosts are refused unless `DASHAI_ALLOW_REMOTE=1` is set, which
  the extension does not expose.
- **Read-mostly.** Eight tools read. Two (`dashai_train_model`,
  `dashai_predict`) add records. None delete. Delete from the dashAI GUI.
- **No secrets.** dashai-mcp needs no API key or token, and dashAI's API has
  none.
- **Data exposure.** `dashai_describe_dataset` returns ~10 sample rows to your AI
  client by default. See [PRIVACY.md](../PRIVACY.md).

## Building the bundle

```bash
npx @anthropic-ai/mcpb validate manifest.json
npx @anthropic-ai/mcpb pack . dashai-mcp-0.3.2.mcpb
npx @anthropic-ai/mcpb info dashai-mcp-0.3.2.mcpb
```

`.mcpbignore` keeps tests, scripts, CI files and caches out of the bundle. The
bundle is unsigned. Signing (`mcpb sign`) is optional and needs a code-signing
certificate.

## How this was built

dashai-mcp is built **AI-first**: the maintainer, Map (Maarmapa), works with
coding agents and GenAI platforms (Claude and others) rather than hand-coding
from scratch. Every change is checked by human review (human-in-the-loop), the
unit test suite (`pytest`, HTTP stubbed with `respx`), live smoke runs against a
real dashAI instance (`scripts/smoke_live.py`), and MCPJam evals. On 2026-12-15
the evals scored 36/36 iterations across three of Map's MCP servers; dashai-mcp's
share was 12/12 (4 cases × 3 iterations, Claude Haiku 4.5, including "do not
write when only asked to look" cases).

This project is not affiliated with dashAI or Anthropic. It is not listed in,
or approved for, Anthropic's Claude directory.

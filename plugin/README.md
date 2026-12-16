# dashAI (unofficial): Claude plugin

This plugin connects Claude to **your own local [dashAI](https://github.com/DashAISoftware/DashAI) backend**, the open source machine learning workbench. With it, Claude can check the server, list and describe datasets, list available models, metrics and tasks, train a model as a queued job, follow job status, compare runs, read metrics, run predictions and read prediction class counts. It never returns individual prediction rows.

Unofficial and independent. Not affiliated with, endorsed by or maintained by the dashAI project or Anthropic.

## What this plugin runs

One local MCP server, started by Claude over stdio. The exact command is:

```
uv run --directory ${CLAUDE_PLUGIN_ROOT} --project ${CLAUDE_PLUGIN_ROOT} --frozen --isolated --no-dev --no-build --no-config --no-python-downloads ${CLAUDE_PLUGIN_ROOT}/server.py
```

`server.py` starts `dashai-mcp` **0.3.2** from PyPI. That package and every one of its dependencies are pinned, with hashes, in the committed `uv.lock`. The source of `dashai-mcp` is the parent folder of this repository: https://github.com/Maarmapa/dashai-mcp.

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.10 or newer, and a running dashAI 0.11.0 backend (`pip install dashai==0.11.0`, then `DashAI --no-browser --no-tours`). dashAI listens on `http://localhost:8000`.

## What it sends and where

- **Network:** HTTP requests go only to the dashAI backend URL you configure (`dashai_base_url`, default `http://localhost:8000`). Non-local hosts are refused, because dashAI's API has no authentication. Nothing else is contacted at runtime. No telemetry, no analytics.
- **Install time:** uv downloads the pinned packages in `uv.lock` from PyPI (files.pythonhosted.org).
- **To Claude:** tool results, which can include dataset names, column names and statistics, about 10 sample rows from `dashai_describe_dataset` (unless `include_sample` is false), run metrics and class counts.
- **Disk:** `dashai_get_prediction` reads the prediction result file that your dashAI backend reports and returns only aggregated counts. The server writes no files.

## Tools

Eight tools only read: `dashai_server_info`, `dashai_list_datasets`, `dashai_describe_dataset`, `dashai_list_components`, `dashai_job_status`, `dashai_list_runs`, `dashai_get_run` and `dashai_get_prediction`. Two tools add records to dashAI without overwriting anything: `dashai_train_model` and `dashai_predict`. No tool deletes anything. Every tool carries MCP annotations (`title`, `readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`).

## Examples

1. "Is dashAI running? What datasets do I have?"
2. "Describe the students dataset. Which column would be a good classification target?"
3. "Compare my training runs on the students dataset. Which model is best on the test set?"

The expected results are in [docs/USAGE.md](https://github.com/Maarmapa/dashai-mcp/blob/main/docs/USAGE.md#example-prompts).

## Privacy policy

https://github.com/Maarmapa/dashai-mcp/blob/main/PRIVACY.md

## Support

https://github.com/Maarmapa/dashai-mcp/issues

## License

MIT

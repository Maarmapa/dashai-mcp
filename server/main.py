"""MCPB entry point (server.type "uv").

Claude Desktop runs `uv run --directory <bundle> server/main.py`; uv installs
this project and its dependencies from pyproject.toml / uv.lock for the user's
platform, then this file starts the same stdio server as the `dashai-mcp`
console script.
"""

from dashai_mcp.server import main

if __name__ == "__main__":
    main()

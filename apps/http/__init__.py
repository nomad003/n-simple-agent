"""Executable HTTP host. Optional dependencies are loaded only when requested."""
from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(prog="agent-http", description="Serve a local chat API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8110)
    parser.add_argument("--config", help="Model config file (default: ./agent.toml).")
    parser.add_argument("--offline", action="store_true", help="Ignore model config; use echo.")
    args = parser.parse_args()
    try:
        import uvicorn

        from apps.shared import ConfigError, Settings

        from .server import create_app
    except ModuleNotFoundError:
        parser.error('Install the HTTP host with: python -m pip install -e ".[http]"')
    try:
        app = create_app(Settings.load(args.config, offline=args.offline))
    except ConfigError as exc:
        parser.error(str(exc))
    except ValueError:
        parser.error("invalid host configuration; check AGENT_HTTP_TOKEN and model settings")
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
    return 0


__all__ = ["main"]

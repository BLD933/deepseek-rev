"""Entry point: ``python -m server [--host H] [--port P]``.

Run from the project directory after the ``server`` package lives there.
Defaults to HOST/PORT from config (overridable via env vars).
"""

import argparse
import logging

import uvicorn

from . import config


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m server")
    parser.add_argument("--host", default=config.HOST, help="Bind address")
    parser.add_argument("--port", type=int, default=config.PORT, help="Bind port")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run("server.api:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

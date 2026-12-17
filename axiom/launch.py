"""Open the local studio only after the server has bound its loopback socket."""

import os
import socket
import webbrowser
from threading import Timer

import uvicorn

from .api import app


def run():
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 8080))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}/studio"
        print(f"AXIOM simulation studio  {url}", flush=True)
        if not os.getenv("AXIOM_NO_BROWSER"):
            Timer(1.5, webbrowser.open, args=(url,)).start()
        uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port)).run(
            sockets=[sock]
        )


if __name__ == "__main__":
    run()

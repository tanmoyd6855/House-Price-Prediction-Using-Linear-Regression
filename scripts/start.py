"""Start both local services and stop child processes together with Ctrl+C."""

import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
API = "http://127.0.0.1:8000"
WEB = "http://127.0.0.1:8501"


def wait_for(process, url):
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"Service stopped before startup. Check its output above ({url}).")
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            time.sleep(0.5)
    raise RuntimeError("Timed out waiting for " + url)


def start():
    env = dict(os.environ, API_URL=API, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    children = []
    for port in (8000, 8501):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is already in use. Close the earlier server.")
    try:
        for cmd, health in [
            (["uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", "8000"], API + "/health"),
            (
                [
                    "streamlit",
                    "run",
                    "app/dashboard.py",
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    "--server.port=8501",
                ],
                WEB + "/_stcore/health",
            ),
        ]:
            children.append(subprocess.Popen([sys.executable, "-m", *cmd], cwd=ROOT, env=env))
            wait_for(children[-1], health)
        print(f"Dashboard {WEB}   API {API}/docs   Press Ctrl+C to stop.", flush=True)
        if "--check" in sys.argv:
            return
        if "--no-browser" not in sys.argv:
            webbrowser.open(WEB)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        raise RuntimeError("A service stopped unexpectedly. Check the service logs.")
    except KeyboardInterrupt:
        print("Stopping services.")
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


if __name__ == "__main__":
    start()

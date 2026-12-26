"""Windows launcher helper. Uses only the standard library before first setup."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".nivasa"
ENV = STATE / "env"
BIN = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
PYTHON = ENV / BIN
REQ = ROOT / "requirements.txt"
STAMP = STATE / "ready.txt"
PROBE = "import json,sys; print(json.dumps([list(sys.version_info[:3]),sys.maxsize>2**32,sys.implementation.name]))"


def supported(version, is_64, implementation):
    """The Streamlit 1.50 wheel explicitly excludes Python 3.9.7."""
    return (
        implementation == "cpython"
        and is_64
        and (3, 9) <= tuple(version[:2]) <= (3, 12)
        and tuple(version) != (3, 9, 7)
    )


def probe(command):
    try:
        result = subprocess.run(
            [*command, "-I", "-c", PROBE], capture_output=True, text=True, timeout=15, check=True
        )
        version, bits, name = json.loads(result.stdout.strip())
        return supported(version, bits, name)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return False


def run(*args, env=None):
    subprocess.run([str(x) for x in args], cwd=ROOT, env=env, check=True)


def local_python():
    if os.name == "nt" and shutil.which("py"):
        for version in ("3.12", "3.11", "3.10", "3.9"):
            command = ["py", "-" + version]
            if probe(command):
                return command
    current = [sys.executable]
    return current if probe(current) else None


def managed_environment():
    """Get an app-private runtime, without registering it or changing PATH."""
    print("Preparing a private Python 3.12 in .nivasa. First use needs internet.", flush=True)
    tool_dir = STATE / "bootstrap"
    tool_name = "uv.exe" if os.name == "nt" else "uv"
    tool = next((p for p in tool_dir.rglob(tool_name) if p.is_file()), None)
    if tool is None:
        run(
            sys.executable,
            "-I",
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--only-binary=:all:",
            "--no-deps",
            "--target",
            tool_dir,
            "uv==0.10.12",
        )
        tool = next((p for p in tool_dir.rglob(tool_name) if p.is_file()), None)
    if not tool:
        raise RuntimeError("Setup could not find the downloaded uv executable.")
    env = dict(
        os.environ,
        UV_PYTHON_INSTALL_DIR=str(STATE / "python"),
        UV_PYTHON_INSTALL_BIN="0",
        UV_PYTHON_INSTALL_REGISTRY="0",
        UV_PYTHON_NO_REGISTRY="1",
        UV_PYTHON_DOWNLOADS="automatic",
        UV_LINK_MODE="copy",
    )
    env.pop("VIRTUAL_ENV", None)
    run(
        tool,
        "venv",
        "--no-config",
        "--no-project",
        "--managed-python",
        "--python",
        "3.12",
        "--seed",
        ENV,
        env=env,
    )


def setup(force_managed=False):
    if not REQ.is_file() or not (ROOT / "scripts/start.py").is_file():
        raise RuntimeError("Put both repair files in the folder containing requirements.txt.")
    STATE.mkdir(exist_ok=True)
    if not (STATE / ".gitignore").exists():
        (STATE / ".gitignore").write_text("*\n", encoding="ascii")
    if not probe([str(PYTHON)]):
        if ENV.exists() and any(ENV.iterdir()):
            raise RuntimeError(
                "The private environment is incomplete. Rename .nivasa to a backup folder and retry."
            )
        command = None if force_managed else local_python()
        if command:
            run(*command, "-I", "-m", "venv", ENV)
        else:
            managed_environment()
        if not probe([str(PYTHON)]):
            raise RuntimeError("A compatible 64-bit Python could not be prepared.")
    run(PYTHON, "--version")
    signature = hashlib.sha256(REQ.read_bytes() + (ENV / "pyvenv.cfg").read_bytes()).hexdigest()
    if not STAMP.exists() or STAMP.read_text(encoding="ascii").strip() != signature:
        print("Installing the app packages. The existing .venv is left in place.", flush=True)
        run(
            PYTHON,
            "-I",
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--upgrade",
            "pip<26",
        )
        run(
            PYTHON,
            "-I",
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--only-binary=:all:",
            "--timeout",
            "90",
            "--retries",
            "5",
            "-r",
            REQ,
        )
        run(PYTHON, "-I", "-m", "pip", "check")
        run(PYTHON, "-I", "-c", "import streamlit, fastapi, sklearn, numpy, joblib")
        STAMP.write_text(signature, encoding="ascii")


def main():
    print("Nivasa setup started with Python " + sys.version.split()[0], flush=True)
    if sys.version_info[:3] == (3, 9, 7):
        print("Streamlit excludes Python 3.9.7. Selecting a compatible interpreter.", flush=True)
    setup("--managed" in sys.argv)
    flags = [flag for flag in ("--check", "--no-browser") if flag in sys.argv]
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    run(PYTHON, ROOT / "scripts/start.py", *flags, env=env)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Setup or startup failed. {error}", file=sys.stderr)
        print(
            "If the private download is blocked, install 64-bit Python 3.12 from python.org "
            "with the Python launcher and retry. Keep the existing .venv.",
            file=sys.stderr,
        )
        sys.exit(1)

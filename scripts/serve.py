"""Container entry point. Configure SERVICE=api or SERVICE=dashboard."""

import os
import sys

role = os.getenv("SERVICE", "api")
if role == "dashboard":
    args = [
        "streamlit",
        "run",
        "app/dashboard.py",
        "--server.address=0.0.0.0",
        "--server.headless=true",
        "--server.port=" + os.getenv("PORT", "8501"),
    ]
elif role == "api":
    args = ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", os.getenv("PORT", "8000")]
else:
    raise ValueError("Unknown SERVICE")
os.execv(sys.executable, [sys.executable, "-m", *args])

from __future__ import annotations

import os
import subprocess
import sys

# Load local env
ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env.local")


def load_env() -> None:
    # Populate process env
    with open(ENV_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip()
            if v:
                os.environ[k.strip()] = v


def main() -> int:
    # Forward Modal command
    load_env()
    args = list(sys.argv[1:])
    if args and args[0] == "--gpu":
        os.environ["ENABLE_GPU"] = "1"
        args = args[1:]
    cwd = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-m", "modal", *args]
    proc = subprocess.run(cmd, cwd=cwd, env=os.environ)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

"""Starts DataLens and opens it in the default browser."""
import os
import socket
import subprocess
import sys
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))


def free_port(start=8501):
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def main():
    port = free_port()
    url = f"http://localhost:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", os.path.join(HERE, "app.py"),
         "--server.port", str(port), "--server.headless", "true",
         "--server.address", "localhost", "--browser.gatherUsageStats", "false"],
        cwd=HERE,
    )
    for _ in range(240):
        if proc.poll() is not None:
            print("\nDataLens stopped before it could start. See the messages above.")
            return proc.returncode
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.25)
    print(f"\n  DataLens is running at {url}")
    print("  Keep this window open while you use it. Close it (or press Ctrl+C) to stop.\n")
    webbrowser.open(url)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


if __name__ == "__main__":
    sys.exit(main())

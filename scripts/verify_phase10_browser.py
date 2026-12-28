"""Run real Chrome flows against local backend and Vite with an isolated SQLite file."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def wait_for(url, process):
    for _ in range(180):
        if process.poll() is not None:
            raise RuntimeError(f"local server exited while waiting for {url}")
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise TimeoutError(url)


def main():
    demo = '--synthetic' in sys.argv
    with tempfile.TemporaryDirectory(prefix='goodnews-browser-') as temp:
        env = os.environ.copy()
        env.update({'GOODNEWS_ROOT': str(ROOT), 'GOODNEWS_DB_PATH': str(Path(temp) / 'browser.sqlite'),
                    'GOODNEWS_SYNTHETIC_DEMO': 'true' if demo else 'false', 'PYTHONPATH': str(ROOT / 'src')})
        backend_log = Path(temp) / 'backend.log'
        frontend_log = Path(temp) / 'frontend.log'
        with backend_log.open('wb') as backend_stream, frontend_log.open('wb') as frontend_stream:
            backend = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.app:app', '--host',
                '127.0.0.1', '--port', '8000', '--workers', '1'], cwd=ROOT, env=env,
                stdout=backend_stream, stderr=subprocess.STDOUT)
            frontend = subprocess.Popen(['node', str(ROOT / 'frontend/node_modules/vite/bin/vite.js'),
                '--host', '127.0.0.1'], cwd=ROOT / 'frontend',
                env=env, stdout=frontend_stream, stderr=subprocess.STDOUT)
            try:
                wait_for('http://127.0.0.1:8000/health/ready', backend)
                wait_for('http://127.0.0.1:5173/', frontend)
                script = 'verify-phase10-demo.mjs' if demo else 'verify-browser.mjs'
                subprocess.run(['node', str(ROOT / 'frontend/scripts' / script)],
                               cwd=ROOT / 'frontend', env=env, check=True, timeout=180)
            except Exception:
                print('Backend log:', backend_log.read_text(errors='replace')[-3000:])
                print('Frontend log:', frontend_log.read_text(errors='replace')[-3000:])
                raise
            finally:
                for process in (frontend, backend):
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)


if __name__ == '__main__':
    main()

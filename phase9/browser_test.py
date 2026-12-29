"""Launch a private, short-lived test server and exercise installed Chrome."""
import subprocess
import threading
import time
from pathlib import Path
import uvicorn
from .api import app

if __name__=="__main__":
    server = uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=8099,log_level="warning"))
    thread = threading.Thread(target=server.run,daemon=True)
    thread.start()
    try:
        for _ in range(200):
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("Server startup failed")
            time.sleep(.1)
        if not server.started:
            raise TimeoutError("Server startup")
        result = subprocess.run(["node","phase9/web/browser.mjs"],timeout=240,
                                text=True,stdout=subprocess.PIPE,check=True)
        print(result.stdout)
        Path("phase9/evidence/browser.txt").write_text(result.stdout)
    finally:
        server.should_exit = True
        thread.join(10)

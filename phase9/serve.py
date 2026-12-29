"""Foreground loopback server with graceful shutdown via a local control file."""
from pathlib import Path
import os
import threading
import uvicorn

if __name__=="__main__":
    stop = Path("phase9/.stop")
    if stop.exists():
        raise SystemExit("Stale .stop file. Check whether an older service is running.")
    server = uvicorn.Server(uvicorn.Config("phase9.api:app",host="127.0.0.1",
                            port=8000,workers=1,limit_concurrency=16,timeout_keep_alive=5,
                            access_log=False))
    def watch():
        while not server.should_exit:
            if stop.exists():
                stop.unlink()
                server.should_exit = True
                return
            threading.Event().wait(.5)

    threading.Thread(target=watch,daemon=True).start()
    server.run()

"""`uv run python -m barelytone`: start the server and open the app in the browser."""
import sys
import threading
import webbrowser

import uvicorn

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
threading.Timer(1.5, webbrowser.open, [f"http://localhost:{port}"]).start()
uvicorn.run("barelytone.server:app", port=port)

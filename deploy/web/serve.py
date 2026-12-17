"""Serve the browser demo on this computer and print the address for a phone on the same Wi-Fi.

    python deploy/web/serve.py            # then open the printed address on the laptop or the phone

Everything runs in the phone's or laptop's browser (TFLite in WebAssembly); this only hands out the files.
"""
import functools
import http.server
import socket
from pathlib import Path

PORT = 8000
here = Path(__file__).resolve().parent
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    s.connect(("8.8.8.8", 80))
    ip = s.getsockname()[0]
except OSError:
    ip = "127.0.0.1"
finally:
    s.close()
print(f"On this computer: http://localhost:{PORT}\nOn a phone in the same Wi-Fi: http://{ip}:{PORT}\nCtrl+C to stop.")
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(here))
http.server.ThreadingHTTPServer(("0.0.0.0", PORT), handler).serve_forever()

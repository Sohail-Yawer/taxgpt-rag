import os
from a2wsgi import ASGIMiddleware
from waitress import serve
from api_v4 import app

port = int(os.environ.get("PORT", 8000))
host = "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1"
print(f"TaxGPT API running on http://{host}:{port}")
wsgi_app = ASGIMiddleware(app)
serve(wsgi_app, host=host, port=port)
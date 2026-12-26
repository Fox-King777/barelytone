from fastapi.testclient import TestClient

from barelytone.server import app


def test_web_assets_send_no_cache_header():
    client = TestClient(app)
    for path in ("/", "/style.css", "/app.js", "/themes.js"):
        r = client.get(path)
        assert r.status_code == 200
        assert "no-cache" in r.headers.get("cache-control", "").lower(), f"{path} missing no-cache header"

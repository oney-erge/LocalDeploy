"""Who may use the Anthropic Messages API, and what it refuses. What engines receive is in test_profile_requests.py."""
from fastapi.testclient import TestClient

import api_server

client = TestClient(api_server.app)


def test_anthropic_auth_header(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    response = client.post("/v1/messages", headers={"x-api-key": "secret"}, json={})
    assert response.status_code == 400 and response.json()["type"] == "error"
    assert client.post("/v1/messages", headers={"x-api-key": "wrong"}, json={}).status_code == 401

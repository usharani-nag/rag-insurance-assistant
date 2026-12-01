from fastapi.testclient import TestClient

from api import app

# Not used as a context manager, so the startup (lifespan) does not run.
# That keeps these tests fast and free of API keys.
client = TestClient(app)


def test_health_reports_not_ready_before_startup():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "ready": False}


def test_ask_rejects_too_short_question():
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422


def test_ask_rejects_missing_question():
    response = client.post("/ask", json={})
    assert response.status_code == 422


def test_ask_returns_503_when_graph_not_ready():
    response = client.post("/ask", json={"question": "Is windscreen covered?"})
    assert response.status_code == 503
from fastapi.testclient import TestClient

from app.main import app


def test_root_endpoint() -> None:
    """Verify root endpoint returns service metadata and Swagger path."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "ModelGuard AI"
    assert payload["docs"] == "/docs"


def test_health_endpoint_returns_structured_status() -> None:
    """Verify /api/v1/health responds with expected schema even if DB is offline."""
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["app_name"] == "ModelGuard AI"
    assert "database" in payload
    assert "connected" in payload["database"]


def test_swagger_docs_served() -> None:
    """Verify OpenAPI schema and Swagger UI endpoints are served."""
    client = TestClient(app)
    openapi_resp = client.get("/openapi.json")
    docs_resp = client.get("/docs")
    assert openapi_resp.status_code == 200
    assert docs_resp.status_code == 200

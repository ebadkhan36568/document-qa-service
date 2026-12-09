import main
import ingest
from fastapi.testclient import TestClient
client = TestClient(main.app)
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Document Q&A Service"}
def test_bad_request_length():
    response = client.post("/ask", json={"question": "short", "top_k": 3})
    assert response.status_code == 422
def test_no_documents_indexed_error(monkeypatch):
    monkeypatch.setattr(ingest, "global_chunks", [])
    response = client.post("/ask", json={"question": "What is the transformer architecture?", "top_k": 3})
    assert response.status_code == 503
    data = response.json()
    assert data["message"] == "NO_DOCUMENTS_INDEXED"
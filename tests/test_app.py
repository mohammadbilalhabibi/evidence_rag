"""The web server of the demo with a small invented library instead of real models."""

import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from evidence_rag import app as demo
from evidence_rag.assistant import Place, Reply
from evidence_rag.boxes import Mark
from evidence_rag.data import Page
from evidence_rag.evidence import Found


class FakeAssistant:
    """Answers every question with the same page; the word 'nothing' leads to 'not found'."""

    def __init__(self):
        library = SimpleNamespace(pages=[Page(0, "manual", 0, "")],
                                  layouts=[SimpleNamespace(width=600.0, height=800.0)],
                                  find=SimpleNamespace(text=lambda page, mark: "Torque: 25 Nm"))
        self.libraries, self.titles, self.closed = {"test": library}, {"test": {"manual": "Manual"}}, False

    def ask(self, question, name, answer=True):
        found = Found(0, np.zeros(1), np.zeros(1, int), [Mark((60, 80, 300, 160), [0])])
        reply = Reply(question, "en", question, 0.4, [Place(0, 0.1 if "nothing" in question else 0.8, found)])
        if reply.found:
            reply.sentences = [{"text": "It is 25 Nm.", "cites": [1], "numbers": True, "support": 0.913,
                                "proven": True}]
            reply.pieces = [(0, 0)]
        return reply

    def close(self):
        self.closed = True


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(demo, "picture", lambda name, page: Image.new("RGB", (1654, 2339), "white"))
    assistant = FakeAssistant()
    with TestClient(demo.make_app(assistant), base_url="http://127.0.0.1:8017") as client:
        yield client
    assert assistant.closed                                        # the language model must not stay behind


def test_an_answer_with_its_place(client):
    data = client.post("/api/ask", json={"question": "Which torque?", "library": "test"}).json()
    assert data["found"] and data["confidence"] == 0.8 and data["limit"] == 0.4
    assert data["places"][0]["marks"][0] == {"box": [10.0, 10.0, 40.0, 10.0], "text": "Torque: 25 Nm"}
    assert data["places"][0]["number"] == 1                        # people count pages from 1
    assert data["sentences"][0]["support"] == 0.91


def test_not_found_has_no_answer(client):
    data = client.post("/api/ask", json={"question": "nothing here", "library": "test"}).json()
    assert not data["found"] and data["sentences"] == []


def test_wrong_requests_are_refused(client):
    assert client.post("/api/ask", json={"question": "Which torque?", "library": "other"}).status_code == 404
    assert client.post("/api/ask", json={"question": "", "library": "test"}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 401, "library": "test"}).status_code == 422
    assert client.get("/page/test/7.jpg").status_code == 404
    assert client.get("/settings.py").status_code == 404


def test_another_website_can_not_ask_under_its_own_name(client):
    other = {"host": "somewhere.example:8017"}
    assert client.get("/api/libraries", headers=other).status_code == 400
    assert client.get("/api/libraries", headers={"host": "localhost:8017"}).status_code == 200


def test_a_company_proxy_is_not_asked_for_this_computer(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "intranet.example")
    monkeypatch.setenv("no_proxy", "intranet.example")
    demo.without_proxy()
    assert os.environ["no_proxy"] == os.environ["NO_PROXY"] == "intranet.example,127.0.0.1,localhost"


def test_page_and_files_are_served_without_other_websites(client):
    picture = client.get("/page/test/0.jpg")
    assert picture.headers["content-type"] == "image/jpeg" and len(picture.content) > 1000
    for file in ("/", "/app.js", "/style.css"):
        text = client.get(file).text
        assert text and not re.search(r"https?://(?!www\.w3\.org)", text)

"""The demo: a local web page with a question box and the marked page.

    python -m evidence_rag.app hr industrial

Only this computer can open the page. Nothing is sent to the internet.
"""

import argparse
import io
import os
import threading
import webbrowser
from collections.abc import Sequence
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .assistant import Assistant
from .pages import picture
from .settings import EDGE
from .show import reply_data

WEB = Path(__file__).parent / "web"
HERE = ("127.0.0.1", "localhost")
MAY_REFUSE = False                             # decided by experiments.compare: the judge refuses better
TITLES = {"hr": "EU reports on work and society", "industrial": "Aircraft maintenance manuals"}
QUESTIONS = {
    "hr": [("en", "How many people in the EU were at risk of poverty in 2023?"),
           ("de", "Wie hoch war die Beschäftigungsquote in der EU im Jahr 2023?"),
           ("en", "Which countries have the highest share of young people without work or training?"),
           ("de", "Was wurde gegen Schwarzarbeit in privaten Haushalten getan?"),
           ("en", "What is the torque of the engine mount bolts?")],
    "industrial": [("en", "How must a fire extinguisher be placed when an aircraft is refuelled?"),
                   ("de", "Welche Schutzkleidung ist beim Umgang mit flüssigem Sauerstoff nötig?"),
                   ("en", "How often must a torque wrench be calibrated?"),
                   ("de", "Wie wird ein Reifen vor der Montage geprüft?"),
                   ("en", "What is the unemployment rate in Greece?")],
}


class Ask(BaseModel):
    """One question from the page."""

    question: str = Field(min_length=3, max_length=400)
    library: str
    answer: bool = True


def make_app(assistant: Assistant) -> FastAPI:
    """The web server around a loaded assistant."""
    turn = threading.Lock()                                        # the models answer one question at a time

    @asynccontextmanager
    async def life(_: FastAPI):
        yield
        assistant.close()

    app = FastAPI(title="Where does it say that?", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=life)
    # a website that gives its own name the address of this computer gets no answer
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(HERE))

    @lru_cache(maxsize=64)
    def page_file(name: str, page: int) -> bytes:
        image = picture(name, assistant.libraries[name].pages[page])
        image.thumbnail((1100, 1600))
        out = io.BytesIO()
        image.convert("RGB").save(out, "JPEG", quality=82)
        return out.getvalue()

    @app.get("/api/libraries")
    def libraries() -> list[dict]:
        return [{"name": name, "title": TITLES.get(name, name), "pages": len(library.pages),
                 "documents": len(assistant.titles[name]),
                 "questions": [{"language": lang, "text": text} for lang, text in QUESTIONS.get(name, [])]}
                for name, library in assistant.libraries.items()]

    @app.post("/api/ask")
    def ask(request: Ask) -> dict:
        if request.library not in assistant.libraries:
            raise HTTPException(404, "unknown library")
        with turn:
            reply = assistant.ask(request.question.strip(), request.library, request.answer)
            return reply_data(assistant, request.library, reply)

    @app.get("/page/{name}/{page}.jpg")
    def page(name: str, page: int) -> Response:
        if name not in assistant.libraries or not 0 <= page < len(assistant.libraries[name].pages):
            raise HTTPException(404, "unknown page")
        with turn:
            return Response(page_file(name, page), media_type="image/jpeg",
                            headers={"Cache-Control": "max-age=3600"})

    @app.get("/")
    def start() -> FileResponse:
        return FileResponse(WEB / "index.html")

    @app.get("/{file}")
    def static(file: str) -> FileResponse:
        if file not in ("app.js", "style.css"):
            raise HTTPException(404, "unknown file")
        return FileResponse(WEB / file)
    return app


def without_proxy() -> None:
    """The language model runs on this computer: a company proxy must not get in between."""
    known = os.environ.get("no_proxy") or os.environ.get("NO_PROXY") or ""
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = ",".join(filter(None, [known, *HERE]))


def main(arguments: Sequence[str] | None = None) -> None:
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("libraries", nargs="*", default=["hr"], help="prepared sets of documents")
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--images", action="store_true", help="also use the pictures of the pages")
    parser.add_argument("--no-answers", action="store_true", help="only show the page and the marked text")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(arguments)
    without_proxy()
    print("loading the models ...", flush=True)
    assistant = Assistant(args.libraries, EDGE if args.images else None, not args.no_answers, args.threads,
                          MAY_REFUSE)
    address = f"http://127.0.0.1:{args.port}"
    print(f"ready: {address}  (stop with Ctrl+C)", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [address]).start()
    uvicorn.run(make_app(assistant), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

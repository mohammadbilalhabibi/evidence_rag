"""Turns a reply into plain data for the web page; the live demo and the prepared examples share it."""

from .assistant import Assistant, Place, Reply
from .data import Box

SOURCES = {
    "hr": "Page from an EU report, © European Union, CC BY 4.0",
    "industrial": "Page from a U.S. military technical order, approved for public release; "
                  "distribution is unlimited",
}


def in_percent(box: Box, width: float, height: float) -> list[float]:
    """Left, top, width and height of a box in percent of the page, cut at the edges of the page."""
    x0, x1 = (min(max(x, 0.0), width) for x in (box[0], box[2]))
    y0, y1 = (min(max(y, 0.0), height) for y in (box[1], box[3]))
    return [round(v, 2) for v in (100 * x0 / width, 100 * y0 / height,
                                  100 * (x1 - x0) / width, 100 * (y1 - y0) / height)]


def place_data(assistant: Assistant, name: str, place: Place) -> dict:
    """One page with its marks."""
    library = assistant.libraries[name]
    page, layout = library.pages[place.page], library.layouts[place.page]
    return {"page": place.page, "document": assistant.titles[name][page.doc], "number": page.number + 1,
            "chance": round(place.chance, 3), "width": round(layout.width), "height": round(layout.height),
            "image": f"page/{name}/{place.page}.jpg", "source": SOURCES.get(name, "Page from your own files"),
            "marks": [{"box": in_percent(m.box, layout.width, layout.height),
                       "text": library.find.text(place.page, m)} for m in place.found.marks]}


def reply_data(assistant: Assistant, name: str, reply: Reply) -> dict:
    """Everything the page needs to show a reply."""
    return {"question": reply.question, "language": reply.language, "english": reply.english,
            "library": name, "found": reply.found, "confidence": round(reply.confidence, 3),
            "limit": round(reply.limit, 3), "places": [place_data(assistant, name, p) for p in reply.places],
            "sentences": [s | {"support": None if s["support"] is None else round(s["support"], 2)}
                          for s in reply.sentences],
            "pieces": [list(p) for p in reply.pieces], "refused": reply.refused,
            "trouble": reply.trouble,
            "seconds": {k: round(v, 2) for k, v in reply.seconds.items()}}

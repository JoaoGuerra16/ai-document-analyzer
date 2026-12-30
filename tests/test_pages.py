import struct
import zlib

import pytest
from conftest import make_pdf

from app.errors import InvalidDocumentError
from app.rag.pages import HIGHLIGHT_RGBA, draw_page, merge_lines, normalise
from app.rag.passages import find_passage


def decode_png(image: bytes) -> list[bytes]:
    """Return the rows of an RGB PNG written without row filters."""
    width, height = struct.unpack(">II", image[16:24])
    size = struct.unpack(">I", image[33:37])[0]
    data = zlib.decompress(image[41 : 41 + size])
    row = width * 3 + 1
    assert len(data) == row * height
    return [data[start + 1 : start + row] for start in range(0, len(data), row)]


def highlighted_rows(image: bytes) -> list[int]:
    colour = bytes(HIGHLIGHT_RGBA[:3])
    return [n for n, row in enumerate(decode_png(image)) if colour * 5 in row]


def test_passage_is_highlighted_where_the_text_is():
    # pypdf and PDFium break lines differently, so spaces must not matter.
    image, found = draw_page(make_pdf("The deadline is 30 days"), 1, "deadline\nis 30")

    assert found is True
    rows = highlighted_rows(image)
    # The text is at 700 of 792 points from the bottom, drawn at 2 pixels per point.
    assert rows
    assert 160 < min(rows) <= max(rows) < 195


def test_page_without_the_passage_has_no_highlight():
    image, found = draw_page(make_pdf("The deadline is 30 days"), 1, "Other text")

    assert found is False
    assert highlighted_rows(image) == []


def test_broken_file_is_reported():
    with pytest.raises(InvalidDocumentError):
        draw_page(b"%PDF-1.4 broken", 1, "")


def test_pieces_of_one_line_are_joined():
    pieces = [(10, 100, 50, 112), (48, 99, 90, 111), (10, 80, 40, 92)]

    assert merge_lines(pieces) == [(10, 99, 90, 112), (10, 80, 40, 92)]


def test_normalise_ignores_layout_and_ligatures():
    assert normalise("Speci\ufb01c, co-\nmmunity") == "specificcommunity"


def test_passage_is_the_sentence_closest_to_the_answer():
    texts = [
        "The tenant pays rent every month. The notice period is 45 days in writing.",
        "The building has three floors and a garden.",
    ]

    passage = find_passage(
        texts, "How long is the notice?", "The period is 45 days [1]."
    )

    assert passage == "The notice period is 45 days in writing."
    assert find_passage(["Short text"], "Question", "Answer") == "Short text"

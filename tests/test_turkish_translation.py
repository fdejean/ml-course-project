import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "runs/aiaas-deepseek/translate_turkish_charter.py"
SPEC = importlib.util.spec_from_file_location("translate_turkish_charter", SCRIPT)
translation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(translation)


def test_split_translation_blocks_preserves_headings_and_reconstructs():
    source = (
        "# Charter\n\n## Domain 1 — Dignity\n\n*Description.*\n\n"
        "### 1.1 Human Dignity\n\nEvery person has worth.\n\n"
        "### 1.2 Human Rights\n\nRights must be respected."
    )
    segments, blocks = translation.split_translation_blocks(source)
    translated = "".join(
        part if kind == "fixed" else f"Turkish block {part}."
        for kind, part in segments
    )
    assert len(blocks) == 3
    assert "## Domain 1 — Dignity" in translated
    assert "### 1.1 Human Dignity" in translated
    assert translation.article_ids(translated) == ["1.1", "1.2"]


def test_parse_translations_requires_all_ordered_ids():
    blocks = [{"id": 0}, {"id": 1}]
    assert translation.parse_translations(
        '{"translations":[{"id":0,"text":"bir"},{"id":1,"text":"iki"}]}', blocks
    ) == {0: "bir", 1: "iki"}
    with pytest.raises(ValueError):
        translation.parse_translations(
            '{"translations":[{"id":1,"text":"iki"}]}', blocks
        )

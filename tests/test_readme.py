"""QR-08: the public texts say only what the report files say."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_readme import BANNED, check, claims, problems  # noqa: E402


def test_qr08_01_readme_numbers_match_reports() -> None:
    assert check() == []


def test_qr08_01_a_changed_or_new_number_is_caught() -> None:
    readme = claims()
    text = (ROOT / "README.md").read_text()
    assert any("22.5%" in p for p in problems(text.replace("22.5%", "25.5%"), readme, []))
    assert problems(text + "\nIt handles 900 requests per second.", readme, [])
    assert problems(text + "\nNow deployed.", readme, BANNED)


def test_qr08_field_result_is_shown_before_the_results() -> None:
    text = (ROOT / "README.md").read_text()
    assert text.index("22.5%") < text.index("## The problem")
    assert len(re.findall(r"TODO", text)) == 1


def test_links_between_documents_exist() -> None:
    for path in [
        ROOT / "README.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "data").rglob("*.md"),
    ]:
        for target in re.findall(r"\]\((?!https?:|#)([^)#\s]+)", path.read_text()):
            assert (path.parent / target).exists(), (path.name, target)

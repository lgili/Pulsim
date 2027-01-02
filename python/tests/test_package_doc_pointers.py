"""Every ``docs/....md`` page a package message points to exists (an error
pointed users at ``docs/dsed.md``, a page that was never written)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(not (ROOT / "docs").is_dir(), reason="docs/ is not shipped with a pip install")
def test_every_docs_page_quoted_by_the_package_exists():
    quoted = {(m, f.name) for f in (ROOT / "python" / "pulsim").rglob("*.py")
              for m in re.findall(r"docs/[\w./-]+?\.md", f.read_text(encoding="utf-8"))}
    assert quoted, "the scan found no docs/ pointer"
    missing = sorted(q for q in quoted if not (ROOT / q[0]).is_file())
    assert not missing, missing

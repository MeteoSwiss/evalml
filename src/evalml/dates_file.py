"""Initialisation dates from a pinned list file: `dates: {file: /abs/list.txt, sha256: ...}` (board 1274).

One frozen list can then be shared by several experiments. The bytes are checked at every load, so an edited or
swapped list stops the workflow before any job, and the config copy in the provenance records path and sha.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path


class DatesFileError(ValueError):
    pass


def read_dates_file(path: str | Path, sha256: str) -> list[str]:
    """The dates (`YYYY-mm-ddTHH:MM`, one per line; `#` lines and blank lines skipped) of a list with this sha256."""
    p = Path(path)
    if not p.is_file():
        raise DatesFileError(f"dates file {p} not found")
    data = p.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != sha256:
        raise DatesFileError(f"dates file {p}: sha256 {got} is not the pinned {sha256}")
    out = [x for x in (line.strip() for line in data.decode().splitlines()) if x and not x.startswith("#")]
    for x in out:
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d", x):
            raise DatesFileError(f"dates file {p}: {x!r} is not YYYY-mm-ddTHH:MM")
        datetime.fromisoformat(x)
    if not out or len(set(out)) != len(out):
        raise DatesFileError(f"dates file {p}: {'no dates' if not out else 'duplicate dates'}")
    return out

"""Pinned init list (`dates: {file, sha256}`; board 1274)."""

import hashlib

import pytest
from pydantic import ValidationError

from evalml.config import ConfigModel
from evalml.dates_file import DatesFileError, read_dates_file


def _list(tmp_path, text):
    f = tmp_path / "inits.txt"
    f.write_text(text)
    return f, hashlib.sha256(text.encode()).hexdigest()


def test_reads_dates_in_order(tmp_path):
    f, sha = _list(tmp_path, "# rule\n2025-01-01T00:00\n\n2025-01-03T12:00\n")
    assert read_dates_file(f, sha) == ["2025-01-01T00:00", "2025-01-03T12:00"]


def test_any_edit_refuses(tmp_path):
    f, sha = _list(tmp_path, "2025-01-01T00:00\n")
    f.write_text("2025-01-01T00:00\n\n")
    with pytest.raises(DatesFileError, match="is not the pinned"):
        read_dates_file(f, sha)


@pytest.mark.parametrize("text,match", [("# only\n", "no dates"), ("2025-01-01T00:00\n" * 2, "duplicate"),
                                        ("2025-01-01 00\n", "is not YYYY")])
def test_bad_content_refuses(tmp_path, text, match):
    f, sha = _list(tmp_path, text)
    with pytest.raises(DatesFileError, match=match):
        read_dates_file(f, sha)


def test_missing_file_refuses(tmp_path):
    with pytest.raises(DatesFileError, match="not found"):
        read_dates_file(tmp_path / "x", "0" * 64)


def test_config_form(example_config):
    ok = {"file": "/a/b.txt", "sha256": "a" * 64}
    assert ConfigModel.model_validate({**example_config, "dates": ok}).dates.file == "/a/b.txt"
    for bad in ({"file": "b.txt", "sha256": "a" * 64}, {"file": "/a/b.txt"}, {**ok, "sha256": "abc"}):
        with pytest.raises(ValidationError):
            ConfigModel.model_validate({**example_config, "dates": bad})

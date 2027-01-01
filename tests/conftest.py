"""
Shared Pytest Fixtures — Isolates disk-writing adapters so tests never pollute the repository.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from data_voley.api.server import SESSION
from data_voley.vision_detector.dataset_exporter import K1DatasetExporter


@pytest.fixture(autouse=True)
def isolate_session_k1_exporter(tmp_path: Path) -> Iterator[Path]:
    """Redirect SESSION.k1_exporter to a per-test temporary JSONL path."""
    original_exporter = SESSION.k1_exporter
    temp_jsonl = tmp_path / "k1_annotations.jsonl"
    SESSION.k1_exporter = K1DatasetExporter(output_path=temp_jsonl)
    try:
        yield temp_jsonl
    finally:
        SESSION.k1_exporter = original_exporter

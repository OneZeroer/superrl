"""LLM-facing aliases for domain asset/finding models.

``AssetRecord`` / ``FindingRecord`` in ``models.py`` already carry Field
descriptions used by ``@function_tool`` JSON schemas.
"""

from __future__ import annotations

from superrl.runtime.models import AssetRecord as AssetRecordIn
from superrl.runtime.models import FindingRecord as FindingRecordIn

__all__ = [
    "AssetRecordIn",
    "FindingRecordIn",
]

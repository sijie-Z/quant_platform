"""Spreadsheet-cell sanitization shared by compliance and retention exports.

Neutralizes spreadsheet formula injection (CWE-1236). Lives in ``quant_core``
so the standalone package never has to import ``quant_platform``.
"""

from __future__ import annotations

import re
from typing import Any

#: Characters that make spreadsheet software treat a cell as a formula
#: (CWE-1236). Tab and carriage return also start a dangerous cell.
_DANGEROUS_PREFIXES = frozenset("=+-@\t\r")

#: Control characters openpyxl refuses to write anywhere in a cell
#: (IllegalCharacterError). They are removed, not escaped, since they carry
#: no meaning in a compliance record.
_ILLEGAL_XML_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (CWE-1236).

    A leading ``=``, ``+``, ``-``, ``@``, tab or carriage return can turn an
    attacker-controlled cell into a formula that Excel/LibreOffice evaluates
    on open. Prefixing the value with an apostrophe keeps it text; numbers
    are left untouched so they stay numeric. XML-illegal control characters
    are removed first (openpyxl rejects them anywhere in a cell), and a
    dangerous character exposed by that removal is still neutralized. The
    same cell transformation is applied to CSV and XLSX output, so both
    formats carry identical payloads.
    """
    if not isinstance(value, str) or not value:
        return value
    text = _ILLEGAL_XML_CHARS.sub("", value)
    if not text:
        return ""
    if text[0] in _DANGEROUS_PREFIXES or ord(text[0]) < 0x20:
        return "'" + text
    return text

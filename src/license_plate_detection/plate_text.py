"""Conservative cleanup and display formatting for Vietnamese plate-like text."""

from __future__ import annotations

import re

NON_ALNUM = re.compile(r"[^A-Z0-9]")
# This is deliberately a loose shape check, not an authoritative legal validator.
VN_PLATE_SHAPE = re.compile(r"^\d{2}[A-Z](?:[A-Z0-9])?\d{4,6}$")


def normalize_plate_text(value: str | None) -> str:
    """Keep only uppercase ASCII letters and digits.

    We intentionally do not convert O↔0 or I↔1 automatically because changing a
    valid character is worse than returning the raw OCR result.
    """

    if not value:
        return ""
    return NON_ALNUM.sub("", value.upper())


def looks_like_vietnamese_plate(value: str | None) -> bool:
    text = normalize_plate_text(value)
    return bool(VN_PLATE_SHAPE.fullmatch(text))


def format_vietnamese_plate(value: str | None) -> str:
    """Format common 1-line/2-line OCR output for display.

    Examples:
        30A12345   -> 30A-123.45
        59X112345  -> 59X1-123.45
        30LD12345  -> 30LD-123.45

    The function preserves uncertain strings rather than forcing a legal format.
    """

    text = normalize_plate_text(value)
    if not looks_like_vietnamese_plate(text):
        return text

    # Nine-character forms commonly have a four-character series prefix:
    # 59X1 (motorbike) or 30LD (special series). Eight-character car plates use 30A.
    prefix_len = 4 if len(text) >= 9 else 3
    prefix, serial = text[:prefix_len], text[prefix_len:]

    if len(serial) >= 5:
        serial = f"{serial[:-2]}.{serial[-2:]}"
    return f"{prefix}-{serial}"


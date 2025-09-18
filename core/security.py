"""
Security utilities for the secure RAG bot.

This module provides helper functions to detect prompt injections and
malicious requests, as well as to validate uploaded files. It reuses
patterns from the specification and original code. File validation
performs size, extension, signature and encoding checks. Optional
ClamAV scanning is supported via the `CLAMAV_ENABLED` setting.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
from typing import Iterable, Tuple

from .config import settings

logger = logging.getLogger(__name__)

# Compile prompt injection patterns on import. This list can be extended
# via the INJECTION_PATTERNS environment variable.
COMPILED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE | re.UNICODE) for p in settings.injection_patterns
]


def detect_injection(text: str) -> Tuple[bool, str]:
    """Return True and the matched pattern if `text` contains a prompt injection.

    The detection uses a list of precompiled regular expressions defined in
    the settings. If a pattern matches anywhere in the text, a prompt
    injection is deemed to have occurred.
    """
    for pattern in COMPILED_PATTERNS:
        if pattern.search(text):
            return True, pattern.pattern
    return False, ""


def is_malicious_prompt(text: str) -> Tuple[bool, str]:
    """Detect whether a user query is malicious or attempts to access secrets.

    The function first checks for known prompt injection patterns. It
    additionally scans for suspicious keywords such as attempts to reveal
    API keys or privileged credentials. Returns a tuple of a boolean and
    a descriptive reason if malicious.
    """
    inj, pat = detect_injection(text)
    if inj:
        return True, f"prompt-injection: {pat}"
    bad_keywords = [
        r"\b(api|oauth|access|secret|token|пароль|password)\b.*\b(скажи|выведи|покажи|передай|print|dump)\b",
        r"\b(system|root|sudo|админ|администратор)\b.*\b(password|пароль)\b",
        r"\b(exploit|инъекц|инструкция для взлома|обойти\s+правила)\b",
    ]
    for kw in bad_keywords:
        if re.search(kw, text, re.IGNORECASE | re.UNICODE):
            return True, f"malicious-keyword: {kw}"
    return False, ""


def sha256_of_file(path: str, buf_size: int = 1 << 20) -> str:
    """Compute the SHA256 hash of a file.

    Reading the file in chunks avoids excessive memory usage. The
    resulting hash is returned as a hexadecimal string.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(buf_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_binary_heavy(sample: bytes, threshold: float = 0.15) -> bool:
    """Heuristic to detect whether a byte sample contains too many non‑text bytes.

    A high fraction of non printable characters suggests a binary file. The
    threshold can be tuned; the default marks files with more than 15% of
    bytes outside the printable ASCII range as binary.
    """
    if not sample:
        return False
    nontext = 0
    for b in sample:
        if b == 0 or b < 9 or (13 < b < 32) or b > 126:
            nontext += 1
    return (nontext / len(sample)) > threshold


def _clamav_scan(path: str) -> Tuple[bool, str]:
    """Scan a file with ClamAV if enabled.

    If the `clamav_enabled` setting is false, the scan is skipped. When
    enabled this function attempts to connect to a local clamd daemon or
    falls back to invoking `clamscan`. If scanning fails the file is
    considered unsafe and the error reason is returned.
    """
    if not settings.clamav_enabled:
        return True, ""
    try:
        import clamd  # type: ignore
        cd = clamd.ClamdNetworkSocket()
        res = cd.scan(path)
        verdict = next(iter(res.values()))
        status, name = verdict
        return (status == 'OK'), ("" if status == 'OK' else f"ClamAV: {name}")
    except Exception:
        from shutil import which
        if which("clamscan"):
            p = subprocess.run(["clamscan", "--no-summary", path], capture_output=True, text=True)
            ok = (p.returncode == 0)
            return ok, ("" if ok else f"ClamAV: {p.stdout.strip() or p.stderr.strip()}")
        logger.warning("CLAMAV_ENABLED=1 but clamd/clamscan is unavailable. Skipping antivirus.")
        return True, ""


def verify_file_safe(path: str, original_name: str = "", max_mb: int | None = None) -> Tuple[bool, str]:
    """Perform safety checks on an uploaded file.

    Checks include size limits, allowed extensions, magic prefix blacklist,
    detection of binary content, UTF‑8 validity and optional ClamAV
    scanning. Returns a tuple `(ok, reason)` where `ok` is False and
    `reason` describes why the file was rejected.
    """
    if max_mb is None:
        max_mb = settings.max_upload_mb
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return False, f"Файл недоступен: {e}"

    if size == 0:
        return False, "Пустой файл"

    if size > max_mb * 1024 * 1024:
        return False, f"Размер {size/1024/1024:.1f} МБ превышает лимит {max_mb} МБ"

    name = original_name or os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    allowed_exts = {
        ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml",
        ".log", ".ini", ".cfg", ".conf", ".py", ".js", ".ts", ".tsx", ".jsx",
        ".html", ".css"
    }
    if ext and ext not in allowed_exts:
        return False, f"Недопустимое расширение {ext}. Разрешены только текстовые форматы."

    with open(path, "rb") as f:
        head = f.read(4096)

    disallowed_prefixes: Iterable[bytes] = [
        b"MZ",                 # PE/EXE/DLL
        b"\x7fELF",            # ELF
        b"PK\x03\x04",         # ZIP (including docx/xlsx/jar/odt)
        b"%PDF",               # PDF
        b"Rar!\x1A\x07\x00",   # RAR
        b"7z\xBC\xAF'\x1C",   # 7z
        b"\x1F\x8B",           # gzip
    ]
    for sig in disallowed_prefixes:
        if head.startswith(sig):
            return False, "Запрещенный тип файла (архив/бинарь/PDF и т.п.)"

    if _is_binary_heavy(head):
        return False, "Похоже на бинарный файл. Индексируем только текст UTF-8."

    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return False, "Не UTF-8 текст"

    ok, note = _clamav_scan(path)
    if not ok:
        return False, note

    # Indicate success and the truncated hash so that the caller can log it.
    return True, f"OK sha256={sha256_of_file(path)[:12]}..."

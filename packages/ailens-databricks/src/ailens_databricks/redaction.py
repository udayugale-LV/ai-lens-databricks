"""Redaction applied to every span before it leaves the process.

Always on: values under secret-looking keys, credentials inside connection strings, Databricks
personal access tokens, bearer tokens and common API-key shapes. Optional (per app, in
ailens.yaml): e-mail addresses and phone numbers in free text.

Masking never raises: on any internal error the whole value becomes the redaction marker, so a
bug can hide data but never leak it.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

REDACTED = "**REDACTED**"

DEFAULT_SECRET_KEYS = {
    "connection_string", "conn_str", "password", "passwd", "pwd", "secret", "secret_key",
    "client_secret", "api_key", "apikey", "access_token", "refresh_token", "id_token", "token",
    "authorization", "auth", "private_key", "credentials", "x-api-key",
}

_CONN_CREDS = re.compile(r"(?P<scheme>[a-zA-Z][\w+.-]*://)[^/\s'\"@]*:[^/\s'\"@]*@")
_PATTERNS = [
    (re.compile(r"\bdapi[0-9a-f]{32}(?:-\d+)?\b"), REDACTED),                     # Databricks PAT
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{16,}=*"), "Bearer " + REDACTED),
    (re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9\-_]{20,}\b"), REDACTED),               # OpenAI/Anthropic
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"), REDACTED),                       # Google API key
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),                             # AWS key id
]
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")


class Redactor:
    def __init__(self, extra_secret_keys: Optional[Iterable[str]] = None,
                 mask_emails: bool = False, mask_phones: bool = False, max_depth: int = 12):
        self.keys = {k.lower() for k in DEFAULT_SECRET_KEYS} | {k.lower() for k in (extra_secret_keys or [])}
        self.mask_emails = mask_emails
        self.mask_phones = mask_phones
        self.max_depth = max_depth

    def mask_str(self, s: str) -> str:
        s = _CONN_CREDS.sub(lambda m: f"{m.group('scheme')}{REDACTED}@", s)
        for pat, repl in _PATTERNS:
            s = pat.sub(repl, s)
        if self.mask_emails:
            s = _EMAIL.sub("[EMAIL]", s)
        if self.mask_phones:
            s = _PHONE.sub("[PHONE]", s)
        return s

    def mask(self, data: Any) -> Any:
        try:
            return self._mask(data, 0)
        except Exception:
            return REDACTED

    def _mask(self, data: Any, depth: int) -> Any:
        if depth > self.max_depth:
            return REDACTED  # never export deep structures we did not inspect
        if isinstance(data, dict):
            return {
                k: (REDACTED if isinstance(k, str) and k.lower() in self.keys else self._mask(v, depth + 1))
                for k, v in data.items()
            }
        if isinstance(data, (list, tuple)):
            return [self._mask(x, depth + 1) for x in data]
        if isinstance(data, str):
            return self.mask_str(data)
        return data

    def span_processor(self):
        """An MLflow span processor that masks inputs, outputs and non-MLflow attributes."""
        redactor = self

        def _process(span: Any) -> None:
            try:
                if span.inputs is not None:
                    span.set_inputs(redactor.mask(span.inputs))
                if span.outputs is not None:
                    span.set_outputs(redactor.mask(span.outputs))
                for key, value in list((getattr(span, "attributes", None) or {}).items()):
                    if not isinstance(key, str) or key.startswith("mlflow."):
                        continue
                    masked = REDACTED if key.lower() in redactor.keys else redactor.mask(value)
                    if masked != value:
                        span.set_attribute(key, masked)
            except Exception:
                try:
                    span.set_inputs(REDACTED)
                    span.set_outputs(REDACTED)
                except Exception:
                    pass

        return _process

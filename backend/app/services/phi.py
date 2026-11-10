"""Reversible pseudonymisation of direct identifiers before text leaves the trust boundary.

Clinical content (labs, findings, medications) is kept because the model needs it to reason.
Direct identifiers (names, MRN, SSN, phone, email, street address) become stable placeholders,
and the placeholders are restored in the model's answer before it reaches the user.
"""

import re
from dataclasses import dataclass, field

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|Medical Record(?: Number)?|Patient ID)[:#\s]*([A-Z0-9-]{4,})\b", re.I)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")),
    ("ADDRESS", re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Blvd|Court|Ct)\b\.?"
    )),
]


@dataclass
class Pseudonymizer:
    known_names: list[str] = field(default_factory=list)
    _forward: dict[str, str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def _token(self, kind: str, value: str) -> str:
        if value not in self._forward:
            self._counters[kind] = self._counters.get(kind, 0) + 1
            self._forward[value] = f"[{kind}_{self._counters[kind]}]"
        return self._forward[value]

    def redact(self, text: str) -> str:
        for name in sorted({n for n in self.known_names if n and len(n) > 2}, key=len, reverse=True):
            text = re.sub(re.escape(name), lambda m, n=name: self._token("PATIENT", n), text, flags=re.I)
            for part in name.split():
                if len(part) > 2:
                    text = re.sub(rf"\b{re.escape(part)}\b", lambda m, p=part: self._token("NAME", p), text)
        for kind, pat in _PATTERNS:
            text = pat.sub(lambda m, k=kind: self._token(k, m.group(0)), text)
        return text

    def restore(self, text: str) -> str:
        for value, token in self._forward.items():
            text = text.replace(token, value)
        return text

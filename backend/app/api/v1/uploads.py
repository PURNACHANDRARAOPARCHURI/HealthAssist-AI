"""Shared upload validation: size limits, magic-byte sniffing (never trust the client's
Content-Type), and content hashing for deduplication."""

import hashlib

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings

_MAGIC = {
    b"%PDF": "application/pdf",
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"II*\x00": "image/tiff",
    b"MM\x00*": "image/tiff",
}


def sniff(data: bytes) -> str | None:
    for magic, ctype in _MAGIC.items():
        if data.startswith(magic):
            return ctype
    if len(data) > 132 and data[128:132] == b"DICM":
        return "application/dicom"
    try:
        data[:4096].decode("utf-8")
        return "text/plain"
    except UnicodeDecodeError:
        return None


async def read_validated(file: UploadFile, allowed: set[str]) -> tuple[bytes, str, str]:
    limit = settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"Max {settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")
    ctype = sniff(data)
    if ctype not in allowed:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported file type: {ctype}")
    return data, ctype, hashlib.sha256(data).hexdigest()

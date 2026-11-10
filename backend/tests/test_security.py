import uuid

import jwt
import pytest

from app.core.security import (
    create_access_token,
    decode_access_token,
    has_permission,
    hash_password,
    verify_password,
)


def test_password_hashing():
    h = hash_password("correct horse battery")
    assert verify_password("correct horse battery", h)
    assert not verify_password("wrong", h)


def test_access_token_roundtrip_and_type():
    uid = uuid.uuid4()
    payload = decode_access_token(create_access_token(uid, "clinician"))
    assert payload["sub"] == str(uid) and payload["role"] == "clinician"
    with pytest.raises(jwt.PyJWTError):
        decode_access_token("not-a-token")


def test_rbac_least_privilege():
    assert has_permission("admin", "anything")
    assert has_permission("clinician", "records:write")
    assert not has_permission("researcher", "records:read")
    assert not has_permission("patient", "images:upload")

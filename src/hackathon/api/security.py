"""Parola özetleme ve imzalı oturum token'ı (yalnızca standart kütüphane)."""
import base64
import hashlib
import hmac
import json
import os
import secrets
import time

from fastapi import Header, HTTPException

from . import config as C


def _load_secret() -> bytes:
    if os.getenv("ROTA_SECRET_KEY"):
        return os.environ["ROTA_SECRET_KEY"].encode()
    p = C.DATA_DIR / ".secret"
    if not p.exists():
        p.write_bytes(secrets.token_bytes(32))
        p.chmod(0o600)
    return p.read_bytes()


SECRET = _load_secret()


def hash_password(password: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    salt = salt or os.urandom(16)
    return salt, hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)


def check_password(password: str, salt: bytes, pw_hash: bytes) -> bool:
    return hmac.compare_digest(hash_password(password, salt)[1], pw_hash)


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(username: str) -> str:
    body = _b64(json.dumps({"sub": username, "exp": int(time.time()) + C.TOKEN_TTL}).encode())
    sig = _b64(hmac.new(SECRET, body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(token: str) -> str | None:
    try:
        body, sig = token.split(".")
        good = _b64(hmac.new(SECRET, body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, good):
            return None
        data = json.loads(_unb64(body))
        return data["sub"] if data["exp"] > time.time() else None
    except Exception:
        return None


def require_admin(authorization: str | None = Header(default=None)) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        user = read_token(authorization[7:].strip())
        if user:
            return user
    raise HTTPException(401, "Oturum gerekli", headers={"WWW-Authenticate": "Bearer"})

# -*- coding: utf-8 -*-
"""Location: ./tests/live_gateway/sso/test_keycloak_api_audience_env_e2e.py
Copyright contributors to the MCP-CONTEXT-FORGE project
SPDX-License-Identifier: Apache-2.0

Black-box check for ``SSO_KEYCLOAK_API_AUDIENCE``.

The gateway runs as a subprocess with a private SQLite DB. A loopback stub serves
the Keycloak discovery document and the JWKS, and the test signs access tokens
with the matching key. No admin API call sets the provider trust.
"""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import threading
import time

# Third-Party
from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import jwt
import pytest

pytestmark = pytest.mark.e2e
_REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIENCE = "mcp-gateway-api"
REALM_PATH = "/realms/mcp-gateway"


class _KeycloakStub:
    """Loopback issuer with one signing key."""

    def __init__(self) -> None:
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = {**json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self._key.public_key())), "kid": "test-key", "use": "sig", "alg": "RS256"}
        documents: dict[str, dict] = {f"{REALM_PATH}/certs": {"keys": [jwk]}}

        class Handler(BaseHTTPRequestHandler):
            """Serve the discovery document and the JWKS."""

            def do_GET(self) -> None:  # noqa: N802 - stdlib hook name
                """Return a known document or 404."""
                document = documents.get(self.path)
                if document is None:
                    self.send_error(404)
                    return
                body = json.dumps(document).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                """Suppress access logs."""

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.issuer = f"{self.base_url}{REALM_PATH}"
        documents[f"{REALM_PATH}/.well-known/openid-configuration"] = {
            "issuer": self.issuer,
            "authorization_endpoint": f"{self.issuer}/auth",
            "token_endpoint": f"{self.issuer}/token",
            "userinfo_endpoint": f"{self.issuer}/userinfo",
            "jwks_uri": f"{self.issuer}/certs",
        }

    def access_token(self, audience: str) -> str:
        """Return a signed access token of a human user for ``audience``."""
        now = int(time.time())
        claims = {
            "iss": self.issuer,
            "aud": audience,
            "sub": "7f0c2f0e-user",
            "azp": "web-ui",
            "typ": "Bearer",
            "email": "user@example.com",
            "email_verified": True,
            "preferred_username": "user",
            "iat": now,
            "exp": now + 600,
        }
        return jwt.encode(claims, self._key, algorithm="RS256", headers={"kid": "test-key"})


@pytest.fixture
def keycloak() -> Iterator[_KeycloakStub]:
    """Run the Keycloak stub for one test."""
    stub = _KeycloakStub()
    thread = threading.Thread(target=stub.server.serve_forever, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        stub.server.shutdown()
        stub.server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def gateway_env(tmp_path: Path, keycloak: _KeycloakStub) -> dict[str, str]:
    """Return the environment that each gateway start of one test shares, with its database."""
    return {
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(_REPO_ROOT),
        "DATABASE_URL": f"sqlite:///{tmp_path / 'gateway.db'}",
        "CACHE_TYPE": "memory",
        "REDIS_URL": "",
        "JWT_SECRET_KEY": secrets.token_urlsafe(48),
        "AUTH_ENCRYPTION_SECRET": secrets.token_urlsafe(48),
        "PLATFORM_ADMIN_PASSWORD": secrets.token_urlsafe(32),
        "DEFAULT_USER_PASSWORD": secrets.token_urlsafe(32),
        "PLATFORM_ADMIN_EMAIL": "admin@example.com",
        "AUTH_REQUIRED": "true",
        "MCPGATEWAY_UI_ENABLED": "false",
        "MCPGATEWAY_A2A_ENABLED": "false",
        "SSO_ENABLED": "true",
        "SSO_KEYCLOAK_ENABLED": "true",
        "SSO_KEYCLOAK_BASE_URL": keycloak.base_url,
        "SSO_KEYCLOAK_REALM": "mcp-gateway",
        "SSO_KEYCLOAK_CLIENT_ID": "web-ui",
        "SSO_KEYCLOAK_CLIENT_SECRET": secrets.token_urlsafe(32),
        "SSO_API_TOKEN_AUTH_ENABLED": "true",
        "PLUGINS_ENABLED": "false",
        "OBSERVABILITY_ENABLED": "false",
        "LOG_LEVEL": "WARNING",
        "PYTHONUNBUFFERED": "1",
    }


@contextmanager
def _running_gateway(env: dict[str, str], log_path: Path) -> Iterator[httpx.Client]:
    """Run a gateway until the block ends and yield an anonymous client."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "mcpgateway.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=log_path.parent,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15, trust_env=False) as client:
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    assert process.poll() is None, log_path.read_text(encoding="utf-8")[-5000:]
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.1)
                else:
                    pytest.fail(f"Gateway startup timed out: {log_path.read_text(encoding='utf-8')[-5000:]}")
                yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def _profile(client: httpx.Client, token: str) -> httpx.Response:
    """Request the caller's profile with a bearer token."""
    return client.get("/auth/email/me", headers={"Authorization": f"Bearer {token}"})


def test_audience_variable_trusts_keycloak_tokens_at_startup(tmp_path: Path, keycloak: _KeycloakStub, gateway_env: dict[str, str]) -> None:
    """The variable opts in an existing provider at the next start, only for tokens with its audience."""
    token = keycloak.access_token(AUDIENCE)

    with _running_gateway(gateway_env, tmp_path / "without-variable.log") as client:
        rejected = _profile(client, token)
        assert rejected.status_code == 401, rejected.text

    with _running_gateway({**gateway_env, "SSO_KEYCLOAK_API_AUDIENCE": AUDIENCE}, tmp_path / "with-variable.log") as client:
        accepted = _profile(client, token)
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["email"] == "user@example.com"

        other_app = _profile(client, keycloak.access_token("another-app"))
        assert other_app.status_code == 401, other_app.text

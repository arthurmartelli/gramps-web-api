"""Tests for exchanging an OIDC provider's access token at /oidc/exchange/."""

import base64
import json
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from flask_jwt_extended import decode_token

from gramps_webapi.auth import (
    add_user,
    create_oidc_account,
    get_guid,
    get_permissions,
    get_user_details,
    modify_user,
)
from gramps_webapi.auth.const import ROLE_DISABLED, ROLE_EDITOR

from . import BASE_URL, get_test_client

EXCHANGE_URL = BASE_URL + "/oidc/exchange/"
OIDC = "gramps_webapi.api.resources.oidc"


def _jwt(**claims):
    """Return a JWT-shaped token with these claims; the provider is mocked."""
    payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=")
    return f"header.{payload.decode()}.signature"


class TestOIDCExchange(unittest.TestCase):
    """Test cases for POST /oidc/exchange/."""

    @classmethod
    def setUpClass(cls):
        """Test class setup."""
        cls.client = get_test_client()
        cls.app = cls.client.application

    def setUp(self):
        """Enable the exchange for the mcp client, with a mocked provider."""
        self.app.config["OIDC_EXCHANGE_AUDIENCES"] = ["mcp"]
        self.app.config["OIDC_EXCHANGE_SUBJECT_CLAIM"] = "sub"
        self.provider = MagicMock()
        patches = [
            patch(f"{OIDC}.is_oidc_enabled", return_value=True),
            patch(f"{OIDC}.get_available_oidc_providers", return_value=["custom"]),
            patch(f"{OIDC}._get_oidc_client", return_value=(self.provider, {})),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.app.config.update, OIDC_EXCHANGE_AUDIENCES=[])

    def _add_user(self, role=ROLE_EDITOR, subject=None):
        """Add a user linked to subject and return (name, subject)."""
        name = f"exchange-{uuid4().hex[:8]}"
        subject = subject or f"sub-{uuid4().hex}"
        with self.app.app_context():
            tree = get_user_details("owner")["tree"]
            add_user(name=name, password="secret", role=role, tree=tree)
            create_oidc_account(get_guid(name), "custom", subject)
        return name, subject

    def _exchange(self, userinfo, token=None):
        """Exchange token, which the provider answers with userinfo."""
        self.provider.userinfo.return_value = userinfo
        return self.client.post(EXCHANGE_URL, json={"token": token or _jwt(aud="mcp")})

    def test_returns_a_token_for_the_linked_account(self):
        """The token is the linked account's, with its permissions."""
        name, subject = self._add_user()
        rv = self._exchange({"sub": subject})
        self.assertEqual(rv.status_code, 200)
        self.assertEqual(rv.json["token_type"], "Bearer")
        self.assertNotIn("refresh_token", rv.json)
        with self.app.app_context():
            claims = decode_token(rv.json["access_token"])
            self.assertEqual(claims["sub"], str(get_guid(name)))
            tree = get_user_details(name)["tree"]
            self.assertEqual(
                set(claims["permissions"]), set(get_permissions(name, tree))
            )

    def test_passes_the_token_to_the_provider(self):
        """The provider's userinfo endpoint checks the token."""
        _, subject = self._add_user()
        token = _jwt(aud="mcp", nonce=uuid4().hex)
        self._exchange({"sub": subject}, token=token)
        self.provider.userinfo.assert_called_once_with(
            token={"access_token": token, "token_type": "Bearer"}
        )

    def test_token_works_on_the_api(self):
        """The exchanged token reads the tree."""
        _, subject = self._add_user()
        token = self._exchange({"sub": subject}).json["access_token"]
        rv = self.client.get(
            BASE_URL + "/people/", headers={"Authorization": f"Bearer {token}"}
        )
        self.assertEqual(rv.status_code, 200)

    def test_matches_the_configured_subject_claim(self):
        """With a subject claim set, that claim finds the identity."""
        _, subject = self._add_user(subject=f"user-{uuid4().hex[:8]}")
        self.app.config["OIDC_EXCHANGE_SUBJECT_CLAIM"] = "preferred_username"
        rv = self._exchange({"sub": "hashed-id", "preferred_username": subject})
        self.assertEqual(rv.status_code, 200)

    def test_accepts_a_listed_client_by_azp(self):
        """A token whose authorized party is listed is taken."""
        _, subject = self._add_user()
        rv = self._exchange({"sub": subject}, token=_jwt(aud="api", azp="mcp"))
        self.assertEqual(rv.status_code, 200)

    def test_off_without_audiences(self):
        """Without OIDC_EXCHANGE_AUDIENCES there is no exchange."""
        self.app.config["OIDC_EXCHANGE_AUDIENCES"] = []
        _, subject = self._add_user()
        rv = self._exchange({"sub": subject})
        self.assertEqual(rv.status_code, 404)
        self.provider.userinfo.assert_not_called()

    def test_refuses_a_token_the_provider_refuses(self):
        """A token the provider's userinfo endpoint refuses gets 401."""
        self.provider.userinfo.side_effect = Exception("401 Unauthorized")
        rv = self.client.post(EXCHANGE_URL, json={"token": _jwt(aud="mcp")})
        self.assertEqual(rv.status_code, 401)

    def test_refuses_a_token_for_another_client(self):
        """A token issued to a client not listed gets 403."""
        _, subject = self._add_user()
        rv = self._exchange({"sub": subject}, token=_jwt(aud="other", azp="other"))
        self.assertEqual(rv.status_code, 403)

    def test_refuses_an_opaque_token(self):
        """A token whose client can't be read gets 403."""
        _, subject = self._add_user()
        rv = self._exchange({"sub": subject}, token="opaque-token")
        self.assertEqual(rv.status_code, 403)

    def test_refuses_an_unlinked_identity_without_creating_one(self):
        """An identity with no account gets 403, and no account is made."""
        with self.app.app_context():
            from gramps_webapi.auth import get_all_user_details

            before = len(get_all_user_details(tree=None))
        rv = self._exchange({"sub": f"sub-{uuid4().hex}"})
        self.assertEqual(rv.status_code, 403)
        with self.app.app_context():
            self.assertEqual(len(get_all_user_details(tree=None)), before)

    def test_refuses_a_disabled_account(self):
        """A linked but disabled account gets 403."""
        name, subject = self._add_user()
        with self.app.app_context():
            modify_user(name=name, role=ROLE_DISABLED)
        rv = self._exchange({"sub": subject})
        self.assertEqual(rv.status_code, 403)

    def test_requires_a_token(self):
        """A missing or empty token is rejected before the provider is asked."""
        self.assertEqual(self.client.post(EXCHANGE_URL, json={}).status_code, 422)
        rv = self.client.post(EXCHANGE_URL, json={"token": ""})
        self.assertEqual(rv.status_code, 422)
        self.provider.userinfo.assert_not_called()

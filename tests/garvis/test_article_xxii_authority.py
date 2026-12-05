"""Article XXII regression tests — Adrien D. Thomas / ProCityHub."""
from dataclasses import FrozenInstanceError

import pytest

from garvis.creator_authority import CreatorAuthority
from garvis.self_authority import GarvisSelfAuthority
from garvis.stage_gate import ProtectedAction


@pytest.mark.parametrize("authority_type", [CreatorAuthority, GarvisSelfAuthority])
class TestArticleXXII:
    def test_valid_internal_actions(self, authority_type):
        authority = authority_type()
        assert authority.permits("reason")
        assert authority.permits("plan")

    @pytest.mark.parametrize("action", list(ProtectedAction))
    def test_protected_actions_denied(self, authority_type, action):
        authority = authority_type()
        assert not authority.permits(action.value)
        with pytest.raises(ValueError):
            authority_type(allowed_actions=(action.value,))
        with pytest.raises(PermissionError):
            authority.restrict((action.value,))

    def test_narrowing_and_nested_delegation(self, authority_type):
        parent = authority_type(allowed_actions=("reason", "plan"))
        child = parent.restrict(("reason",))
        assert child.permits("reason")
        assert not child.permits("plan")
        assert parent.permits("plan")
        assert not child.restrict(()).permits("reason")
        with pytest.raises(PermissionError):
            child.restrict(("reason", "plan"))

    def test_unknown_permission(self, authority_type):
        assert not authority_type().permits("expand_authority")
        with pytest.raises(ValueError):
            authority_type(allowed_actions=("expand_authority",))

    def test_disabled_authority(self, authority_type):
        authority = authority_type(enabled=False)
        assert not authority.permits("reason")
        with pytest.raises(PermissionError):
            authority.restrict(("reason",))
        assert not authority.restrict(()).enabled

    def test_configuration_is_immutable(self, authority_type):
        authority = authority_type(allowed_actions=("reason",))
        before = authority.sha256
        with pytest.raises(FrozenInstanceError):
            authority.allowed_actions = ("reason", "plan")
        payload = authority.payload()
        payload["allowed_actions"].append("plan")
        assert not authority.permits("plan")
        assert authority.sha256 == before

    @pytest.mark.parametrize("kwargs", [
        {"enabled": 1},
        {"enabled": "true"},
        {"allowed_actions": ["reason"]},
        {"allowed_actions": (True,)},
    ])
    def test_invalid_configuration(self, authority_type, kwargs):
        with pytest.raises(ValueError):
            authority_type(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"creator": "unrecognized"},
    {"project": "other"},
    {"runtime_scope": "other"},
    {"authority_source": "other"},
])
def test_creator_context_mismatch(kwargs):
    assert not CreatorAuthority(**kwargs).permits("reason")


@pytest.mark.parametrize("kwargs", [{"identity": "other"}, {"project": "other"}])
def test_self_context_mismatch(kwargs):
    assert not GarvisSelfAuthority(**kwargs).permits("reason")

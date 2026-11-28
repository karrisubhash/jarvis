import pytest

from app.observability.redaction import REDACTED, redact, redact_text
from app.security.confirmation import ConfirmationRequest, parse_yes_no
from app.security.killswitch import KillSwitch, parse_hotkey
from app.security.permissions import Decision, PermissionPolicy
from app.security.risk import RiskLevel


class TestPermissionPolicy:
    @pytest.mark.parametrize("risk, expected", [
        (RiskLevel.READ_ONLY, Decision.ALLOW),
        (RiskLevel.LOW, Decision.ALLOW),
        (RiskLevel.SENSITIVE, Decision.CONFIRM),
        (RiskLevel.DESTRUCTIVE, Decision.CONFIRM),
        (RiskLevel.RESTRICTED, Decision.BLOCK),
    ])
    def test_default_levels(self, risk, expected):
        assert PermissionPolicy().evaluate("tool", risk).decision is expected

    def test_read_only_mode_confirms_everything_that_changes_state(self):
        policy = PermissionPolicy(auto_approve_max_risk=0)
        assert policy.evaluate("t", RiskLevel.READ_ONLY).decision is Decision.ALLOW
        assert policy.evaluate("t", RiskLevel.LOW).decision is Decision.CONFIRM

    def test_allow_override_cannot_bypass_destructive_or_restricted(self):
        policy = PermissionPolicy(tool_overrides={"t": "allow"})
        assert policy.evaluate("t", RiskLevel.SENSITIVE).decision is Decision.ALLOW
        assert policy.evaluate("t", RiskLevel.DESTRUCTIVE).decision is Decision.CONFIRM
        assert policy.evaluate("t", RiskLevel.RESTRICTED).decision is Decision.BLOCK

    def test_block_and_confirm_overrides(self):
        policy = PermissionPolicy(tool_overrides={"a": "block", "b": "confirm"})
        assert policy.evaluate("a", RiskLevel.READ_ONLY).decision is Decision.BLOCK
        assert policy.evaluate("b", RiskLevel.READ_ONLY).decision is Decision.CONFIRM

    def test_auto_approve_cannot_cover_destructive(self):
        with pytest.raises(ValueError):
            PermissionPolicy(auto_approve_max_risk=3)


class TestConfirmation:
    @pytest.mark.parametrize("text, expected", [
        ("Yes.", True), ("yeah go ahead", True), ("Sure, do it", True), ("OK", True),
        ("No.", False), ("don't", False), ("cancel that", False), ("no, go ahead", False),
        ("yes... actually wait", False), ("", None), (None, None), ("what time is it", None),
    ])
    def test_parse_yes_no(self, text, expected):
        assert parse_yes_no(text) is expected

    def test_destructive_question_says_so(self):
        request = ConfirmationRequest("t", "delete 3 files", RiskLevel.DESTRUCTIVE, "")
        assert request.question.startswith("This is destructive.")


class TestRedaction:
    def test_api_keys_and_tokens(self):
        text = "key sk-ant-api03-abcdefghijklmnop and ghp_abcdefghijklmnopqrstuvwxyz123 Bearer abcdefghijklmnopqrstu"
        out = redact_text(text)
        assert "sk-ant" not in out and "ghp_" not in out and "abcdefghijklmnopqrstu" not in out
        assert out.count(REDACTED) == 3

    def test_groq_and_google_keys(self):
        out = redact_text("groq gsk_" + "a1" * 26 + " google AIza" + "Sy_b-" * 7 + " new AQ.Ab8" + "x-Y_z" * 8)
        assert out == f"groq {REDACTED} google {REDACTED} new {REDACTED}"

    def test_assignments(self):
        assert redact_text("password=hunter2 user=bob") == f"password={REDACTED} user=bob"

    def test_sensitive_keys_in_nested_structures(self):
        data = {"user": "bob", "api_key": "x", "nested": [{"password": "p", "path": "C:/x"}]}
        assert redact(data) == {"user": "bob", "api_key": REDACTED,
                                "nested": [{"password": REDACTED, "path": "C:/x"}]}

    def test_ordinary_text_untouched(self):
        assert redact_text("open VS Code and the author's notes") == "open VS Code and the author's notes"


class TestKillSwitch:
    def test_parse_hotkey(self):
        assert parse_hotkey("ctrl+alt+j") == (0x0002 | 0x0001, ord("J"))
        assert parse_hotkey("Ctrl + Shift + F12") == (0x0002 | 0x0004, 0x7B)

    @pytest.mark.parametrize("spec", ["j", "ctrl+", "hyper+j", "ctrl+enter"])
    def test_invalid_hotkeys(self, spec):
        with pytest.raises(ValueError):
            parse_hotkey(spec)

    def test_registers_and_unregisters(self):
        switch = KillSwitch("ctrl+alt+shift+f11", on_trigger=lambda: None)
        try:
            assert switch.start() is True
        finally:
            switch.stop()
        # The same hotkey can be registered again once released.
        again = KillSwitch("ctrl+alt+shift+f11", on_trigger=lambda: None)
        try:
            assert again.start() is True
        finally:
            again.stop()

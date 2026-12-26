"""Modelfile-level system prompt: defined at deploy, uneditable by users.

JD direction Dec 18 2026: system prompt is defined at modelfile level and
100% uneditable from the user side once the model is deployed.

Enforcement model:
- The deployed system prompt is set once, at model construction/load, from
  the modelfile (config), and frozen: no setter, mutation raises.
- User input arrives as user-role content only. Any user-supplied
  "system" role message is demoted to plain user content (it can never
  replace, prepend to, or edit the modelfile system prompt), and reserved
  special token ids in user token streams are stripped so a user cannot
  forge a system turn at the token level.
- Prompt assembly is always: [modelfile system tokens] + [user tokens].
  There is no API parameter through which a caller at inference time can
  supply or override the system segment.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


class SystemPromptLockedError(RuntimeError):
    """Raised on any attempt to mutate the deployed system prompt."""


@dataclass(frozen=True)
class ModelfileSystemPrompt:
    """Immutable deployed system prompt (text + pre-tokenized form)."""

    text: str
    token_ids: tuple = ()

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def __post_init__(self):
        object.__setattr__(self, "token_ids", tuple(int(t) for t in self.token_ids))


class SystemPromptLock:
    """Holds the modelfile system prompt; set-once, then frozen forever."""

    __slots__ = ("_prompt", "_reserved_token_ids")

    def __init__(self, prompt: ModelfileSystemPrompt, reserved_token_ids=()):
        object.__setattr__(self, "_prompt", prompt)
        object.__setattr__(
            self, "_reserved_token_ids", frozenset(int(t) for t in reserved_token_ids)
        )

    @property
    def prompt(self) -> ModelfileSystemPrompt:
        return self._prompt

    @property
    def text(self) -> str:
        return self._prompt.text

    @property
    def sha256(self) -> str:
        return self._prompt.sha256

    def __setattr__(self, name, value):
        raise SystemPromptLockedError(
            "system prompt is defined at modelfile level and is uneditable "
            "from the user side once deployed"
        )

    def sanitize_user_tokens(self, user_token_ids):
        """Strip reserved special ids a user could use to forge a system turn."""
        return [int(t) for t in user_token_ids if int(t) not in self._reserved_token_ids]

    def assemble_tokens(self, user_token_ids):
        """[modelfile system] + [sanitized user]. No override parameter exists."""
        return list(self._prompt.token_ids) + self.sanitize_user_tokens(user_token_ids)

    def assemble_messages(self, messages):
        """Chat assembly: modelfile system first; user 'system' roles demoted.

        Returns list of (role, content). Exactly one system entry exists —
        the modelfile one — regardless of what the user sends.
        """
        out = [("system", self._prompt.text)]
        for msg in messages:
            role = str(msg.get("role", "user")).lower()
            content = str(msg.get("content", ""))
            if role == "system":
                # Demoted: user text claiming system authority is user content.
                out.append(("user", content))
            elif role in ("user", "assistant", "tool"):
                out.append((role, content))
            else:
                out.append(("user", content))
        return out

    def verify_unchanged(self, expected_sha256: str) -> bool:
        return self.sha256 == expected_sha256

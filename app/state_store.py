"""In-memory conversation state store (Milestone 2).

Cleanly encapsulates per-chat pause status, first-reply disclosure tracking,
short rolling history, and team alert hooks so Milestones 4–5 can swap in
SQLAlchemy persistence and Telegram alerts without changing the LangGraph flow.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

logger = logging.getLogger(__name__)

ChatKey = tuple[str, str]
Role = Literal["user", "assistant"]


@dataclass
class ChatSession:
    first_reply_sent: bool = False
    paused: bool = False
    pause_reason: str | None = None
    pending_booking: dict[str, Any] | None = None
    history: deque[tuple[Role, str]] = field(default_factory=lambda: deque(maxlen=12))


class ConversationStateStore:
    """Tracks per-chat session flags and bounded history in memory."""

    def __init__(self, max_history_messages: int = 12) -> None:
        self._max_history = max_history_messages
        self._sessions: dict[ChatKey, ChatSession] = {}

    def _get(self, platform: str, chat_id: str) -> ChatSession:
        key = (platform, chat_id)
        session = self._sessions.get(key)
        if session is None:
            session = ChatSession(history=deque(maxlen=self._max_history))
            self._sessions[key] = session
        return session

    def has_sent_first_reply(self, platform: str, chat_id: str) -> bool:
        return self._get(platform, chat_id).first_reply_sent

    def mark_first_reply_sent(self, platform: str, chat_id: str) -> None:
        self._get(platform, chat_id).first_reply_sent = True

    def is_paused(self, platform: str, chat_id: str) -> bool:
        return self._get(platform, chat_id).paused

    def pause_user(self, platform: str, chat_id: str, reason: str) -> None:
        session = self._get(platform, chat_id)
        session.paused = True
        session.pause_reason = reason
        logger.warning(
            "Paused chat platform=%s chat_id=%s reason=%s", platform, chat_id, reason
        )

    def resume_user(self, platform: str, chat_id: str) -> None:
        session = self._get(platform, chat_id)
        session.paused = False
        session.pause_reason = None
        logger.info("Resumed chat platform=%s chat_id=%s", platform, chat_id)

    def get_pending_booking(self, platform: str, chat_id: str) -> dict[str, Any] | None:
        pending = self._get(platform, chat_id).pending_booking
        return dict(pending) if pending is not None else None

    def set_pending_booking(
        self, platform: str, chat_id: str, state: dict[str, Any] | None
    ) -> None:
        self._get(platform, chat_id).pending_booking = dict(state) if state is not None else None

    def get_history(self, platform: str, chat_id: str) -> list[tuple[Role, str]]:
        return list(self._get(platform, chat_id).history)

    def append_turn(
        self, platform: str, chat_id: str, user_text: str, assistant_text: str
    ) -> None:
        session = self._get(platform, chat_id)
        session.history.append(("user", user_text))
        session.history.append(("assistant", assistant_text))

    def emit_alert(
        self,
        platform: str,
        chat_id: str,
        category: str,
        detail: str,
    ) -> None:
        """Alert hook logged in Milestone 2; wired to Telegram in Milestone 5."""
        logger.warning(
            "ALERT_HOOK category=%s platform=%s chat_id=%s detail=%s",
            category,
            platform,
            chat_id,
            detail[:200],
        )

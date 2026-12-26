"""Conversation state store backed by memory and optional SQLAlchemy DB.

Encapsulates per-chat pause status, first-reply disclosure tracking, pending
booking state, short rolling history, and team alert hooks.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import select

if TYPE_CHECKING:
    from app.db import Database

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
    """Tracks per-chat session flags and bounded history (with optional DB persistence)."""

    def __init__(
        self,
        max_history_messages: int = 12,
        db: Database | None = None,
    ) -> None:
        self._max_history = max_history_messages
        self._db = db
        self._sessions: dict[ChatKey, ChatSession] = {}

    def _load_from_db(self, platform: str, chat_id: str) -> ChatSession | None:
        if self._db is None:
            return None
        from app.models import ChatSessionRecord

        try:
            with self._db.session() as sess:
                rec = sess.execute(
                    select(ChatSessionRecord).where(
                        ChatSessionRecord.platform == platform,
                        ChatSessionRecord.chat_id == chat_id,
                    )
                ).scalar_one_or_none()
                if rec is None:
                    return None
                pending = (
                    json.loads(rec.pending_booking_json)
                    if rec.pending_booking_json
                    else None
                )
                return ChatSession(
                    first_reply_sent=rec.first_reply_sent,
                    paused=rec.paused,
                    pause_reason=rec.pause_reason,
                    pending_booking=pending,
                    history=deque(maxlen=self._max_history),
                )
        except Exception as exc:
            logger.error("Failed to load chat session from DB error=%s", type(exc).__name__)
            return None

    def _persist_to_db(self, platform: str, chat_id: str, session: ChatSession) -> None:
        if self._db is None:
            return
        from app.models import ChatSessionRecord

        try:
            with self._db.session() as sess:
                rec = sess.execute(
                    select(ChatSessionRecord).where(
                        ChatSessionRecord.platform == platform,
                        ChatSessionRecord.chat_id == chat_id,
                    )
                ).scalar_one_or_none()
                pending_json = (
                    json.dumps(session.pending_booking)
                    if session.pending_booking is not None
                    else None
                )
                if rec is None:
                    rec = ChatSessionRecord(
                        platform=platform,
                        chat_id=chat_id,
                        first_reply_sent=session.first_reply_sent,
                        paused=session.paused,
                        pause_reason=session.pause_reason,
                        paused_at=datetime.now(timezone.utc) if session.paused else None,
                        pending_booking_json=pending_json,
                        last_customer_msg_at=datetime.now(timezone.utc),
                    )
                    sess.add(rec)
                else:
                    rec.first_reply_sent = session.first_reply_sent
                    if session.paused and not rec.paused:
                        rec.paused_at = datetime.now(timezone.utc)
                    elif not session.paused:
                        rec.paused_at = None
                    rec.paused = session.paused
                    rec.pause_reason = session.pause_reason
                    rec.pending_booking_json = pending_json
                    rec.last_customer_msg_at = datetime.now(timezone.utc)
        except Exception as exc:
            logger.error("Failed to persist chat session to DB error=%s", type(exc).__name__)

    def _get(self, platform: str, chat_id: str) -> ChatSession:
        key = (platform, chat_id)
        session = self._sessions.get(key)
        if session is None:
            session = self._load_from_db(platform, chat_id) or ChatSession(
                history=deque(maxlen=self._max_history)
            )
            self._sessions[key] = session
        return session

    def has_sent_first_reply(self, platform: str, chat_id: str) -> bool:
        return self._get(platform, chat_id).first_reply_sent

    def mark_first_reply_sent(self, platform: str, chat_id: str) -> None:
        session = self._get(platform, chat_id)
        session.first_reply_sent = True
        self._persist_to_db(platform, chat_id, session)

    def is_paused(self, platform: str, chat_id: str) -> bool:
        return self._get(platform, chat_id).paused

    def pause_user(self, platform: str, chat_id: str, reason: str) -> None:
        session = self._get(platform, chat_id)
        session.paused = True
        session.pause_reason = reason
        self._persist_to_db(platform, chat_id, session)
        logger.warning(
            "Paused chat platform=%s chat_id=%s reason=%s", platform, chat_id, reason
        )

    def resume_user(self, platform: str, chat_id: str) -> None:
        session = self._get(platform, chat_id)
        session.paused = False
        session.pause_reason = None
        self._persist_to_db(platform, chat_id, session)
        logger.info("Resumed chat platform=%s chat_id=%s", platform, chat_id)

    def get_pending_booking(self, platform: str, chat_id: str) -> dict[str, Any] | None:
        pending = self._get(platform, chat_id).pending_booking
        return dict(pending) if pending is not None else None

    def set_pending_booking(
        self, platform: str, chat_id: str, state: dict[str, Any] | None
    ) -> None:
        session = self._get(platform, chat_id)
        session.pending_booking = dict(state) if state is not None else None
        self._persist_to_db(platform, chat_id, session)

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
        """Alert hook logged now; wired to Telegram in Milestone 5."""
        logger.warning(
            "ALERT_HOOK category=%s platform=%s chat_id=%s detail=%s",
            category,
            platform,
            chat_id,
            detail[:200],
        )

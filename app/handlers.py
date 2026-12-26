"""Milestone 1 event handler sending a webhook test reply.

Milestone 2 replaces the reply generator with the knowledge-grounded LangGraph flow.
"""

from __future__ import annotations

import logging

import httpx

from app.config import Settings
from app.messaging import MessagingError, send_instagram_text, send_whatsapp_text
from app.webhooks import IncomingEvent

logger = logging.getLogger(__name__)

PRIVACY_URL = "https://lumiraptors.com/privacy.php"


def build_test_reply(event: IncomingEvent) -> str:
    """Build a short, friendly Milestone 1 verification reply."""
    if event.text:
        preview = " ".join(event.text.strip().split())
        if len(preview) > 120:
            preview = preview[:117] + "..."
        return (
            f"Hi! This is LumiRaptors' automated assistant (test mode). "
            f"Privacy: {PRIVACY_URL}\n"
            f'Received your message: "{preview}"'
        )
    return (
        f"Hi! This is LumiRaptors' automated assistant (test mode). "
        f"Privacy: {PRIVACY_URL}\n"
        f"Received your {event.message_type} message. Please send a text message for this test."
    )


async def handle_event(
    event: IncomingEvent,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> None:
    """Handle one normalized incoming webhook event."""
    if event.is_echo or event.is_self:
        logger.info(
            "Ignoring echo/self event platform=%s message_id=%s app_id=%s",
            event.platform,
            event.message_id,
            event.app_id,
        )
        return

    reply_text = build_test_reply(event)

    try:
        if event.platform == "whatsapp":
            await send_whatsapp_text(
                client=http_client,
                settings=settings,
                to=event.sender_id,
                body=reply_text,
                phone_number_id=event.phone_number_id,
            )
        elif event.platform == "instagram":
            await send_instagram_text(
                client=http_client,
                settings=settings,
                recipient_id=event.sender_id,
                body=reply_text,
            )
    except MessagingError as exc:
        # Milestone 5 will trigger a Telegram alert here.
        logger.error(
            "Failed to send test reply platform=%s chat_id=%s message_id=%s error=%s",
            event.platform,
            event.chat_id,
            event.message_id,
            exc,
        )

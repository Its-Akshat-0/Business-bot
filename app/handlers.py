"""Webhook event handler routing messages through the LangGraph BotEngine."""

from __future__ import annotations

import logging

import httpx

from app.config import Settings
from app.graph import BotEngine
from app.guardrails import apply_first_message_disclosure
from app.messaging import MessagingError, send_instagram_text, send_whatsapp_text
from app.webhooks import IncomingEvent

logger = logging.getLogger(__name__)


def _build_non_text_reply(event: IncomingEvent, bot_engine: BotEngine) -> str | None:
    if bot_engine.state_store.is_paused(event.platform, event.chat_id):
        return None

    reply = (
        f"I received your {event.message_type} message, "
        "but I can only read text right now. How can I help you with LumiRaptors?"
    )
    if not bot_engine.state_store.has_sent_first_reply(event.platform, event.chat_id):
        reply = apply_first_message_disclosure(reply, "en")
        bot_engine.state_store.mark_first_reply_sent(event.platform, event.chat_id)
    return reply


async def handle_event(
    event: IncomingEvent,
    settings: Settings,
    http_client: httpx.AsyncClient,
    bot_engine: BotEngine | None = None,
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

    engine = bot_engine or BotEngine(settings=settings)

    if event.text and event.text.strip():
        result = await engine.respond(
            platform=event.platform,
            chat_id=event.chat_id,
            user_text=event.text.strip(),
        )
        if not result.should_reply or not result.reply:
            return
        reply_text = result.reply
        logger.info(
            "Prepared reply platform=%s chat_id=%s intent=%s lead=%s handover=%s lang=%s",
            event.platform,
            event.chat_id,
            result.intent,
            result.is_sales_lead,
            result.needs_handover,
            result.language,
        )
    else:
        non_text_reply = _build_non_text_reply(event, engine)
        if not non_text_reply:
            return
        reply_text = non_text_reply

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
            "Failed to send reply platform=%s chat_id=%s message_id=%s error=%s",
            event.platform,
            event.chat_id,
            event.message_id,
            exc,
        )

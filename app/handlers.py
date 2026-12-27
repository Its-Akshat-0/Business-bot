"""Webhook event handler routing messages through LangGraph BotEngine.

Handles:
- First-message welcome flow:
  * WhatsApp: Interactive List Message ("All Services") + follow-up capabilities text
  * Instagram: Cleaned greeting + numbered services list + blank line + capabilities text
- Staff-reply echo detection (pauses chat & alerts team on Telegram)
- Ignoring the bot's own outbound echoes via OutboundEchoTracker
- Recording outbound message IDs after WhatsApp/Instagram sends succeed
- Alerting Telegram on outbound MessagingError failures
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import Settings
from app.echo_tracker import OutboundEchoTracker
from app.graph import BotEngine
from app.guardrails import (
    WELCOME_CLOSING_TEXT,
    WELCOME_GREETING_BODY,
    WHATSAPP_SERVICE_ROWS,
    apply_first_message_disclosure,
    build_instagram_welcome_message,
)
from app.messaging import (
    MessagingError,
    send_instagram_text,
    send_whatsapp_interactive_list,
    send_whatsapp_text,
)
from app.webhooks import IncomingEvent

logger = logging.getLogger(__name__)


def _extract_outbound_message_id(platform: str, response_data: dict[str, Any]) -> str | None:
    if platform == "whatsapp":
        msgs = response_data.get("messages") or []
        if msgs and isinstance(msgs[0], dict):
            mid = msgs[0].get("id")
            return str(mid) if mid else None
    elif platform == "instagram":
        mid = response_data.get("message_id")
        return str(mid) if mid else None
    return None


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
    echo_tracker: OutboundEchoTracker | None = None,
) -> None:
    """Handle one normalized incoming or echo webhook event."""
    engine = bot_engine or BotEngine(settings=settings)
    tracker = echo_tracker

    if event.is_self:
        logger.info(
            "Ignoring self event platform=%s message_id=%s",
            event.platform,
            event.message_id,
        )
        return

    if event.is_echo:
        if tracker is not None and tracker.is_bot_echo(event.platform, event.message_id):
            logger.info(
                "Ignoring bot's own echo platform=%s message_id=%s",
                event.platform,
                event.message_id,
            )
            return

        # Real staff reply from WhatsApp Business App or Instagram Inbox -> pause chat.
        engine.state_store.pause_user(event.platform, event.chat_id, reason="staff_reply")
        await engine.state_store.emit_alert_async(
            platform=event.platform,
            chat_id=event.chat_id,
            category="staff_reply",
            detail="Staff replied directly; bot paused for this chat.",
            include_resume_hint=True,
        )
        return

    send_welcome_menu = False
    if event.text and event.text.strip():
        result = await engine.respond(
            platform=event.platform,
            chat_id=event.chat_id,
            user_text=event.text.strip(),
        )
        if not result.should_reply or not result.reply:
            return
        reply_text = result.reply
        send_welcome_menu = result.is_first_reply and result.intent != "abuse"
        logger.info(
            "Prepared reply platform=%s chat_id=%s intent=%s lead=%s handover=%s lang=%s first=%s",
            event.platform,
            event.chat_id,
            result.intent,
            result.is_sales_lead,
            result.needs_handover,
            result.language,
            result.is_first_reply,
        )
    else:
        non_text_reply = _build_non_text_reply(event, engine)
        if not non_text_reply:
            return
        reply_text = non_text_reply

    try:
        resp_data: dict[str, Any] = {}
        if event.platform == "whatsapp":
            if send_welcome_menu:
                resp_data = await send_whatsapp_interactive_list(
                    client=http_client,
                    settings=settings,
                    to=event.sender_id,
                    body_text=WELCOME_GREETING_BODY,
                    button_text="All Services",
                    section_title="LumiRaptors Services",
                    rows=list(WHATSAPP_SERVICE_ROWS),
                    phone_number_id=event.phone_number_id,
                )
                if tracker is not None:
                    out_id = _extract_outbound_message_id("whatsapp", resp_data)
                    tracker.record("whatsapp", out_id)
                resp_data = await send_whatsapp_text(
                    client=http_client,
                    settings=settings,
                    to=event.sender_id,
                    body=WELCOME_CLOSING_TEXT,
                    phone_number_id=event.phone_number_id,
                )
            else:
                resp_data = await send_whatsapp_text(
                    client=http_client,
                    settings=settings,
                    to=event.sender_id,
                    body=reply_text,
                    phone_number_id=event.phone_number_id,
                )
        elif event.platform == "instagram":
            outbound_text = (
                build_instagram_welcome_message() if send_welcome_menu else reply_text
            )
            resp_data = await send_instagram_text(
                client=http_client,
                settings=settings,
                recipient_id=event.sender_id,
                body=outbound_text,
            )
        if tracker is not None:
            out_id = _extract_outbound_message_id(event.platform, resp_data)
            tracker.record(event.platform, out_id)
    except MessagingError as exc:
        logger.error(
            "Failed to send reply platform=%s chat_id=%s message_id=%s error=%s",
            event.platform,
            event.chat_id,
            event.message_id,
            exc,
        )
        await engine.state_store.emit_alert_async(
            platform=event.platform,
            chat_id=event.chat_id,
            category="messaging_error",
            detail=str(exc),
        )

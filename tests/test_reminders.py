"""Milestone 6 pytest suite: confirmations, templates, consent, APScheduler, catch-up."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.booking_service import BookingService
from app.config import Settings
from app.db import Database
from app.graph import BotEngine
from app.knowledge import IST
from app.models import BookingDbRecord, ChatSessionRecord
from app.reminders import ReminderService
from tests.test_booking import FakeCalendarClient


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "whatsapp_access_token": "wa-token",
        "whatsapp_phone_number_id": "12345",
        "instagram_access_token": "ig-token",
        "instagram_user_id": "17841400000000001",
        "meta_graph_api_version": "v27.0",
        "whatsapp_template_lang": "en",
        "wa_tpl_booking_confirmed": "lumiraptors_booking_confirmed",
        "wa_tpl_booking_reminder": "lumiraptors_booking_reminder",
        "wa_tpl_booking_rescheduled": "lumiraptors_booking_rescheduled",
        "wa_tpl_booking_cancelled": "lumiraptors_booking_cancelled",
        "reminder_hours_before": "24,1",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _make_db(path: str = "sqlite:///:memory:") -> Database:
    db = Database(path)
    db.init_schema()
    return db


def _mock_http(recorded: list[tuple[str, dict[str, Any]]], status_code: int = 200) -> httpx.AsyncClient:
    async def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((str(request.url), json.loads(request.content)))
        if status_code >= 400:
            return httpx.Response(status_code, json={"error": {"message": "fail"}})
        return httpx.Response(200, json={"messages": [{"id": f"out.{len(recorded)}"}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _seed_booking(
    db: Database,
    booking_id: str,
    platform: str,
    chat_id: str,
    phone: str,
    start_dt: datetime,
    status: str = "confirmed",
    whatsapp_consent: bool = False,
) -> None:
    with db.session() as sess:
        sess.add(
            BookingDbRecord(
                booking_id=booking_id,
                event_id=f"ev-{booking_id}",
                platform=platform,
                chat_id=chat_id,
                customer_name="Aarav Sharma",
                customer_phone=phone,
                service="Website Development",
                start_dt=start_dt,
                end_dt=start_dt + timedelta(minutes=30),
                status=status,
                whatsapp_consent=whatsapp_consent,
            )
        )


def _seed_last_msg(db: Database, platform: str, chat_id: str, ts: datetime) -> None:
    with db.session() as sess:
        sess.add(
            ChatSessionRecord(
                platform=platform,
                chat_id=chat_id,
                first_reply_sent=True,
                last_customer_msg_at=ts,
            )
        )


@pytest.mark.asyncio
async def test_whatsapp_24h_window_text_vs_template_and_idempotency() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    db = _make_db()
    recorded: list[tuple[str, dict[str, Any]]] = []
    client = _mock_http(recorded)

    # Inside 24h window -> free-form text
    _seed_booking(db, "LR-IN24", "whatsapp", "919876543210", "+919876543210", now + timedelta(hours=5))
    _seed_last_msg(db, "whatsapp", "919876543210", now - timedelta(hours=2))

    # Outside 24h window -> approved template
    _seed_booking(db, "LR-OUT24", "whatsapp", "919876543299", "+919876543299", now + timedelta(hours=5))
    _seed_last_msg(db, "whatsapp", "919876543299", now - timedelta(hours=30))

    svc = ReminderService(
        settings=_make_settings(),
        db=db,
        http_client=client,
        clock=lambda: now,
        use_scheduler=False,
    )

    sent1 = await svc.send_booking_notification("LR-IN24", "remind_1h", "slot1")
    sent_dup = await svc.send_booking_notification("LR-IN24", "remind_1h", "slot1")
    sent_tpl = await svc.send_booking_notification("LR-OUT24", "remind_1h", "slot2")

    await client.aclose()
    db.dispose()

    assert sent1 is True
    assert sent_dup is False  # Never sent twice!
    assert sent_tpl is True
    assert len(recorded) == 2

    # First was free-form text
    assert recorded[0][1]["type"] == "text"
    # Second was approved Utility template with 5 positional params
    tpl_body = recorded[1][1]
    assert tpl_body["type"] == "template"
    assert tpl_body["template"]["name"] == "lumiraptors_booking_reminder"
    assert tpl_body["template"]["language"]["code"] == "en"
    params = tpl_body["template"]["components"][0]["parameters"]
    assert len(params) == 5
    assert params[4]["text"] == "LR-OUT24"


@pytest.mark.asyncio
async def test_startup_catchup_future_only_and_never_duplicates() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    db = _make_db()
    recorded: list[tuple[str, dict[str, Any]]] = []
    client = _mock_http(recorded)

    # Past appointment -> must NEVER send missed reminder
    _seed_booking(db, "LR-PAST", "whatsapp", "919800000001", "+919800000001", now - timedelta(hours=2))
    # Cancelled future appointment -> must NEVER send missed reminder
    _seed_booking(
        db, "LR-CANC", "whatsapp", "919800000002", "+919800000002", now + timedelta(hours=3), status="cancelled"
    )
    # Confirmed future appointment (10h from now -> 24h reminder missed, 1h reminder still future!)
    _seed_booking(db, "LR-FUT", "whatsapp", "919800000003", "+919800000003", now + timedelta(hours=10))

    svc = ReminderService(
        settings=_make_settings(),
        db=db,
        http_client=client,
        clock=lambda: now,
        use_scheduler=False,
    )

    first_catchup = await svc.catch_up_on_startup()
    second_catchup = await svc.catch_up_on_startup()

    await client.aclose()
    db.dispose()

    assert first_catchup == 1
    assert second_catchup == 0
    assert len(recorded) == 1
    assert recorded[0][1]["to"] == "919800000003"


@pytest.mark.asyncio
async def test_instagram_whatsapp_consent_gate() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    db = _make_db()
    recorded: list[tuple[str, dict[str, Any]]] = []
    client = _mock_http(recorded)

    # No consent, outside IG 24h window -> skip completely (NO WhatsApp!)
    _seed_booking(db, "LR-IGNO", "instagram", "ig_1", "+919811111111", now + timedelta(hours=5), whatsapp_consent=False)
    # No consent, inside IG 24h window -> send on Instagram DM only (NO WhatsApp!)
    _seed_booking(db, "LR-IGDM", "instagram", "ig_2", "+919822222222", now + timedelta(hours=5), whatsapp_consent=False)
    _seed_last_msg(db, "instagram", "ig_2", now - timedelta(hours=1))
    # Explicit consent + valid phone -> send on WhatsApp template!
    _seed_booking(db, "LR-IGOK", "instagram", "ig_3", "+919833333333", now + timedelta(hours=5), whatsapp_consent=True)
    # Explicit consent + invalid phone -> NO WhatsApp!
    _seed_booking(db, "LR-IGBAD", "instagram", "ig_4", "invalid", now + timedelta(hours=5), whatsapp_consent=True)

    svc = ReminderService(
        settings=_make_settings(),
        db=db,
        http_client=client,
        clock=lambda: now,
        use_scheduler=False,
    )

    assert await svc.send_booking_notification("LR-IGNO", "confirm_created", "s1") is False
    assert await svc.send_booking_notification("LR-IGDM", "confirm_created", "s2") is True
    assert await svc.send_booking_notification("LR-IGOK", "confirm_created", "s3") is True
    assert await svc.send_booking_notification("LR-IGBAD", "confirm_created", "s4") is False

    await client.aclose()
    db.dispose()

    assert len(recorded) == 2
    assert "graph.instagram.com/v27.0/17841400000000001/messages" in recorded[0][0]
    assert "graph.facebook.com" in recorded[1][0]
    assert recorded[1][1]["type"] == "template"
    assert recorded[1][1]["to"] == "919833333333"


@pytest.mark.asyncio
async def test_instagram_booking_asks_whatsapp_consent_and_records_answer() -> None:
    recorded_consent: list[tuple[str, bool]] = []

    async def on_consent(bid: str, consent: bool) -> None:
        recorded_consent.append((bid, consent))

    cal = FakeCalendarClient()
    svc = BookingService(
        calendar_client=cal,
        clock=lambda: datetime(2026, 12, 27, 9, 0, tzinfo=IST),
    )
    engine = BotEngine(
        settings=_make_settings(),
        booking_service=svc,
        on_whatsapp_consent=on_consent,
        clock=lambda: datetime(2026, 12, 27, 9, 0, tzinfo=IST),
    )

    await engine.respond("instagram", "ig_cust", "Book Website Development on 28 Dec 2026 at 11:30 AM")
    await engine.respond("instagram", "ig_cust", "Priya Verma")
    conf = await engine.respond("instagram", "ig_cust", "9876543210")
    assert "confirmed" in conf.reply.lower()
    assert "whatsapp" in conf.reply.lower()

    after_yes = await engine.respond("instagram", "ig_cust", "Yes")
    assert "reminders on whatsapp" in after_yes.reply.lower()
    assert len(recorded_consent) == 1
    assert recorded_consent[0][1] is True


@pytest.mark.asyncio
async def test_apscheduler_sqlalchemy_jobstore_schedules_and_cancels(tmp_path: Path) -> None:
    db_file = tmp_path / "sched.db"
    db = _make_db(f"sqlite:///{db_file.as_posix()}")
    recorded: list[tuple[str, dict[str, Any]]] = []
    client = _mock_http(recorded)
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    future_start = now + timedelta(days=2)
    _seed_booking(db, "LR-SCH1", "whatsapp", "919876543210", "+919876543210", future_start)

    svc = ReminderService(
        settings=_make_settings(),
        db=db,
        http_client=client,
        clock=lambda: now,
        use_scheduler=True,
    )
    svc.start()
    try:
        svc._schedule_reminder_jobs("LR-SCH1", future_start)
        assert svc._scheduler is not None
        assert len(svc._scheduler.get_jobs()) == 2  # 24h and 1h reminders

        svc.cancel_booking_jobs("LR-SCH1")
        assert len(svc._scheduler.get_jobs()) == 0
    finally:
        svc.shutdown()
        await client.aclose()
        db.dispose()

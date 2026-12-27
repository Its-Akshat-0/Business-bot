"""Milestone 3 pytest suite: hours.md parser, Calendar service, ownership, and booking flow."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from app.booking_rules import (
    BookingRulesError,
    check_date_validity,
    check_slot_validity,
    load_booking_rules,
    parse_date_input,
    parse_time_input,
    validate_phone,
)
from app.booking_service import BookingService
from app.calendar_client import CalendarAPIError
from app.config import Settings
from app.google_auth import GoogleConfigError, load_service_account_credentials
from app.graph import BotEngine
from app.knowledge import IST


class FakeCalendarClient:
    """In-memory Google Calendar API v3 fake supporting extendedProperties.private."""

    def __init__(
        self,
        fail_insert: bool = False,
        fail_patch: bool = False,
        fail_delete: bool = False,
        fail_list: bool = False,
    ) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self.fail_insert = fail_insert
        self.fail_patch = fail_patch
        self.fail_delete = fail_delete
        self.fail_list = fail_list

    async def list_events(
        self,
        time_min: str,
        time_max: str | None = None,
        private_extended_properties: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self.fail_list:
            raise CalendarAPIError("Simulated list failure")
        t_min = datetime.fromisoformat(time_min.replace("Z", "+00:00"))
        t_max = (
            datetime.fromisoformat(time_max.replace("Z", "+00:00"))
            if time_max
            else None
        )
        req_props: dict[str, str] = {}
        for item in private_extended_properties or []:
            k, v = item.split("=", 1)
            req_props[k] = v

        results: list[dict[str, Any]] = []
        for ev in self.events.values():
            if ev.get("status") == "cancelled":
                continue
            start_s = (ev.get("start") or {}).get("dateTime")
            end_s = (ev.get("end") or {}).get("dateTime")
            if start_s and end_s:
                es = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
                ee = datetime.fromisoformat(end_s.replace("Z", "+00:00"))
                if ee <= t_min:
                    continue
                if t_max and es >= t_max:
                    continue
            if req_props:
                priv = (ev.get("extendedProperties") or {}).get("private") or {}
                if not all(str(priv.get(k)) == v for k, v in req_props.items()):
                    continue
            results.append(ev)
        return results

    async def insert_event(self, body: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.01)  # Force yield so race-condition test exercises lock
        if self.fail_insert:
            raise CalendarAPIError("Simulated insert failure")
        self._counter += 1
        ev_id = f"ev-{self._counter}"
        stored = dict(body)
        stored["id"] = ev_id
        stored["status"] = "confirmed"
        self.events[ev_id] = stored
        return stored

    async def patch_event(self, event_id: str, body: dict[str, Any]) -> dict[str, Any]:
        if self.fail_patch:
            raise CalendarAPIError("Simulated patch failure")
        if event_id not in self.events:
            raise CalendarAPIError("Event not found")
        ev = dict(self.events[event_id])
        ev.update(body)
        self.events[event_id] = ev
        return ev

    async def delete_event(self, event_id: str) -> None:
        if self.fail_delete:
            raise CalendarAPIError("Simulated delete failure")
        self.events.pop(event_id, None)


def _make_service(
    fake_cal: FakeCalendarClient,
    now_dt: datetime = datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
) -> BookingService:
    return BookingService(calendar_client=fake_cal, clock=lambda: now_dt)


def _make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


# --- hours.md parser & validators ---


def test_load_booking_rules_from_real_hours_md() -> None:
    rules = load_booking_rules()
    assert str(rules.timezone) == "Asia/Kolkata"
    assert rules.weekly_hours[0] == (time(10, 0), time(19, 0))  # Mon
    assert rules.weekly_hours[4] == (time(10, 0), time(19, 0))  # Fri
    assert rules.weekly_hours[5] == (time(11, 0), time(17, 0))  # Sat
    assert rules.weekly_hours[6] is None  # Sun closed
    assert rules.min_notice_minutes == 120
    assert rules.slot_minutes == 30
    assert rules.buffer_minutes == 15
    assert (1, 26) in rules.fixed_holidays
    assert (8, 15) in rules.fixed_holidays
    assert (10, 2) in rules.fixed_holidays
    assert rules.dated_holidays[date(2027, 3, 23)] == "Holi"
    assert rules.dated_holidays[date(2027, 10, 29)] == "Diwali"


def test_missing_rule_in_hours_md_raises(tmp_path: Path) -> None:
    bad = tmp_path / "hours.md"
    bad.write_text("# Hours\n- **Timezone:** IST\n", encoding="utf-8")
    with pytest.raises(BookingRulesError):
        load_booking_rules(bad)


def test_date_and_slot_validation_rules() -> None:
    rules = load_booking_rules()
    now = datetime(2026, 12, 28, 9, 0, 0, tzinfo=IST)  # Monday 9:00 AM

    # Past date
    ok, _ = check_date_validity(date(2026, 12, 27), rules, now)
    assert not ok
    # Sunday
    ok, reason = check_date_validity(date(2027, 1, 3), rules, now)
    assert not ok and "Sunday" in (reason or "")
    # Holidays from hours.md
    assert not check_date_validity(date(2027, 1, 26), rules, now)[0]  # Republic Day
    assert not check_date_validity(date(2027, 3, 23), rules, now)[0]  # Holi
    assert not check_date_validity(date(2027, 10, 29), rules, now)[0]  # Diwali

    # Notice < 2 hours (9:00 AM -> 10:30 AM is only 1.5h)
    ok, _ = check_slot_validity(datetime(2026, 12, 28, 10, 30, tzinfo=IST), rules, now)
    assert not ok
    # Notice >= 2 hours (11:00 AM ok)
    ok, _ = check_slot_validity(datetime(2026, 12, 28, 11, 0, tzinfo=IST), rules, now)
    assert ok
    # Extends past closing (Mon 6:45 PM -> 7:15 PM > 7:00 PM)
    ok, _ = check_slot_validity(datetime(2026, 12, 28, 18, 45, tzinfo=IST), rules, now)
    assert not ok
    # Last valid Mon slot (6:30 PM -> 7:00 PM)
    ok, _ = check_slot_validity(datetime(2026, 12, 28, 18, 30, tzinfo=IST), rules, now)
    assert ok
    # Saturday closing 5:00 PM -> 4:30 PM valid, 4:45 PM invalid
    assert check_slot_validity(datetime(2027, 1, 2, 16, 30, tzinfo=IST), rules, now)[0]
    assert not check_slot_validity(datetime(2027, 1, 2, 16, 45, tzinfo=IST), rules, now)[0]


def test_phone_date_time_parsers() -> None:
    assert validate_phone("9876543210") == "+919876543210"
    assert validate_phone("09876543210") == "+919876543210"
    assert validate_phone("+91 98765-43210") == "+919876543210"
    assert validate_phone("+14155552671") == "+14155552671"
    assert validate_phone("12345") is None
    assert validate_phone("not-a-phone") is None

    today = date(2026, 12, 27)
    assert parse_date_input("tomorrow", today) == date(2026, 12, 28)
    assert parse_date_input("kal", today) == date(2026, 12, 28)
    assert parse_date_input("parso", today) == date(2026, 12, 29)
    assert parse_date_input("28 Dec 2026", today) == date(2026, 12, 28)
    assert parse_date_input("2026-12-30", today) == date(2026, 12, 30)
    assert parse_date_input("31 Feb 2027", today) is None

    assert parse_time_input("11:30 AM") == time(11, 30)
    assert parse_time_input("3pm") == time(15, 0)
    assert parse_time_input("14:30") == time(14, 30)
    assert parse_time_input("4") is None  # Ambiguous without AM/PM


# --- Google credentials loader ---


def test_google_credentials_b64_and_file(tmp_path: Path) -> None:
    fake_info = {"type": "service_account", "project_id": "test"}
    b64 = base64.b64encode(json.dumps(fake_info).encode("utf-8")).decode("ascii")

    with patch("app.google_auth.service_account.Credentials.from_service_account_info") as mock_info:
        load_service_account_credentials(
            _make_settings(google_service_account_json_b64=b64),
            scopes=["https://www.googleapis.com/auth/calendar"],
        )
        mock_info.assert_called_once()

    cred_file = tmp_path / "sa.json"
    cred_file.write_text(json.dumps(fake_info), encoding="utf-8")
    with patch("app.google_auth.service_account.Credentials.from_service_account_file") as mock_file:
        load_service_account_credentials(
            _make_settings(google_application_credentials=str(cred_file)),
            scopes=["https://www.googleapis.com/auth/calendar"],
        )
        mock_file.assert_called_once()

    with pytest.raises(GoogleConfigError):
        load_service_account_credentials(
            _make_settings(google_service_account_json_b64="!!!bad-base64!!!"),
            scopes=["https://www.googleapis.com/auth/calendar"],
        )


# --- BookingService: buffer, double booking, concurrency, ownership ---


@pytest.mark.asyncio
async def test_buffer_and_double_booking_and_concurrency() -> None:
    cal = FakeCalendarClient()
    svc = _make_service(cal)

    # First booking at 11:00–11:30 AM on Mon 28 Dec 2026
    r1 = await svc.create_booking(
        "whatsapp", "u1", "Website Development", date(2026, 12, 28), time(11, 0), "Aarav", "9876543210"
    )
    assert r1.ok and r1.booking is not None

    # Exact duplicate rejected
    dup = await svc.create_booking(
        "whatsapp", "u2", "Video Editing", date(2026, 12, 28), time(11, 0), "Priya", "9876543211"
    )
    assert not dup.ok and dup.error_code == "slot_busy"
    assert len(dup.suggested_slots) > 0

    # Within 15-min buffer (11:30 AM starts right at end, needs 15m gap -> blocked)
    buf_blocked = await svc.create_booking(
        "whatsapp", "u2", "Video Editing", date(2026, 12, 28), time(11, 30), "Priya", "9876543211"
    )
    assert not buf_blocked.ok and buf_blocked.error_code == "slot_busy"

    # After 15-min buffer (11:45 AM) -> allowed!
    buf_ok = await svc.create_booking(
        "whatsapp", "u2", "Video Editing", date(2026, 12, 28), time(11, 45), "Priya", "9876543211"
    )
    assert buf_ok.ok

    # Concurrent double booking race on 2:00 PM -> exactly 1 succeeds
    c1, c2 = await asyncio.gather(
        svc.create_booking(
            "whatsapp", "u3", "AI Automation", date(2026, 12, 28), time(14, 0), "Dev", "9876543212"
        ),
        svc.create_booking(
            "instagram", "u4", "AI Automation", date(2026, 12, 28), time(14, 0), "Neha", "9876543213"
        ),
    )
    assert sum(1 for r in (c1, c2) if r.ok) == 1
    assert sum(1 for r in (c1, c2) if not r.ok and r.error_code == "slot_busy") == 1


@pytest.mark.asyncio
async def test_ownership_isolation_and_transparent_events() -> None:
    cal = FakeCalendarClient()
    svc = _make_service(cal)

    # Transparent event should NOT block booking
    cal.events["ev-free"] = {
        "id": "ev-free",
        "status": "confirmed",
        "transparency": "transparent",
        "start": {"dateTime": "2026-12-28T11:00:00+05:30"},
        "end": {"dateTime": "2026-12-28T11:30:00+05:30"},
    }

    r_a = await svc.create_booking(
        "whatsapp", "user_a", "Website Development", date(2026, 12, 28), time(11, 0), "Aarav", "9876543210"
    )
    assert r_a.ok and r_a.booking is not None
    bid_a = r_a.booking.booking_id

    # User B cannot see, reschedule, or cancel User A's booking
    assert await svc.list_customer_bookings("whatsapp", "user_b") == []
    resched_b = await svc.reschedule_booking(
        "whatsapp", "user_b", bid_a, date(2026, 12, 29), time(12, 0)
    )
    assert not resched_b.ok and resched_b.error_code == "not_found"
    cancel_b = await svc.cancel_booking("whatsapp", "user_b", bid_a)
    assert not cancel_b.ok and cancel_b.error_code == "not_found"

    # User A CAN reschedule slightly overlapping their own old slot (excludes self)
    resched_a = await svc.reschedule_booking(
        "whatsapp", "user_a", bid_a, date(2026, 12, 28), time(11, 15)
    )
    assert resched_a.ok and resched_a.booking is not None
    assert resched_a.booking.start_dt.time() == time(11, 15)


# --- End-to-end LangGraph multi-turn booking flow ---


@pytest.mark.asyncio
async def test_multiturn_book_view_reschedule_cancel_flow() -> None:
    cal = FakeCalendarClient()
    svc = _make_service(cal)
    engine = BotEngine(
        settings=_make_settings(),
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    r1 = await engine.respond("whatsapp", "cust1", "I want to book a consultation")
    assert "privacy.php" not in r1.reply.lower()
    assert "service" in r1.reply.lower()

    r2 = await engine.respond("whatsapp", "cust1", "Website Development")
    assert "date" in r2.reply.lower()

    # Reject Holi holiday mid-flow
    r_holi = await engine.respond("whatsapp", "cust1", "2027-03-23")
    assert "holi" in r_holi.reply.lower()

    r3 = await engine.respond("whatsapp", "cust1", "28 Dec 2026")
    assert "time" in r3.reply.lower()

    r4 = await engine.respond("whatsapp", "cust1", "11:30 AM")
    assert "name" in r4.reply.lower()

    r5 = await engine.respond("whatsapp", "cust1", "Aarav Sharma")
    assert "phone" in r5.reply.lower()

    r6 = await engine.respond("whatsapp", "cust1", "9876543210")
    assert "confirmed" in r6.reply.lower()
    assert "LR-" in r6.reply

    # View own bookings
    r_view = await engine.respond("whatsapp", "cust1", "show my bookings")
    assert "Website Development" in r_view.reply
    assert "LR-" in r_view.reply

    # Reschedule
    r_rs1 = await engine.respond("whatsapp", "cust1", "reschedule my booking to 29 Dec 2026")
    assert "time" in r_rs1.reply.lower()
    r_rs2 = await engine.respond("whatsapp", "cust1", "3:00 PM")
    assert "rescheduled" in r_rs2.reply.lower()
    assert "29 Dec 2026" in r_rs2.reply

    # Cancel -> No keeps it
    r_c1 = await engine.respond("whatsapp", "cust1", "cancel my booking")
    assert "yes" in r_c1.reply.lower()
    r_c_no = await engine.respond("whatsapp", "cust1", "No")
    assert "kept" in r_c_no.reply.lower()
    assert len(await svc.list_customer_bookings("whatsapp", "cust1")) == 1

    # Cancel -> Yes removes it
    await engine.respond("whatsapp", "cust1", "cancel my booking")
    r_c_yes = await engine.respond("whatsapp", "cust1", "Yes")
    assert "cancelled" in r_c_yes.reply.lower()
    assert await svc.list_customer_bookings("whatsapp", "cust1") == []


@pytest.mark.asyncio
async def test_calendar_failure_never_confirms_and_alerts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cal = FakeCalendarClient(fail_insert=True)
    svc = _make_service(cal)
    engine = BotEngine(
        settings=_make_settings(),
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    await engine.respond("whatsapp", "u_err", "Book Website Development on 28 Dec 2026 at 11:30 AM")
    await engine.respond("whatsapp", "u_err", "Aarav Sharma")
    with caplog.at_level(logging.WARNING):
        final = await engine.respond("whatsapp", "u_err", "9876543210")

    assert "confirmed" not in final.reply.lower()
    assert "nothing was changed" in final.reply.lower()
    assert "ALERT_HOOK category=calendar_error" in caplog.text


@pytest.mark.asyncio
async def test_available_slots_exclude_calendar_and_db_bookings() -> None:
    cal = FakeCalendarClient()
    # Book 10:00-10:30 AM in Google Calendar (blocks 10:00 AM and 10:30 AM via 15m buffer)
    cal.events["ev-cal-busy"] = {
        "id": "ev-cal-busy",
        "status": "confirmed",
        "start": {"dateTime": "2026-12-28T10:00:00+05:30"},
        "end": {"dateTime": "2026-12-28T10:30:00+05:30"},
    }

    # Also simulate a booked slot stored in DB at 12:00-12:30 PM (blocks 11:30 via 15m buffer too)
    def fake_db_busy(w_start, w_end, tz, exclude_bid):
        return [
            (
                datetime(2026, 12, 28, 12, 0, tzinfo=IST),
                datetime(2026, 12, 28, 12, 30, tzinfo=IST),
            )
        ]

    svc = BookingService(
        calendar_client=cal,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
        db_busy_provider=fake_db_busy,
    )
    engine = BotEngine(
        settings=_make_settings(),
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    await engine.respond("whatsapp", "slot_u1", "Book Website Development")
    resp = await engine.respond("whatsapp", "slot_u1", "28 Dec 2026")
    # Booked & buffer-blocked times must NEVER appear
    assert "10:00 AM" not in resp.reply
    assert "10:30 AM" not in resp.reply
    assert "11:30 AM" not in resp.reply
    assert "12:00 PM" not in resp.reply
    assert "12:30 PM" not in resp.reply
    # Remaining free slots across the whole day ARE listed (more than old limit of 4!)
    assert "11:00 AM" in resp.reply
    assert "1:00 PM" in resp.reply
    assert "6:30 PM" in resp.reply


@pytest.mark.asyncio
async def test_fully_booked_day_apologizes_and_asks_for_another_date() -> None:
    cal = FakeCalendarClient()
    # Block the entire Saturday 2 Jan 2027 (11:00 AM - 5:00 PM IST)
    cal.events["ev-full-day"] = {
        "id": "ev-full-day",
        "status": "confirmed",
        "start": {"dateTime": "2027-01-02T11:00:00+05:30"},
        "end": {"dateTime": "2027-01-02T17:00:00+05:30"},
    }
    svc = _make_service(cal, now_dt=datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST))
    engine = BotEngine(
        settings=_make_settings(),
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    await engine.respond("whatsapp", "full_u1", "Book Website Development")
    resp = await engine.respond("whatsapp", "full_u1", "2027-01-02")
    assert "sorry, all slots for 02 jan 2027 are already booked" in resp.reply.lower()
    assert "choose another date" in resp.reply.lower()
    pending = engine.state_store.get_pending_booking("whatsapp", "full_u1")
    assert pending is not None
    assert "date" not in pending
    assert pending["expecting"] == "date"


@pytest.mark.asyncio
async def test_booking_service_menu_names_only_and_autoselect_date_step() -> None:
    import httpx
    from app.handlers import handle_event
    from app.webhooks import IncomingEvent

    cal = FakeCalendarClient()
    svc = _make_service(cal)
    settings = _make_settings(whatsapp_access_token="wa-tok", whatsapp_phone_number_id="123")
    engine = BotEngine(
        settings=settings,
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )
    recorded: list[dict[str, Any]] = []

    async def mock_wa(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content))
        return httpx.Response(200, json={"messages": [{"id": f"out.{len(recorded)}"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_wa)) as client:
        # Step 1: WhatsApp "book a consultation" sends names-only interactive list
        await handle_event(
            IncomingEvent(
                platform="whatsapp",
                message_id="m_b1",
                chat_id="svc_wa",
                sender_id="svc_wa",
                recipient_id="123",
                timestamp="1",
                message_type="text",
                text="book a consultation",
            ),
            settings=settings,
            http_client=client,
            bot_engine=engine,
        )
        assert len(recorded) == 1
        assert recorded[0]["type"] == "interactive"
        assert recorded[0]["interactive"]["type"] == "list"
        rows = recorded[0]["interactive"]["action"]["sections"][0]["rows"]
        assert len(rows) == 10
        assert all("description" not in r for r in rows)
        assert rows[-1] == {"id": "exit_booking", "title": "Exit Booking"}
        assert "type \"exit\" anytime" not in recorded[0]["interactive"]["body"]["text"].lower()

        # Step 2: selecting a service advances straight to asking for the date with an Exit button
        await handle_event(
            IncomingEvent(
                platform="whatsapp",
                message_id="m_b2",
                chat_id="svc_wa",
                sender_id="svc_wa",
                recipient_id="123",
                timestamp="2",
                message_type="interactive",
                text="AI Automation",
                interactive_id="svc_ai",
            ),
            settings=settings,
            http_client=client,
            bot_engine=engine,
        )
        assert len(recorded) == 2
        assert recorded[1]["type"] == "interactive"
        assert recorded[1]["interactive"]["type"] == "button"
        date_body = recorded[1]["interactive"]["body"]["text"]
        assert "AI Automation" in date_body
        assert "date" in date_body.lower()
        assert "type \"exit\" anytime" not in date_body.lower()
        btns = recorded[1]["interactive"]["action"]["buttons"]
        assert btns == [{"type": "reply", "reply": {"id": "exit_booking", "title": "Exit"}}]

    # Instagram accepts numbered names-only reply ("7" -> "AI Automation") with no repeated exit tip
    ig_start = await engine.respond("instagram", "svc_ig", "book a consultation")
    assert "1. Website Development" in ig_start.reply
    assert "7. AI Automation" in ig_start.reply
    assert "type \"exit\" anytime" not in ig_start.reply.lower()
    ig_next = await engine.respond("instagram", "svc_ig", "7")
    assert "AI Automation" in ig_next.reply
    assert "date" in ig_next.reply.lower()
    assert "type \"exit\" anytime" not in ig_next.reply.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_type", ["button_reply", "list_reply"])
async def test_exit_booking_interactive_id_clears_state_and_resends_welcome(
    reply_type: str,
) -> None:
    import httpx
    from app.handlers import handle_event
    from app.webhooks import IncomingEvent, parse_whatsapp_events

    cal = FakeCalendarClient()
    svc = _make_service(cal)
    settings = _make_settings(whatsapp_access_token="wa-tok", whatsapp_phone_number_id="123")
    engine = BotEngine(
        settings=settings,
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    await engine.respond("whatsapp", "919876543210", "Book Website Development")
    await engine.respond("whatsapp", "919876543210", "28 Dec 2026")
    assert engine.state_store.get_pending_booking("whatsapp", "919876543210") is not None

    webhook_payload = {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "1",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "metadata": {"phone_number_id": "123"},
                            "messages": [
                                {
                                    "from": "919876543210",
                                    "id": f"wamid.EXIT_{reply_type}",
                                    "timestamp": "1766770000",
                                    "type": "interactive",
                                    "interactive": {
                                        "type": reply_type,
                                        reply_type: {
                                            "id": "exit_booking",
                                            "title": "Exit" if reply_type == "button_reply" else "Exit Booking",
                                        },
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }
    events = parse_whatsapp_events(webhook_payload)
    assert len(events) == 1
    assert events[0].interactive_id == "exit_booking"

    recorded: list[dict[str, Any]] = []

    async def mock_wa(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content))
        return httpx.Response(200, json={"messages": [{"id": f"out.{len(recorded)}"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_wa)) as client:
        await handle_event(events[0], settings=settings, http_client=client, bot_engine=engine)

    assert engine.state_store.get_pending_booking("whatsapp", "919876543210") is None
    assert len(recorded) == 3  # cancel notice + welcome interactive list + closing text
    assert "cancelled the ongoing booking process" in recorded[0]["text"]["body"].lower()
    assert recorded[1]["type"] == "interactive"
    assert recorded[1]["interactive"]["action"]["button"] == "All Services"


@pytest.mark.asyncio
@pytest.mark.parametrize("abort_text", ["exit", "Cancel this ongoing booking"])
async def test_abort_ongoing_booking_at_time_step_resends_welcome_menu(
    abort_text: str,
) -> None:
    import httpx
    from app.handlers import handle_event
    from app.webhooks import IncomingEvent

    cal = FakeCalendarClient()
    svc = _make_service(cal)
    settings = _make_settings(whatsapp_access_token="wa-tok", whatsapp_phone_number_id="123")
    engine = BotEngine(
        settings=settings,
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    await engine.respond("whatsapp", "abort_u", "Book Website Development")
    at_time = await engine.respond("whatsapp", "abort_u", "28 Dec 2026")
    assert "time" in at_time.reply.lower()

    recorded: list[dict[str, Any]] = []

    async def mock_wa(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content))
        return httpx.Response(200, json={"messages": [{"id": f"out.{len(recorded)}"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_wa)) as client:
        await handle_event(
            IncomingEvent(
                platform="whatsapp",
                message_id=f"m_abort_{abort_text}",
                chat_id="abort_u",
                sender_id="abort_u",
                recipient_id="123",
                timestamp="3",
                message_type="text",
                text=abort_text,
            ),
            settings=settings,
            http_client=client,
            bot_engine=engine,
        )

    assert engine.state_store.get_pending_booking("whatsapp", "abort_u") is None
    assert len(recorded) == 3  # cancel notice + welcome interactive list + closing text
    assert "cancelled the ongoing booking process" in recorded[0]["text"]["body"].lower()
    assert "am/pm" not in recorded[0]["text"]["body"].lower()
    assert recorded[1]["type"] == "interactive"
    assert recorded[1]["interactive"]["action"]["button"] == "All Services"
    assert "I can only help with LumiRaptors services" in recorded[2]["text"]["body"]


@pytest.mark.asyncio
async def test_welcome_menu_resent_after_booking_confirmed_and_cancelled() -> None:
    import httpx
    from app.handlers import handle_event
    from app.webhooks import IncomingEvent

    cal = FakeCalendarClient()
    svc = _make_service(cal)
    settings = _make_settings(whatsapp_access_token="wa-tok", whatsapp_phone_number_id="123")
    engine = BotEngine(
        settings=settings,
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    recorded: list[dict[str, Any]] = []

    async def mock_wa(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content))
        return httpx.Response(200, json={"messages": [{"id": f"out.{len(recorded)}"}]})

    await engine.respond("whatsapp", "w_cust", "Book Website Development on 28 Dec 2026 at 11:30 AM")
    await engine.respond("whatsapp", "w_cust", "Aarav Sharma")

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_wa)) as client:
        # Finish booking (phone step) -> confirm + welcome list + closing text
        await handle_event(
            IncomingEvent(
                platform="whatsapp",
                message_id="m_fin",
                chat_id="w_cust",
                sender_id="w_cust",
                recipient_id="123",
                timestamp="1",
                message_type="text",
                text="9876543210",
            ),
            settings=settings,
            http_client=client,
            bot_engine=engine,
        )
        assert len(recorded) == 3
        assert "confirmed" in recorded[0]["text"]["body"].lower()
        assert recorded[1]["type"] == "interactive"
        assert recorded[1]["interactive"]["action"]["button"] == "All Services"

        # Cancel booking -> ask confirmation -> Yes -> cancelled + welcome list + closing text
        recorded.clear()
        await engine.respond("whatsapp", "w_cust", "cancel my booking")
        await handle_event(
            IncomingEvent(
                platform="whatsapp",
                message_id="m_cyes",
                chat_id="w_cust",
                sender_id="w_cust",
                recipient_id="123",
                timestamp="2",
                message_type="text",
                text="Yes",
            ),
            settings=settings,
            http_client=client,
            bot_engine=engine,
        )
        assert len(recorded) == 3
        assert "cancelled" in recorded[0]["text"]["body"].lower()
        assert recorded[1]["type"] == "interactive"
        assert recorded[1]["interactive"]["action"]["button"] == "All Services"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("LR-B7B8AD", "LR-B7B8AD"),
        ("lr-b7b8ad", "LR-B7B8AD"),
        ("LR- B7B8AD", "LR-B7B8AD"),
        ("LR - B7B8AD", "LR-B7B8AD"),
        ("lr -b7b8ad", "LR-B7B8AD"),
        ("Please cancel LR - B7B8AD asap", "LR-B7B8AD"),
        ("no booking id here", None),
    ],
)
def test_extract_booking_id_handles_spaces_and_case(raw: str, expected: str | None) -> None:
    from app.booking_rules import extract_booking_id

    assert extract_booking_id(raw) == expected


@pytest.mark.asyncio
async def test_bare_spaced_and_lowercase_ids_in_cancel_reschedule_and_status() -> None:
    from app.booking_flow import detect_booking_action

    assert detect_booking_action("cancel LR- B7B8AD") == "cancel"
    assert detect_booking_action("cancel lr - b7b8ad") == "cancel"
    assert detect_booking_action("reschedule LR - B7B8AD") == "reschedule"
    assert detect_booking_action("check status of lr- b7b8ad") == "view"

    cal = FakeCalendarClient()
    svc = _make_service(cal)
    r1 = await svc.create_booking(
        "whatsapp", "u_multi", "Website Development", date(2026, 12, 28), time(11, 0), "Aarav", "9876543210"
    )
    r2 = await svc.create_booking(
        "whatsapp", "u_multi", "Video Editing", date(2026, 12, 28), time(14, 0), "Aarav", "9876543210"
    )
    assert r1.booking and r2.booking
    bid1 = r1.booking.booking_id  # e.g. LR-XXXXXX
    bid2 = r2.booking.booking_id
    spaced_bid1 = bid1.replace("LR-", "lr - ")
    spaced_bid2 = bid2.replace("LR-", "LR- ")

    # Lookup normalizes spaces and lowercase
    found = await svc.find_customer_booking_by_id("whatsapp", "u_multi", spaced_bid1)
    assert found is not None and found.booking_id == bid1

    engine = BotEngine(
        settings=_make_settings(whatsapp_access_token="wa-tok", whatsapp_phone_number_id="123"),
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    # Status check with spaced/lowercase ID
    status_resp = await engine.respond("whatsapp", "u_multi", f"status of {spaced_bid1}")
    assert bid1 in status_resp.reply
    assert bid2 not in status_resp.reply

    # Reschedule with 2 bookings -> asks Booking ID (with Exit button) -> bare spaced ID accepted!
    rs_start = await engine.respond("whatsapp", "u_multi", "reschedule my booking")
    assert rs_start.send_exit_button is True
    assert "which booking id" in rs_start.reply.lower()
    rs_id = await engine.respond("whatsapp", "u_multi", spaced_bid1)
    assert bid1 in rs_id.reply
    assert "date" in rs_id.reply.lower()
    assert rs_id.send_exit_button is True
    rs_date = await engine.respond("whatsapp", "u_multi", "29 Dec 2026")
    assert "time" in rs_date.reply.lower()
    assert rs_date.send_exit_button is True
    rs_done = await engine.respond("whatsapp", "u_multi", "3:00 PM")
    assert "rescheduled" in rs_done.reply.lower()
    assert rs_done.send_welcome_after is True

    # Cancel with 2 bookings -> asks Booking ID (with Exit button) -> bare spaced ID accepted!
    c_start = await engine.respond("whatsapp", "u_multi", "cancel my booking")
    assert c_start.send_exit_button is True
    assert "which booking id" in c_start.reply.lower()
    c_id = await engine.respond("whatsapp", "u_multi", spaced_bid2)
    assert bid2 in c_id.reply
    assert "yes" in c_id.reply.lower()
    c_done = await engine.respond("whatsapp", "u_multi", "Yes")
    assert "cancelled" in c_done.reply.lower()
    assert c_done.send_welcome_after is True
    remaining = await svc.list_customer_bookings("whatsapp", "u_multi")
    assert [b.booking_id for b in remaining] == [bid1]


@pytest.mark.asyncio
async def test_instagram_exit_quick_reply_parity() -> None:
    import httpx
    from app.handlers import handle_event
    from app.webhooks import parse_instagram_events

    cal = FakeCalendarClient()
    svc = _make_service(cal)
    settings = _make_settings(
        instagram_access_token="ig-tok",
        instagram_user_id="17841400000000099",
    )
    engine = BotEngine(
        settings=settings,
        booking_service=svc,
        clock=lambda: datetime(2026, 12, 27, 9, 0, 0, tzinfo=IST),
    )

    recorded: list[dict[str, Any]] = []

    async def mock_ig(request: httpx.Request) -> httpx.Response:
        recorded.append(json.loads(request.content))
        return httpx.Response(200, json={"message_id": f"mid.out.{len(recorded)}"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_ig)) as client:
        # Advance to date step on Instagram -> should attach native Exit quick reply
        await engine.respond("instagram", "ig_qr", "Book Website Development")
        await handle_event(
            parse_instagram_events(
                {
                    "object": "instagram",
                    "entry": [
                        {
                            "id": "17841400000000099",
                            "messaging": [
                                {
                                    "sender": {"id": "ig_qr"},
                                    "recipient": {"id": "17841400000000099"},
                                    "timestamp": "1",
                                    "message": {"mid": "m_ig_d", "text": "28 Dec 2026"},
                                }
                            ],
                        }
                    ],
                },
                instagram_user_id="17841400000000099",
            )[0],
            settings=settings,
            http_client=client,
            bot_engine=engine,
        )
        assert len(recorded) == 1
        assert recorded[0]["message"]["quick_replies"] == [
            {"content_type": "text", "title": "Exit", "payload": "exit_booking"}
        ]

        # Tapping Exit quick reply clears booking state and re-sends welcome menu
        qr_event = parse_instagram_events(
            {
                "object": "instagram",
                "entry": [
                    {
                        "id": "17841400000000099",
                        "messaging": [
                            {
                                "sender": {"id": "ig_qr"},
                                "recipient": {"id": "17841400000000099"},
                                "timestamp": "2",
                                "message": {
                                    "mid": "m_ig_exit",
                                    "text": "Exit",
                                    "quick_reply": {"payload": "exit_booking"},
                                },
                            }
                        ],
                    }
                ],
            },
            instagram_user_id="17841400000000099",
        )[0]
        assert qr_event.interactive_id == "exit_booking"
        await handle_event(qr_event, settings=settings, http_client=client, bot_engine=engine)

    assert engine.state_store.get_pending_booking("instagram", "ig_qr") is None
    assert len(recorded) == 3  # cancel notice + Instagram welcome numbered list
    assert "cancelled the ongoing booking process" in recorded[1]["message"]["text"].lower()
    assert "1. Website Development" in recorded[2]["message"]["text"]

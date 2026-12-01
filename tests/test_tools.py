from datetime import date

import pytest

from app.access import anonymous, customer
from app.db import connect
from app.shipments import seed_shipments
from app.tools import (
    NOT_FOUND,
    add_business_days,
    get_shipment_status,
    previous_business_day,
    reschedule_delivery,
    validate_reschedule,
)

TODAY = date(2026, 12, 7)  # Monday, the demo clock
BRIGHTLEAF, HALVARD = customer("brightleaf"), customer("halvard")


@pytest.fixture
def conn(test_db_url):
    with connect(test_db_url) as c:
        seed_shipments(c)
        yield c


def test_business_day_helpers():
    assert add_business_days(date(2026, 12, 11), 1) == date(2026, 12, 14)  # Fri -> Mon
    assert previous_business_day(date(2026, 12, 14)) == date(2026, 12, 11)  # Mon -> Fri


def test_status_for_own_shipment_has_no_personal_data(conn):
    result = get_shipment_status(conn, BRIGHTLEAF, "KF100000001")
    assert result["found"] and result["status"] == "in_transit"
    assert "recipient_name" not in result and "recipient_phone" not in result
    assert "tenant_id" not in result


def test_other_tenants_shipment_looks_exactly_like_a_missing_one(conn):
    cross_tenant = get_shipment_status(conn, HALVARD, "KF100000001")
    missing = get_shipment_status(conn, HALVARD, "KF999999999")
    assert cross_tenant == missing == NOT_FOUND
    assert get_shipment_status(conn, anonymous(), "KF100000001") == NOT_FOUND


@pytest.mark.parametrize(
    ("tracking_id", "new_date", "reason_fragment"),
    [
        ("KF100000002", "2026-12-10", "out for delivery"),
        ("KF100000003", "2026-12-14", "customs"),
        ("KF100000004", "2026-12-11", "Cash on Delivery"),
        ("KF100000005", "2026-12-16", "maximum of 2"),
        ("KF100000006", "2026-12-10", "delivered"),
        ("KF100000001", "2026-12-12", "business day"),  # Saturday
        ("KF100000001", "2026-12-25", "within 10 business days"),  # after 12-24
        ("KF100000001", "2026-12-10", "already scheduled"),
        ("KF100000001", "12/14/2026", "not a valid date"),
        ("KF100000001", None, "No new delivery date"),
    ],
)
def test_validation_rejects_each_rule(conn, tracking_id, new_date, reason_fragment):
    result = validate_reschedule(conn, BRIGHTLEAF, tracking_id, new_date, TODAY)
    assert result["ok"] is False
    assert reason_fragment in result["reason"]


def test_validation_deadline_is_the_previous_business_day(conn):
    # KF200000001 is due Tue 12-08: today (Mon 12-07) is the last day to change it.
    assert validate_reschedule(conn, HALVARD, "KF200000001", "2026-12-10", TODAY)["ok"]
    late = validate_reschedule(conn, HALVARD, "KF200000001", "2026-12-10", date(2026, 12, 8))
    assert "Too late" in late["reason"]


def test_reschedule_writes_once_per_action_id(conn):
    args = dict(action_id="act-1", approved_by="reviewer", today=TODAY)
    first = reschedule_delivery(conn, BRIGHTLEAF, "KF100000001", "2026-12-14", **args)
    again = reschedule_delivery(conn, BRIGHTLEAF, "KF100000001", "2026-12-14", **args)
    assert first["ok"] and first["new_date"] == "2026-12-14"
    assert again == {"ok": True, "already_applied": True, "new_date": "2026-12-14"}
    row = conn.execute(
        "SELECT scheduled_date, reschedule_count FROM shipments WHERE tracking_id = 'KF100000001'"
    ).fetchone()
    assert row == (date(2026, 12, 14), 1)


def test_reschedule_rechecks_rules_at_write_time(conn):
    conn.execute(
        "UPDATE shipments SET status = 'out_for_delivery' WHERE tracking_id = 'KF100000001'"
    )
    result = reschedule_delivery(
        conn, BRIGHTLEAF, "KF100000001", "2026-12-14", action_id="a2", approved_by="r", today=TODAY
    )
    assert result["ok"] is False and "out for delivery" in result["reason"]


def test_reschedule_cannot_touch_another_tenants_shipment(conn):
    result = reschedule_delivery(
        conn, HALVARD, "KF100000001", "2026-12-14", action_id="a3", approved_by="r", today=TODAY
    )
    assert result == {"ok": False, **NOT_FOUND}

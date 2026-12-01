"""Shipment tools the agent can run. Plain functions: the graph decides when to call them.

Every tool receives the authenticated Principal and checks ownership itself: a tracking ID
owned by another tenant gives exactly the same "not found" result as an ID that does not exist,
so the tool can't be used to learn whether another customer's shipment exists. The model never
supplies the principal; it comes from the request's auth token (milestone 7).

Personal data (recipient name and phone) is never returned to the model: the answer doesn't
need it, and anything the model sees can end up in an answer, a log or a trace.
"""

from datetime import date, timedelta

import psycopg

from app.access import Principal

NOT_FOUND = {
    "found": False,
    "error": "No shipment with that tracking ID was found for your account.",
}
MAX_RESCHEDULES = 2  # rescheduling-deliveries.md
MAX_RESCHEDULES_COD = 1  # cash-on-delivery.md
RESCHEDULE_WINDOW_BUSINESS_DAYS = 10
BLOCKED_STATUSES = {
    "out_for_delivery": "The shipment is already out for delivery.",
    "held_at_customs": "The shipment is held by customs.",
    "delivered": "The shipment has already been delivered.",
    "returned_to_sender": "The shipment has been returned to the sender.",
}

PUBLIC_COLUMNS = (
    "tracking_id, tenant_id, service, status, is_cod, scheduled_date, reschedule_count, last_event"
)


def is_business_day(d: date) -> bool:
    # Simplification: Monday to Friday. A real carrier would also skip public holidays.
    return d.weekday() < 5


def add_business_days(d: date, n: int) -> date:
    while n > 0:
        d += timedelta(days=1)
        if is_business_day(d):
            n -= 1
    return d


def previous_business_day(d: date) -> date:
    d -= timedelta(days=1)
    while not is_business_day(d):
        d -= timedelta(days=1)
    return d


def _load(conn: psycopg.Connection, principal: Principal, tracking_id: str, *, for_update=False):
    """The tenant check lives in the WHERE clause, like retrieval's access filter."""
    sql = f"SELECT {PUBLIC_COLUMNS} FROM shipments WHERE tracking_id = %s AND tenant_id = %s"
    if for_update:
        sql += " FOR UPDATE"
    row = conn.execute(sql, (tracking_id.upper(), principal.tenant_id)).fetchone()
    if row is None:
        return None
    keys = [c.strip() for c in PUBLIC_COLUMNS.split(",")]
    record = dict(zip(keys, row, strict=True))
    record.pop("tenant_id")
    record["scheduled_date"] = record["scheduled_date"].isoformat()
    return record


def get_shipment_status(conn: psycopg.Connection, principal: Principal, tracking_id: str) -> dict:
    record = _load(conn, principal, tracking_id)
    return {"found": True, **record} if record else dict(NOT_FOUND)


def _check_reschedule(record: dict, new_date_text: str | None, today: date) -> str | None:
    """Return the reason the reschedule is not allowed, or None if it is."""
    if record["status"] in BLOCKED_STATUSES:
        return BLOCKED_STATUSES[record["status"]]
    limit = MAX_RESCHEDULES_COD if record["is_cod"] else MAX_RESCHEDULES
    if record["reschedule_count"] >= limit:
        kind = "Cash on Delivery shipment" if record["is_cod"] else "shipment"
        return f"This {kind} has already been rescheduled the maximum of {limit} time(s)."
    scheduled = date.fromisoformat(record["scheduled_date"])
    if today > previous_business_day(scheduled):
        return "Too late: requests must be made by the business day before the delivery date."
    if not new_date_text:
        return "No new delivery date was given (use YYYY-MM-DD)."
    try:
        new_date = date.fromisoformat(new_date_text)
    except ValueError:
        return f"'{new_date_text}' is not a valid date (use YYYY-MM-DD)."
    if not is_business_day(new_date):
        return "The new date must be a business day (Monday to Friday)."
    if new_date <= today:
        return "The new date must be in the future."
    if new_date == scheduled:
        return "The shipment is already scheduled for that date."
    latest = add_business_days(scheduled, RESCHEDULE_WINDOW_BUSINESS_DAYS)
    if new_date > latest:
        return f"The new date must be within 10 business days of {scheduled} (by {latest})."
    return None


def validate_reschedule(
    conn: psycopg.Connection,
    principal: Principal,
    tracking_id: str,
    new_date: str | None,
    today: date,
) -> dict:
    """Read-only check of every rule, run *before* asking a human to approve, so the human is
    never asked to approve something that would fail anyway."""
    record = _load(conn, principal, tracking_id)
    if record is None:
        return {"ok": False, **NOT_FOUND}
    reason = _check_reschedule(record, new_date, today)
    if reason:
        return {"ok": False, "found": True, "reason": reason, "shipment": record}
    return {"ok": True, "found": True, "shipment": record, "new_date": new_date}


def reschedule_delivery(
    conn: psycopg.Connection,
    principal: Principal,
    tracking_id: str,
    new_date: str,
    *,
    action_id: str,
    approved_by: str,
    today: date,
) -> dict:
    """The write. Only called after approval, and safe to call twice for the same action_id.

    The rules are checked again inside the transaction, with the row locked (FOR UPDATE):
    time passes while a human decides, and the shipment may have changed in the meantime.
    """
    with conn.transaction():
        record = _load(conn, principal, tracking_id, for_update=True)
        if record is None:
            return {"ok": False, **NOT_FOUND}
        already = conn.execute(
            "SELECT new_date FROM shipment_reschedules WHERE action_id = %s", (action_id,)
        ).fetchone()
        if already:
            return {"ok": True, "already_applied": True, "new_date": already[0].isoformat()}
        reason = _check_reschedule(record, new_date, today)
        if reason:
            return {"ok": False, "found": True, "reason": reason}
        conn.execute(
            "INSERT INTO shipment_reschedules (action_id, tracking_id, old_date, new_date,"
            " approved_by) VALUES (%s, %s, %s, %s, %s)",
            (action_id, record["tracking_id"], record["scheduled_date"], new_date, approved_by),
        )
        conn.execute(
            "UPDATE shipments SET scheduled_date = %s, reschedule_count = reschedule_count + 1,"
            " updated_at = now() WHERE tracking_id = %s AND tenant_id = %s",
            (new_date, record["tracking_id"], principal.tenant_id),
        )
    return {
        "ok": True,
        "tracking_id": record["tracking_id"],
        "old_date": record["scheduled_date"],
        "new_date": new_date,
    }

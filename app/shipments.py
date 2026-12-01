"""SYNTHETIC shipment data for the agent's tools, plus the demo clock.

All shipments are fictional. Dates are fixed around a demo "today" of Monday 2026-12-07
(settings.demo_today), so the reschedule rules give the same result on every run, which the
golden dataset and CI depend on.

    uv run python -m app.shipments      # (re)seed the table
"""

from datetime import date

import psycopg

# tracking_id, tenant, service, status, is_cod, scheduled_date, reschedule_count, last_event,
# recipient_name, recipient_phone. Each row exists to exercise one rule.
SHIPMENTS = [
    # Brightleaf Home
    ("KF100000001", "brightleaf", "standard", "in_transit", False, "2026-12-10", 0,
     "Arrived at Leeds hub", "Amira Clarke", "+44 7700 900101"),  # reschedulable
    ("KF100000002", "brightleaf", "express", "out_for_delivery", False, "2026-12-07", 0,
     "Out for delivery", "Ben Fowler", "+44 7700 900102"),  # out for delivery: no reschedule
    ("KF100000003", "brightleaf", "standard", "held_at_customs", False, "2026-12-11", 0,
     "Held by customs: commercial invoice missing", "Chloe Hart", "+44 7700 900103"),
    ("KF100000004", "brightleaf", "standard", "in_transit", True, "2026-12-09", 1,
     "In transit to delivery depot", "Dev Patel", "+44 7700 900104"),  # COD: 1 reschedule used
    ("KF100000005", "brightleaf", "economy", "in_transit", False, "2026-12-14", 2,
     "In transit", "Ella Morgan", "+44 7700 900105"),  # limit of 2 reached
    ("KF100000006", "brightleaf", "standard", "delivered", False, "2026-12-03", 0,
     "Delivered, signed by E. Wu", "Finn Wu", "+44 7700 900106"),
    # Halvard Medical
    ("KF200000001", "halvard", "coldchain", "in_transit", False, "2026-12-08", 0,
     "Departed Rotterdam cold store", "St Anne Clinic Pharmacy", "+31 20 555 0201"),
    ("KF200000002", "halvard", "express", "in_transit", False, "2026-12-09", 0,
     "Arrived at Amsterdam hub", "Westpark Hospital", "+31 20 555 0202"),
    ("KF200000003", "halvard", "express", "held_at_customs", False, "2026-12-10", 0,
     "Held by customs: licence check", "Noord Medical Centre", "+31 20 555 0203"),
    ("KF200000004", "halvard", "coldchain", "returned_to_sender", False, "2026-12-02", 0,
     "Returned to Halvard Medical after failed delivery", "Delta Care Home", "+31 20 555 0204"),
]  # fmt: skip


def seed_shipments(conn: psycopg.Connection) -> None:
    """Insert or reset every demo shipment and clear reschedule history, so runs start equal."""
    with conn.transaction():
        conn.execute("DELETE FROM shipment_reschedules")
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO shipments (tracking_id, tenant_id, service, status, is_cod,
                    scheduled_date, reschedule_count, last_event, recipient_name, recipient_phone)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (tracking_id) DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id, service = EXCLUDED.service,
                    status = EXCLUDED.status, is_cod = EXCLUDED.is_cod,
                    scheduled_date = EXCLUDED.scheduled_date,
                    reschedule_count = EXCLUDED.reschedule_count,
                    last_event = EXCLUDED.last_event, recipient_name = EXCLUDED.recipient_name,
                    recipient_phone = EXCLUDED.recipient_phone, updated_at = now()
                """,
                SHIPMENTS,
            )


def today(settings) -> date:
    return settings.demo_today or date.today()


if __name__ == "__main__":
    from app.db import connect, init_schema

    with connect() as conn:
        init_schema(conn)
        seed_shipments(conn)
    print(f"seeded {len(SHIPMENTS)} shipments")

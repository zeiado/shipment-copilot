"""Who is asking, and which chunks they may see.

The rule, applied inside every retrieval SQL query:
    a chunk is visible  <=>  chunk.tenant_id IN (public, user's tenant)
                         AND chunk.access_level <= user's clearance

    anonymous  (tenant=public,     clearance=public)    -> public docs
    customer   (tenant=brightleaf, clearance=customer)  -> public docs + Brightleaf customer docs
    staff      (tenant=public,     clearance=internal)  -> public docs + internal playbooks

The allowed values are computed here in Python and passed to SQL as array parameters, so the
SQL text never changes and no user value is ever concatenated into it.
"""

from dataclasses import dataclass

from app.corpus import ACCESS_LEVELS, TENANTS, AccessLevel

# Ordered from least to most privileged; a clearance includes every level before it.
CLEARANCE_ORDER: tuple[AccessLevel, ...] = ACCESS_LEVELS

# Uses the table alias `c` for chunks. Both searches (vector and keyword) include it, and so
# does the final fetch of chunk details, so no code path can return a chunk without it.
ACCESS_CLAUSE = (
    "c.tenant_id = ANY(%(allowed_tenants)s) AND c.access_level = ANY(%(allowed_levels)s)"
)


@dataclass(frozen=True)
class Principal:
    user_id: str
    tenant_id: str
    clearance: AccessLevel

    def __post_init__(self) -> None:
        # Reject anything unexpected instead of falling back to a default: a typo in a tenant
        # name must fail loudly, never quietly grant or deny access.
        if self.tenant_id not in TENANTS:
            raise ValueError(f"unknown tenant {self.tenant_id!r}")
        if self.clearance not in CLEARANCE_ORDER:
            raise ValueError(f"unknown clearance {self.clearance!r}")
        is_customer_tenant = self.tenant_id != "public"
        if is_customer_tenant != (self.clearance == "customer"):
            raise ValueError(
                "customer clearance requires a customer tenant, and a customer tenant "
                f"requires customer clearance (got {self.tenant_id!r}, {self.clearance!r})"
            )


def anonymous() -> Principal:
    return Principal(user_id="anonymous", tenant_id="public", clearance="public")


def customer(tenant_id: str, user_id: str | None = None) -> Principal:
    return Principal(
        user_id=user_id or f"{tenant_id}-user", tenant_id=tenant_id, clearance="customer"
    )


def staff(user_id: str = "staff-user") -> Principal:
    return Principal(user_id=user_id, tenant_id="public", clearance="internal")


def access_params(principal: Principal) -> dict[str, list[str]]:
    """The values bound to ACCESS_CLAUSE for this principal."""
    tenants = ["public"] if principal.tenant_id == "public" else ["public", principal.tenant_id]
    levels = list(CLEARANCE_ORDER[: CLEARANCE_ORDER.index(principal.clearance) + 1])
    return {"allowed_tenants": tenants, "allowed_levels": levels}

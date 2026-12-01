import pytest

from app.access import Principal, access_params, anonymous, customer, staff
from app.retrieval import reciprocal_rank_fusion


@pytest.mark.parametrize(
    ("principal", "tenants", "levels"),
    [
        (anonymous(), ["public"], ["public"]),
        (customer("brightleaf"), ["public", "brightleaf"], ["public", "customer"]),
        (customer("halvard"), ["public", "halvard"], ["public", "customer"]),
        (staff(), ["public"], ["public", "customer", "internal"]),
    ],
)
def test_access_params(principal, tenants, levels):
    assert access_params(principal) == {"allowed_tenants": tenants, "allowed_levels": levels}


@pytest.mark.parametrize(
    ("tenant", "clearance"),
    [
        ("acme", "customer"),  # unknown tenant
        ("brightleaf", "admin"),  # unknown clearance
        ("brightleaf", "internal"),  # a customer can't hold internal clearance
        ("brightleaf", "public"),  # a customer tenant needs customer clearance
        ("public", "customer"),  # customer clearance needs a customer tenant
        ("", "public"),
    ],
)
def test_invalid_principals_are_rejected(tenant, clearance):
    with pytest.raises(ValueError):
        Principal(user_id="u", tenant_id=tenant, clearance=clearance)


def test_rrf_rewards_agreement_between_lists():
    # "b" is 2nd in both lists; "a" is 1st in one list only.
    scores = reciprocal_rank_fusion([["a", "b"], ["c", "b"]], k=60)
    assert scores["b"] == pytest.approx(2 / 62)
    assert scores["b"] > scores["a"] == scores["c"] == pytest.approx(1 / 61)


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], ["x"]]) == {"x": pytest.approx(1 / 61)}
    assert reciprocal_rank_fusion([[], []]) == {}


def test_rrf_k_controls_how_much_rank_one_dominates():
    small_k = reciprocal_rank_fusion([["a", "b"]], k=1)
    large_k = reciprocal_rank_fusion([["a", "b"]], k=1000)
    assert small_k["a"] / small_k["b"] > large_k["a"] / large_k["b"]

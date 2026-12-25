"""Decision engine: pricing formula, hard rules, what-to-change and the demo customers."""

import pytest

from src.engine import annuity_installment


def test_annuity_matches_hand_calculation():
    # $10,000 at 12% a year over 12 months: r = 0.01, payment = 10,000 * 0.01 / (1 - 1.01^-12) = 888.49
    assert annuity_installment(10_000, 12, 12) == pytest.approx(888.49, abs=0.01)


def _likely_customer(demo_customers):
    return next(c for c in demo_customers if c["expected_status"] == "likely")


@pytest.mark.parametrize(
    ("changes", "amount", "term", "age", "code"),
    [
        ({"emp_years": None}, None, None, None, "EMPLOYMENT_INFO_MISSING"),
        ({"fico": 640.0}, None, None, None, "CREDIT_HISTORY"),
        ({}, 500.0, None, None, "AMOUNT_OUT_OF_RANGE"),
        ({}, 40_000.0, None, None, "AMOUNT_OUT_OF_RANGE"),
        ({}, None, 48, None, "TENOR_NOT_OFFERED"),
        ({"annual_inc": 20_000.0}, 35_000.0, 36, None, "INSTALLMENT_TOO_HIGH"),
        ({"dti": 44.0}, None, 36, None, "TOTAL_DEBT_TOO_HIGH"),
        ({}, None, 36, 20, "AGE"),
        ({}, None, 36, 58, "AGE"),  # 58 + 3 years = 61, past the age limit at the end of the loan
    ],
)
def test_each_hard_rule_returns_not_eligible(engine, demo_customers, changes, amount, term, age, code):
    customer = {**_likely_customer(demo_customers), **changes}
    amount = customer["loan_amnt"] if amount is None else amount
    term = customer["term_months"] if term is None else term
    result = engine.precheck(customer, amount, term, age=age)
    assert result["customer_view"]["status"] == "not_eligible"
    assert code in result["internal"]["rule_codes"]


def test_what_to_change_never_suggests_more_than_requested(engine, demo_customers):
    for c in demo_customers:
        requests = [(c["loan_amnt"], c["term_months"])] + [(a, n) for a in (5_000, 12_000, 30_000) for n in (36, 60)]
        for amount, term in requests:
            for option in engine.what_to_change(c, float(amount), int(term), age=c["age"]):
                assert option["loan_amnt"] <= amount, (c["customer_id"], amount, term, option)


def test_demo_customers_get_their_expected_status(engine, demo_customers):
    for c in demo_customers:
        status = engine.precheck(c, c["loan_amnt"], c["term_months"], age=c["age"])["customer_view"]["status"]
        assert status == c["expected_status"], c["customer_id"]

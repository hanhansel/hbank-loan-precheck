"""HBank Loan Pre-Check: decision engine.

Code decides, the LLM only explains.
`precheck()` returns two parts:
  - customer_view: safe to show the customer and to send to the LLM (no thresholds, no risk numbers)
  - internal:      risk score, SHAP group totals, rule codes, PTI, DSR (never leaves the code)

The learned artifacts (model, rate table, column info) are created by the notebook, section 26,
and loaded from the `models/` folder. Business decisions (rules, cut-offs, wording) live in this file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import xgboost

# ---------------------------------------------------------------- business decisions
FICO_BINS = [0, 659, 680, 700, 720, 740, 760, 780, 900]
FICO_LABELS = ["<660", "660-680", "680-700", "700-720", "720-740", "740-760", "760-780", "780+"]

RULES = {  # INTERNAL: never shown to the customer or to the LLM
    "min_amount": 1_000,
    "max_amount": 35_000,
    "fico_floor": 660,
    "pti_cap": 0.20,  # new loan's installment ÷ income
    "dsr_cap": 0.45,  # all debt payments ÷ income
    "min_age": 21,
    "max_age_at_end": 60,
}

# What the customer (and the LLM) may see: the reason, never the threshold
RULE_MESSAGES = {
    "EMPLOYMENT_INFO_MISSING": "We don't have enough employment information for an automatic pre-check. Please visit a branch.",
    "CREDIT_HISTORY": "Your credit history doesn't meet our current requirements for this loan.",
    "AMOUNT_OUT_OF_RANGE": "The amount is outside the range we offer for this loan ($1,000 to $35,000).",
    "TENOR_NOT_OFFERED": "This tenor isn't available for your profile. Please try 36 months.",
    "INSTALLMENT_TOO_HIGH": "The monthly installment would be too high compared to your income.",
    "TOTAL_DEBT_TOO_HIGH": "Your total monthly debt payments would be too high compared to your income.",
    "AGE": "This loan isn't available for your age at application or at the end of the tenor.",
}

CUT_LIKELY, CUT_UNLIKELY = 0.12, 0.20  # INTERNAL cut-offs (chosen on the validation set)

REASON_GROUPS = {
    "affordability": ["pti", "dti", "annual_inc", "loan_amnt"],
    "credit_history": [
        "fico",
        "inq_last_6mths",
        "credit_history_years",
        "open_acc",
        "total_acc",
        "delinq_2yrs",
        "pub_rec",
        "revol_util",
    ],
    "loan_choice": ["term_months", "purpose"],
    "stability": ["emp_years", "home_ownership", "mort_acc"],
}
# Customer-safe wording: (when the group raises risk, when it lowers risk)
REASON_TEXT = {
    "affordability": (
        "The monthly payments would take a large share of your income.",
        "Your income comfortably covers the monthly payments.",
    ),
    "credit_history": ("Your credit history shows some risk signals.", "Your credit history is strong."),
    "loan_choice": (
        "The loan you chose (tenor or purpose) carries more risk.",
        "The loan you chose (tenor or purpose) is a lower-risk choice.",
    ),
    "stability": (
        "Your employment and housing situation adds some risk.",
        "Your employment and housing situation looks stable.",
    ),
}

BAND_ORDER = {"not_eligible": 0, "unlikely": 1, "borderline": 2, "likely": 3}
OPTION_FIELDS = ["status", "loan_amnt", "term_months", "yearly_rate_%", "monthly_installment", "total_interest"]


Customer = Mapping[str, Any]  # one customer's model inputs (a dict or a pandas row)


def annuity_installment(P: float, yearly_rate_pct: float, n_months: int) -> float:
    """Fixed monthly payment that repays the loan exactly by the last month."""
    r = yearly_rate_pct / 100 / 12
    return P * r / (1 - (1 + r) ** -n_months)


class PrecheckEngine:
    """Loads the saved artifacts once; then precheck() / what_to_change() can be called many times."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.features = self.meta["features"]
        self.categorical = self.meta["categorical"]
        self.best_iteration = self.meta["best_iteration"]

        self.booster = xgboost.Booster()
        self.booster.load_model(str(model_dir / "xgb_model_a.json"))

        rt = pd.read_csv(model_dir / "rate_table.csv", index_col=0)
        rt.columns = rt.columns.astype(int)
        self.rate_table = rt

        # Exact column types used in training (XGBoost is strict about these)
        self.dtypes = dict(self.meta["dtypes"])
        for c, cats in self.meta["categories"].items():
            self.dtypes[c] = pd.CategoricalDtype(cats)

    # ------------------------------------------------------------ pricing and affordability
    def get_rate(self, fico: float, term_months: int) -> float:
        """Yearly rate (%) for this credit score and tenor; NaN = tenor not offered."""
        band = pd.cut([fico], FICO_BINS, labels=FICO_LABELS)[0]
        if pd.isna(band) or int(term_months) not in self.rate_table.columns:
            return np.nan
        return self.rate_table.loc[str(band), int(term_months)]

    def affordability(self, customer: Customer, loan_amnt: float, term_months: int) -> dict[str, Any]:
        """All the money numbers for one customer + one loan request."""
        rate = self.get_rate(customer["fico"], term_months)
        if pd.isna(rate):
            return {"offered": False, "term_months": term_months}
        installment = annuity_installment(loan_amnt, rate, term_months)
        monthly_inc = customer["annual_inc"] / 12
        pti = installment / monthly_inc  # new loan's share of income (fraction)
        dsr = pti + customer["dti"] / 100  # ALL debt payments' share of income (fraction)
        return {
            "offered": True,
            "loan_amnt": loan_amnt,
            "term_months": term_months,
            "rate": rate,
            "installment": installment,
            "monthly_inc": monthly_inc,
            "pti": pti,
            "dsr": dsr,
            "total_repaid": installment * term_months,
            "total_interest": installment * term_months - loan_amnt,
        }

    # ------------------------------------------------------------ hard rules
    @staticmethod
    def check_rules(
        customer: Customer, loan_amnt: float, term_months: int, aff: dict[str, Any], age: float | None = None
    ) -> list[str]:
        """List of failed rule codes (empty list = all hard rules passed)."""
        fails = []
        if pd.isna(customer.get("emp_years")):
            fails.append("EMPLOYMENT_INFO_MISSING")
        if customer["fico"] < RULES["fico_floor"]:
            fails.append("CREDIT_HISTORY")
        if not RULES["min_amount"] <= loan_amnt <= RULES["max_amount"]:
            fails.append("AMOUNT_OUT_OF_RANGE")
        if not aff["offered"]:
            fails.append("TENOR_NOT_OFFERED")
        else:
            if aff["pti"] > RULES["pti_cap"]:
                fails.append("INSTALLMENT_TOO_HIGH")
            if aff["dsr"] > RULES["dsr_cap"]:
                fails.append("TOTAL_DEBT_TOO_HIGH")
        if age is not None and (age < RULES["min_age"] or age + term_months / 12 > RULES["max_age_at_end"]):
            fails.append("AGE")
        return fails

    # ------------------------------------------------------------ model
    def to_model_row(self, customer: Customer, loan_amnt: float, term_months: int, aff: dict[str, Any]) -> pd.DataFrame:
        """One-row table in exactly the format the model was trained on."""
        row = {f: customer[f] for f in self.features}
        row["loan_amnt"], row["term_months"], row["pti"] = loan_amnt, term_months, aff["pti"]
        for c in self.categorical:  # unseen category → the "other" group, like in training
            cats = list(self.dtypes[c].categories)
            if row[c] not in cats:
                row[c] = next((k for k in cats if str(k).lower() == "other"), row[c])
        return pd.DataFrame([row]).astype(self.dtypes)[self.features]

    def risk_and_reasons(self, x: pd.DataFrame) -> tuple[float, dict[str, float]]:
        """Chance of not repaying + SHAP pushes summed per reason group."""
        contrib = self.booster.predict(
            xgboost.DMatrix(x, enable_categorical=True),
            pred_contribs=True,
            iteration_range=(0, self.best_iteration + 1),
        )[0]
        shap_row, base = contrib[:-1], contrib[-1]
        p = 1 / (1 + np.exp(-(base + shap_row.sum())))
        by_feature = dict(zip(self.features, shap_row))
        groups = {g: float(sum(by_feature[f] for f in feats)) for g, feats in REASON_GROUPS.items()}
        return float(p), groups

    # ------------------------------------------------------------ the two public functions
    def precheck(
        self, customer: Customer, loan_amnt: float, term_months: int, age: float | None = None
    ) -> dict[str, dict[str, Any]]:
        """Full decision for one customer + one loan request."""
        aff = self.affordability(customer, loan_amnt, term_months)
        fails = self.check_rules(customer, loan_amnt, term_months, aff, age)

        if fails:  # 1. hard rules first
            status, p, groups = "not_eligible", None, None
            concerns, strengths = [RULE_MESSAGES[c] for c in fails], []
        else:  # 2. then the model
            p, groups = self.risk_and_reasons(self.to_model_row(customer, loan_amnt, term_months, aff))
            status = "likely" if p < CUT_LIKELY else ("borderline" if p < CUT_UNLIKELY else "unlikely")
            ranked = sorted(groups.items(), key=lambda kv: kv[1], reverse=True)
            concerns = [REASON_TEXT[g][0] for g, v in ranked if v > 0][:2]
            strengths = [REASON_TEXT[g][1] for g, v in reversed(ranked) if v < 0][:2]

        offered = aff.get("offered", False)
        return {
            # What the customer (and the LLM) may see
            "customer_view": {
                "status": status,
                "loan_amnt": float(loan_amnt),
                "term_months": int(term_months),
                "yearly_rate_%": float(aff["rate"]) if offered else None,
                "monthly_installment": round(float(aff["installment"]), 2) if offered else None,
                "total_interest": round(float(aff["total_interest"]), 2) if offered else None,
                "main_concerns": concerns,
                "strengths": strengths,
            },
            # INTERNAL only: never sent to the customer or to the LLM
            "internal": {
                "risk": p,
                "reason_groups": groups,
                "rule_codes": fails,
                "pti": aff.get("pti"),
                "dsr": aff.get("dsr"),
            },
        }

    def what_to_change(
        self, customer: Customer, loan_amnt: float, term_months: int, age: float | None = None, max_options: int = 3
    ) -> list[dict[str, Any]]:
        """Nearby requests (both tenors × 100/90/75/50% of the amount) that get a better result."""
        current = self.precheck(customer, loan_amnt, term_months, age)["customer_view"]
        if current["status"] == "likely":
            return []
        options = {}
        for n in (36, 60):
            for share in (1.0, 0.9, 0.75, 0.5):  # coarse steps: no fine-grained threshold hunting
                amt = float(max(RULES["min_amount"], round(loan_amnt * share / 500) * 500))
                if (amt, n) == (float(loan_amnt), int(term_months)):
                    continue
                view = self.precheck(customer, amt, n, age)["customer_view"]
                if BAND_ORDER[view["status"]] > BAND_ORDER[current["status"]]:
                    options[(amt, n)] = {k: view[k] for k in OPTION_FIELDS}
        # Best result first, then the amount closest to what they asked for, then the cheapest
        ranked = sorted(
            options.values(), key=lambda o: (-BAND_ORDER[o["status"]], -o["loan_amnt"], o["total_interest"])
        )
        return ranked[:max_options]

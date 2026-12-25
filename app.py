"""HBank Loan Pre-Check: Streamlit demo app.

Run it from the project folder (in WSL):   streamlit run app.py

Who does what:
  - the "Run pre-check" button calls the engine directly (no LLM): the numbers on screen come straight from code
  - the chat goes through HBankAssistant (Gemini + 3 tools), locked to the signed-in customer
"""

import json
import os
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="HBank Loan Pre-Check", layout="wide")

# Deployed: the keys come from the host's secret settings. Locally: from .env (read by src/llm.py and src/rag.py).
# This runs BEFORE the assistant and the index are created, because that's when they read the model names.
try:
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBED_MODEL"):
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
except Exception:  # no secrets file (running locally) → .env is used instead
    pass

from src.assistant import HBankAssistant  # noqa: E402
from src.engine import PrecheckEngine  # noqa: E402
from src.rag import DocIndex  # noqa: E402

MAX_MESSAGES = 15  # per browser session: protects the free Gemini quota

# Result wording from docs/hbank_public/how_the_precheck_works.md
RESULT = {
    "likely": (st.success, "Likely", "Your request looks likely to be approved."),
    "borderline": (
        st.warning,
        "Borderline",
        "Your request could go either way. Changing the amount or tenor may help.",
    ),
    "unlikely": (
        st.error,
        "Unlikely",
        "Your request is unlikely to be approved automatically. This is not a judgement about you.",
    ),
    "not_eligible": (
        st.error,
        "Not eligible",
        "Your request doesn't meet one of the basic requirements for this loan.",
    ),
}


# ---------------------------------------------------------------- shared, read-only resources
# cache_resource = ONE copy per server, shared by every visitor. Only things with no customer data belong here.
@st.cache_resource
def load_engine():
    return PrecheckEngine("models")


@st.cache_resource
def load_docs():
    return DocIndex("docs/hbank_public", "models/docs_index")  # reuses the saved index unless a document changed


@st.cache_data
def load_customers():
    return json.loads(Path("demo/demo_customers.json").read_text(encoding="utf-8"))


engine, docs = load_engine(), load_docs()
customers = {c["customer_id"]: c for c in load_customers()}

# ---------------------------------------------------------------- sign in (demo: pick a customer)
with st.sidebar:
    st.header("Sign in")
    cid = st.selectbox("Demo customer", list(customers), format_func=lambda i: f"{customers[i]['name']} ({i})")
    customer = customers[cid]
    st.caption("HBank is fictional. Demo customers are anonymised Lending Club loans with made-up names and ages.")

    emp = customer.get("emp_years")
    st.subheader("Your profile")
    st.markdown(
        f"- Age: {customer['age']}\n"
        f"- Yearly income: ${customer['annual_inc']:,.0f}\n"
        f"- Credit score (FICO): {customer['fico']:.0f}\n"
        f"- Existing debt payments: {customer['dti']:.1f}% of income\n"
        f"- Years employed: {'not on file' if emp is None else f'{emp:.0f}'}\n"
        f"- Home: {str(customer['home_ownership']).title()}"
    )

# ---------------------------------------------------------------- per-visitor state (this browser session only)
state = st.session_state
if "sent" not in state:
    state.sent = 0  # NOT reset when switching customer, so the limit can't be dodged
if state.get("customer_id") != cid:  # first visit or switched customer → fresh assistant, empty chat
    state.customer_id = cid
    state.bot = HBankAssistant(engine, customer, doc_index=docs)  # tools locked to THIS customer
    state.chat = []  # what we display (the bot keeps its own history for Gemini)
    state.result, state.options = None, []

# ---------------------------------------------------------------- pre-check form + result (engine only, no LLM)
st.title("HBank Personal Loan Pre-Check")
st.caption("See your chances before you apply. A pre-check is an indication, not a loan offer or a final decision.")

left, right = st.columns([1, 2], gap="large")
with left:
    with st.form(f"request_{cid}"):  # one form per customer, so it starts with their own request
        amount = st.number_input(
            "Loan amount (USD)",
            min_value=500,
            max_value=50_000,
            step=500,
            value=int(customer["loan_amnt"]),
            key=f"amount_{cid}",
        )
        term = st.radio(
            "Tenor",
            [36, 60],
            index=[36, 60].index(int(customer["term_months"])),
            format_func=lambda m: f"{m} months",
            horizontal=True,
            key=f"term_{cid}",
        )
        if st.form_submit_button("Run pre-check", type="primary"):
            age = customer.get("age")
            state.result = engine.precheck(customer, float(amount), int(term), age=age)["customer_view"]
            state.options = engine.what_to_change(customer, float(amount), int(term), age=age)

with right:
    r = state.result
    if r is None:
        st.info("Choose an amount and a tenor, then press **Run pre-check**.")
    else:
        box, label, meaning = RESULT[r["status"]]
        box(f"**{label}** for ${r['loan_amnt']:,.0f} over {r['term_months']} months. {meaning}")
        if r["monthly_installment"] is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Yearly rate", f"{r['yearly_rate_%']:.2f}%")
            c2.metric("Monthly instalment", f"${r['monthly_installment']:,.2f}")
            c3.metric("Total interest", f"${r['total_interest']:,.2f}")
        if r["main_concerns"]:
            st.markdown("**Main concerns**\n" + "\n".join(f"- {x}" for x in r["main_concerns"]))
        if r["strengths"]:
            st.markdown("**Strengths**\n" + "\n".join(f"- {x}" for x in r["strengths"]))
        if state.options:
            st.markdown(
                "**Options with a better result**\n"
                + "\n".join(
                    f"- ${o['loan_amnt']:,.0f} over {o['term_months']} months → **{RESULT[o['status']][1]}**, "
                    f"${o['monthly_installment']:,.2f}/month, ${o['total_interest']:,.2f} total interest"
                    for o in state.options
                )
            )
        elif r["status"] != "likely":
            st.caption("No simple change to the amount or tenor improves this result right now.")

# ---------------------------------------------------------------- chat (Gemini + tools)
st.divider()
st.subheader("Ask HBank's assistant")
messages_left = MAX_MESSAGES - state.sent
st.caption(
    "It can explain your result, check other amounts or tenors, and answer questions about fees, "
    f"early repayment and applying. {messages_left} of {MAX_MESSAGES} messages left in this demo session."
)

for m in state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask about your result, other amounts, fees...", disabled=messages_left <= 0)
if prompt:
    state.sent += 1
    state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # The assistant can't see the form, so tell it which request is on screen (this customer's own numbers only)
    context = ""
    if state.result:
        context = (
            f"(The request currently shown on my screen: ${state.result['loan_amnt']:,.0f} "
            f"over {state.result['term_months']} months.)\n"
        )

    with st.chat_message("assistant"):
        with st.spinner("Checking..."):
            try:
                answer = state.bot.ask(context + prompt)
            except Exception as e:  # quota used up, network error, ...
                print("Gemini error:", repr(e))  # server log only, never shown to the visitor
                answer = "Sorry, the assistant isn't available right now. Please try again in a minute."
        st.markdown(answer)
    state.chat.append({"role": "assistant", "content": answer})

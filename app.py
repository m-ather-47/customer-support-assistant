from __future__ import annotations

import streamlit as st

from support_bot import SupportBot


st.set_page_config(page_title="Customer Support Assistant", page_icon=":speech_balloon:", layout="wide")


@st.cache_resource(show_spinner="Training support models...")
def load_bot() -> SupportBot:
    return SupportBot()


bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi, I can help with orders, refunds, account access, shipping, invoices, and subscriptions.",
        }
    ]

st.title("Customer Support Assistant")

with st.sidebar:
    st.subheader("Controls")
    confidence_threshold = st.slider("Escalation threshold", 0.05, 0.95, 0.45, 0.05)
    top_k = st.slider("Retrieved FAQ rows", 1, 5, 3, 1)
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.subheader("Model")
    for name, value in bot.status.items():
        st.caption(f"{name}: {value}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("details"):
            details = message["details"]
            with st.expander("Classification and retrieval"):
                prediction = details["prediction"]
                st.write(
                    {
                        "intent": prediction.intent,
                        "category": prediction.category,
                        "confidence": round(prediction.confidence, 3),
                        "escalate": details["escalate"],
                        "escalation_reasons": details["escalation_reasons"],
                    }
                )
                if details["entities"]:
                    st.write("Entities")
                    st.dataframe(details["entities"], use_container_width=True)
                st.write("Retrieved FAQ rows")
                st.dataframe(
                    [
                        {
                            "intent": hit.intent,
                            "category": hit.category,
                            "score": round(hit.score, 3),
                            "instruction": hit.instruction,
                        }
                        for hit in details["retrieval_hits"]
                    ],
                    use_container_width=True,
                )

prompt = st.chat_input("Message support")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    result = bot.answer(prompt, confidence_threshold=confidence_threshold, top_k=top_k)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["message"],
            "details": {
                "prediction": result["prediction"],
                "entities": result["entities"],
                "retrieval_hits": result["retrieval_hits"],
                "escalate": result["escalate"],
                "escalation_reasons": result["escalation_reasons"],
            },
        }
    )
    st.rerun()

"""Upload orders, get late risk, ask questions. Run: streamlit run app.py"""
import os
import joblib
import pandas as pd
import streamlit as st

st.title("Late Delivery Assistant")
saved = joblib.load("model.joblib")  # created by training

file = st.file_uploader("Upload orders CSV", type="csv")
if not file:
    st.stop()

orders = pd.read_csv(file)
missing = [c for c in saved["features"] if c not in orders.columns]
if missing:
    st.error(f"Missing columns: {', '.join(missing)}")
    st.stop()

orders["late_risk"] = saved["model"].predict_proba(orders[saved["features"]])[:, 1].round(3)
orders["alert"] = orders.late_risk >= saved["threshold"]
orders = orders.sort_values("late_risk", ascending=False)
st.dataframe(orders)

if not os.getenv("OPENROUTER_API_KEY"):
    st.info("Set OPENROUTER_API_KEY to turn on questions.")
    st.stop()

from openai import OpenAI

question = st.chat_input("Ask about these orders")
if question:
    st.chat_message("user").write(question)
    system = (
        f"You answer questions about delivery orders. There are {len(orders)} orders, "
        f"{int(orders.alert.sum())} with alerts. late_risk is a model score; alert threshold "
        f"is {saved['threshold']:.2f}. Below are up to 50 highest-risk orders. Use only this "
        "data. The model gives no reasons, so call any explanation a possibility.\n\n"
        + orders.head(50).to_csv(index=False))
    try:
        client = OpenAI(base_url="https://openrouter.ai/api/v1",
                        api_key=os.getenv("OPENROUTER_API_KEY"))
        reply = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": question}])
        st.chat_message("assistant").write(reply.choices[0].message.content)
    except Exception as e:
        st.error(f"Could not get an answer: {e}")
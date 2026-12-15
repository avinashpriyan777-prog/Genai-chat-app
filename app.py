"""Streamlit UI for the Module 03 AI Chat Application."""

from __future__ import annotations

import json
import os
import streamlit as st
from llm_client import (
    BudgetExceededError,
    ChatConfig,
    UsageTracker,
    send_chat_message,
)

st.set_page_config(page_title="Codomax AI Chat App", page_icon="🤖", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "tracker" not in st.session_state:
    st.session_state.tracker = UsageTracker()

with st.sidebar:
    st.title("⚙️ Chat & API Settings")

    provider = st.selectbox("Provider", ["demo", "gemini", "openai"], index=0)
    model_options = {
        "demo": ["demo-local"],
        "gemini": ["gemini-2.5-flash", "gemini-2.5-pro"],
        "openai": ["gpt-4o-mini", "gpt-4o"],
    }
    model = st.selectbox("Model", model_options[provider])

    api_key = ""
    if provider != "demo":
        env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        has_env = bool(os.getenv(env_var, ""))
        api_key = st.text_input(
            f"{env_var} {'(loaded from env)' if has_env else ''}",
            type="password",
            placeholder="Optional if set in .env",
        )

    st.subheader("Custom Instructions")
    system_instruction = st.text_area(
        "System Prompt",
        value="You are a helpful, concise Generative AI engineering assistant.",
        height=95,
    )

    st.subheader("Model & Token Optimization")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.4, 0.05)
    top_p = st.slider("Top-P", 0.1, 1.0, 0.95, 0.05)
    max_tokens = st.slider("Max Output Tokens", 64, 2048, 512, 64)
    max_history_turns = st.slider("Context History Turns", 1, 20, 8)
    structured_json = st.toggle("Structured JSON Response", value=False)
    budget_limit = st.number_input("Session Budget Cap (USD)", min_value=0.01, max_value=20.0, value=0.50, step=0.05)

    st.divider()
    st.subheader("📊 Usage & Cost")
    tracker: UsageTracker = st.session_state.tracker
    col1, col2 = st.columns(2)
    col1.metric("Input Tok", tracker.input_tokens)
    col2.metric("Output Tok", tracker.output_tokens)
    st.metric("Est. Session Cost", f"${tracker.total_cost_usd:.5f} / ${budget_limit:.2f}")

    c_clear, c_export = st.columns(2)
    if c_clear.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.tracker = UsageTracker()
        st.rerun()

    c_export.download_button(
        "Export JSON",
        data=json.dumps(st.session_state.messages, indent=2),
        file_name="chat_history.json",
        mime="application/json",
        use_container_width=True,
    )

st.title("🤖 AI Chat Application")
st.caption("Codomax Generative AI Internship — Module 03: LLM APIs, History, Structured Output & Cost Control")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("is_json"):
            st.code(msg["content"], language="json")
        else:
            st.markdown(msg["content"])
        if "meta" in msg:
            st.caption(msg["meta"])

if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    cfg = ChatConfig(
        provider=provider,
        model=model,
        system_instruction=system_instruction,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_tokens,
        max_history_turns=max_history_turns,
        structured_json=structured_json,
        budget_limit_usd=budget_limit,
    )

    with st.chat_message("assistant"):
        with st.spinner("Generating response..."):
            try:
                history_payload = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                result = send_chat_message(
                    user_message=prompt,
                    history=history_payload,
                    cfg=cfg,
                    tracker=st.session_state.tracker,
                    api_key_override=api_key,
                )
                reply = result["reply"]
                meta = (
                    f"in: {result['input_tokens']} tok · out: {result['output_tokens']} tok · "
                    f"cost: ${result['cost_usd']:.6f} · {result['latency_ms']} ms"
                )
                if structured_json:
                    st.code(reply, language="json")
                else:
                    st.markdown(reply)
                st.caption(meta)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "meta": meta, "is_json": structured_json}
                )
            except (ValueError, BudgetExceededError, RuntimeError) as err:
                st.error(f"⚠️ {err}")

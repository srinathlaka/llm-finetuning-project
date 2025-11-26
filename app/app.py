# app/app.py

import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
LORA_PATH = "lora_out"


@st.cache_resource
def load_model_and_tokenizer():
    """Load base model + LoRA adapter once."""
    tokenizer = AutoTokenizer.from_pretrained(LORA_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="cpu"   # CPU inference
    )

    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.eval()
    return model, tokenizer


def generate_response(
    model,
    tokenizer,
    instruction: str,
    max_new_tokens: int = 80,
    temperature: float = 0.4,
    top_p: float = 0.85,
) -> str:
    """Generate a response from the fine-tuned model."""
    prompt = (
    "You are a helpful AI assistant. Answer clearly, correctly, and politely.\n"
    "If the question is unrelated to customer support, still give the correct answer.\n"
    "Keep responses short and simple.\n\n"
    f"### Instruction:\n{instruction}\n\n### Response:\n"
)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in text:
        text = text.split("### Response:")[-1].strip()
    return text


# ---------------------- UI LAYOUT ---------------------- #

st.set_page_config(
    page_title="LLM Fine-tuning Project",
    page_icon="🤖",
    layout="wide",
)

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    st.markdown(
        "This assistant uses **TinyLlama** fine-tuned with **LoRA** "
        "on a small customer-support dataset."
    )

    temperature = st.slider(
        "Temperature (creativity)",
        min_value=0.1,
        max_value=1.0,
        value=0.4,
        step=0.1,
    )

    top_p = st.slider(
        "Top-p (nucleus sampling)",
        min_value=0.5,
        max_value=1.0,
        value=0.85,
        step=0.05,
    )

    max_tokens = st.slider(
        "Max new tokens",
        min_value=20,
        max_value=150,
        value=80,
        step=10,
    )

    st.markdown("---")
    if st.button("🧹 Clear conversation"):
        st.session_state.history = []

    st.markdown("**Note:** Running on CPU, responses can take a few seconds.")

# Main area
st.title("Fine-tuned Support Assistant (TinyLlama + LoRA)")
st.caption("Ask product / support related questions. The model runs locally on CPU.")

if "history" not in st.session_state:
    st.session_state.history = []

# Input area
st.markdown("### 💬 Chat")
user_input = st.text_input("Your question", placeholder="e.g. How can I reset my password?")

send_col, _ = st.columns([1, 4])
with send_col:
    send_clicked = st.button("Send")

if send_clicked and user_input.strip():
    with st.spinner("Generating response..."):
        model, tokenizer = load_model_and_tokenizer()
        answer = generate_response(
            model,
            tokenizer,
            user_input,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
    st.session_state.history.append((user_input, answer))

# Conversation history
st.markdown("---")
st.markdown("### 🧾 Conversation")

if not st.session_state.history:
    st.info("No messages yet. Ask a question above to start the conversation.")
else:
    for q, a in reversed(st.session_state.history):
        st.markdown("**You:** " + q)
        st.markdown("**Bot:** " + a)
        st.markdown("---")

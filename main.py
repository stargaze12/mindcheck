from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="MindCheck – Mental Health Companion")

# CORS for frontend JS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory chat histories: {user_id: [{"role": "user"/"assistant", "text": "..."}]}
histories = {}

# ---- LLM: Mistral (free from Hugging Face) ----
# NOTE: This is a 7B model and needs a decent machine (ideally GPU).
# You can swap to a smaller model if needed.
# generator = pipeline(
#     "text-generation",
#     model="mistralai/Mistral-7B-Instruct-v0.2",
#     max_new_tokens=256,
#     temperature=0.7,
#     top_p=0.9,
# )

generator = pipeline(
    "text-generation",
    model="distilgpt2",  # A lighter, more efficient model
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
)

class Msg(BaseModel):
    user: str
    text: str


def build_prompt(user_id: str, new_user_text: str, max_turns: int = 6) -> str:
    """
    Build a conversation-style prompt for Mistral using recent turns.
    """
    system_prompt = (
        "You are MindCheck, a kind, calm mental health support assistant. "
        "You are NOT a therapist or doctor. You respond briefly (2–5 sentences), "
        "with empathy and validation. You often suggest simple, practical steps "
        "like breathing exercises, journaling, or reaching out to a trusted person. "
        "You encourage professional help when needed."
    )

    history = histories.get(user_id, [])
    recent = history[-max_turns:] if len(history) > max_turns else history

    convo = system_prompt + "\n\n"

    for msg in recent:
        if msg["role"] == "user":
            convo += f"User: {msg['text']}\n"
        else:
            convo += f"Assistant: {msg['text']}\n"

    convo += f"User: {new_user_text}\nAssistant:"
    return convo


def safe_generate(user_id: str, user_text: str) -> str:
    """
    Basic safety filter + LLM generation.
    """
    lower = user_text.lower()
    crisis_keywords = [
        "suicide",
        "kill myself",
        "end my life",
        "self-harm",
        "cut myself",
        "i don't want to live",
    ]

    if any(k in lower for k in crisis_keywords):
        return (
            "I'm really glad you reached out. It sounds like you're going through something very intense. "
            "I’m not a crisis service, but your safety is the most important thing. "
            "Please contact your local emergency number or a trusted mental health professional immediately. "
            "If available in your country, you can also reach a crisis hotline for immediate support."
        )

    prompt = build_prompt(user_id, user_text)

    try:
        raw = generator(prompt)[0]["generated_text"]
        reply = raw[len(prompt):].strip()
    except Exception:
        reply = (
            "Thank you for sharing that with me. "
            "I'm here to listen and support you. Can you tell me a bit more about how you're feeling right now?"
        )

    # Fallback if model returns something odd
    if not reply or len(reply) < 3:
        reply = (
            "I'm here to listen. It sounds like this is weighing on you. "
            "Can you share a bit more about what's been happening?"
        )

    return reply


@app.get("/", response_class=FileResponse)
def index():
    return FileResponse("index.html")


@app.post("/api/send")
def send_message(msg: Msg):
    user_id = msg.user
    text = msg.text.strip()
    if not text:
        return {"reply": ""}

    history = histories.setdefault(user_id, [])
    history.append({"role": "user", "text": text})

    reply = safe_generate(user_id, text)
    history.append({"role": "assistant", "text": reply})

    return {"reply": reply}


@app.get("/api/history/{user}")
def get_history(user: str):
    return {"history": histories.get(user, [])}


@app.post("/api/clear/{user}")
def clear_history(user: str):
    histories[user] = []
    return {"status": "cleared"}

import re

import os
import threading
import time
import requests
import uvicorn
import gradio as gr
import engine

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="StudyMate AI")
generation_lock = threading.Lock()

class ChatRequest(BaseModel):
    question: str
    session_id: str

class ChatResponse(BaseModel):
    answer: str
    session_id: str

@app.get("/")
def home():
    return {"message": "StudyMate AI backend is running"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    with generation_lock:
        answer = engine.conversational_rag(
            request.question,
            request.session_id
        )

    return ChatResponse(
        answer=answer,
        session_id=request.session_id
    )


WELCOME = "Hello! Welcome to StudyMate AI. 🎓 What's your name?"

def personalized_respond(question, history, session_id, student_name):
    question = question.strip()
    history = history or []

    if not question:
        return "", history, student_name

    if not student_name:
        student_name = re.sub(
            r"^(?:(?:hi|hey|hello)[,\s!]+)?(?:my\s+nam\w*\s+is\s+|i\s+am\s+|i['’]m\s+|call\s+me\s+)",
            "",
            question,
            flags=re.IGNORECASE
        ).strip(" .!,")[:60].title()

        greeting = (
            f"Hi {student_name}! 👋\n\n"
            "I'm StudyMate AI, your personal NLP tutor. "
            "I'm here to help you understand Natural Language Processing. "
            "Feel free to ask me any questions related to your NLP lectures!"
        )

        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": greeting}
        ]

        return "", history, student_name

    question_box, history = engine.respond(
        question, history, session_id
    )

    return question_box, history, student_name


def personalized_new_chat():
    return (
        "",
        [{"role": "assistant", "content": WELCOME}],
        engine.create_session(),
        ""
    )


def main():
    password = os.environ["DEMO_PASSWORD"]
    engine.initialize()

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=8000
    )

    server = uvicorn.Server(config)

    threading.Thread(
        target=server.run,
        daemon=True
    ).start()

    for _ in range(100):
        try:
            if requests.get(
                "http://127.0.0.1:8000/",
                timeout=1
            ).status_code == 200:
                break
        except requests.RequestException:
            pass

        time.sleep(0.2)
    else:
        raise RuntimeError("Backend failed to start")

    with gr.Blocks(title="StudyMate AI") as demo:
        gr.Markdown("""
# 🎓 Welcome to StudyMate AI
### Your Intelligent NLP Learning Companion

Explore NLP concepts, ask follow-up questions and receive
lecture-grounded explanations with source citations.

**Hybrid RAG · Conversational Memory · Query Decomposition · Source Attribution**
""")

        with gr.Accordion("📚 Explore the Knowledge Base", open=False):
            gr.Markdown("""
### Knowledge Base Overview

- **Subject:** Natural Language Processing (NLP)
- **Lecture documents:** 12
- **Indexed knowledge chunks:** 308

### Topics Covered

- Natural Language Processing fundamentals
- Language modelling
- RNNs and LSTMs
- Attention mechanisms
- Transformers and BERT
- Large Language Models
- LoRA and parameter-efficient fine-tuning
- Autoregressive generation
- Decoding strategies and KV caching

### Scope and Limitations

StudyMate AI generates answers using indexed lecture materials.
It is designed to abstain when sufficient supporting information
is unavailable, although generated answers may still contain errors.
""")

        session_state = gr.State(value=engine.create_session)
        student_name = gr.State(value="")
        chatbot = gr.Chatbot(
            label="StudyMate AI",
            height=450,
            value=[{"role": "assistant", "content": WELCOME}]
        )

        with gr.Row():
            question_box = gr.Textbox(
                placeholder="Ask a question about your lectures...",
                label="Your Prompt",
                scale=5
            )
            send_button = gr.Button("Send", variant="primary")

        new_chat_button = gr.Button("New Chat")

        send_button.click(
            personalized_respond,
            inputs=[question_box, chatbot, session_state, student_name],
            outputs=[question_box, chatbot, student_name],
            concurrency_id="generation"
        )

        question_box.submit(
            personalized_respond,
            inputs=[question_box, chatbot, session_state, student_name],
            outputs=[question_box, chatbot, student_name],
            concurrency_id="generation"
        )

        new_chat_button.click(
            personalized_new_chat,
            outputs=[question_box, chatbot, session_state, student_name]
        )

    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        auth=("studymate", password)
    )

if __name__ == "__main__":
    main()

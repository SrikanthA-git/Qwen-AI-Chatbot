from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from transformers import pipeline

# Create FastAPI app FIRST
app = FastAPI()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model location
model_folder = "model/Qwen_Qwen2.5-0.5B-Instruct"

print("Loading Qwen AI Model...")

# Load model
ai = pipeline(
    "text-generation",
    model=model_folder,
    tokenizer=model_folder,
    device=-1
)

print("Qwen Model Loaded Successfully!")

# Home API
@app.get("/")
def home():
    return FileResponse("index.html")
# Chat API
@app.get("/ask")
def ask(question: str):

    messages = [
        {"role": "user", "content": question}
    ]

    result = ai(
        messages,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7
    )

    generated = result[0]["generated_text"]

    if isinstance(generated, list):
        answer = generated[-1]["content"]
    else:
        answer = generated

    return {"answer": answer}

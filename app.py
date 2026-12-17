
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel, Field
from transformers import T5ForConditionalGeneration, T5Tokenizer
from typing import Literal
import torch
import re
import os
from pathlib import Path
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_ID = "Tarang1820/text-summarizer-t5"
HF_TOKEN = os.getenv("HF_TOKEN")

app = FastAPI(
    title="Text Summarizer App",
    description="AI Text Summarization using T5 Transformer",
    version="2.0"
)


# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# ==========================================
# 3. LOAD TRAINED MODEL FROM HUGGING FACE
# ==========================================

print("Loading trained model from Hugging Face...")

model = T5ForConditionalGeneration.from_pretrained(
    MODEL_ID,
    token=HF_TOKEN if HF_TOKEN else True
)

tokenizer = T5Tokenizer.from_pretrained(
    MODEL_ID,
    token=HF_TOKEN if HF_TOKEN else True
)

print("Model loaded successfully!")


# ==========================================
# 4. FRONTEND CONFIGURATION
# ==========================================

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


# ==========================================
# 5. INPUT VALIDATION
# ==========================================

class DialogueInput(BaseModel):

    dialogue: str = Field(
        min_length=1,
        max_length=20000,
        description="Text or conversation to summarize"
    )

    summary_length: Literal[
        "short",
        "medium",
        "long"
    ] = "medium"


# ==========================================
# 6. CLEAN INPUT TEXT
# ==========================================

def clean_data(text: str) -> str:

    text = re.sub(r"\r\n", " ", text)

    text = re.sub(r"\s+", " ", text)

    text = re.sub(r"<.*?>", " ", text)

    text = text.strip().lower()

    return text


# ==========================================
# 7. SUMMARY LENGTH CONFIGURATION
# ==========================================

LENGTH_SETTINGS = {

    "short": {
        "min": 10,
        "max": 40
    },

    "medium": {
        "min": 25,
        "max": 80
    },

    "long": {
        "min": 45,
        "max": 130
    }

}


# ==========================================
# 8. GENERATE SUMMARY
# ==========================================

def summarize_dialogue(
    dialogue: str,
    summary_length: str
) -> str:

    dialogue = clean_data(dialogue)

    if not dialogue:
        raise ValueError(
            "Please enter some text to summarize."
        )

    # Get selected summary settings
    settings = LENGTH_SETTINGS[summary_length]

    min_tokens = settings["min"]

    max_tokens = settings["max"]

    # Tokenize input
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Generate summary
    with torch.inference_mode():

        outputs = model.generate(

            input_ids=inputs["input_ids"],

            attention_mask=inputs["attention_mask"],

            min_new_tokens=min_tokens,

            max_new_tokens=max_tokens,

            num_beams=4,

            early_stopping=True,

            no_repeat_ngram_size=3

        )

    # Decode generated tokens
    summary = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return summary.strip()


# ==========================================
# 9. SUMMARIZATION API
# ==========================================

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):

    try:

        summary = summarize_dialogue(

            dialogue_input.dialogue,

            dialogue_input.summary_length

        )

        return {

            "summary": summary,

            "summary_length": dialogue_input.summary_length

        }

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        print("Summarization error:", str(e))

        raise HTTPException(

            status_code=500,

            detail="An error occurred while generating the summary."

        )


# ==========================================
# 10. HOMEPAGE
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(

        request=request,

        name="index.html",

        context={}

    )


# ==========================================
# 11. HEALTH CHECK
# ==========================================

@app.get("/health")
async def health_check():

    return {

        "status": "healthy",

        "model": MODEL_ID,

        "device": str(device)
        
    }

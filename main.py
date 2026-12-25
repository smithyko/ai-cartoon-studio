import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq

app = FastAPI(title="AI Cartoon Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ScriptRequest(BaseModel):
    topic: str
    characters: str = "Зорг и Блип"
    scenes: int = 5

@app.get("/")
def home():
    return {"status": "AI Cartoon Studio работает"}

@app.post("/generate")
def generate_script(data: ScriptRequest):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Не настроен GROQ_API_KEY"
        )

    try:
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Ты сценарист коротких мультфильмов "
                        "для русскоязычной аудитории. "
                        "Пиши живые диалоги, юмор и поучительный "
                        "финал. Разделяй сценарий на сцены."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Тема: {data.topic}. "
                        f"Персонажи: {data.characters}. "
                        f"Количество сцен: {data.scenes}. "
                        "Напиши полный сценарий на русском языке."
                    )
                }
            ],
            temperature=0.8,
        )

        return {
            "success": True,
            "script": response.choices[0].message.content
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
from gradio_client import Client

app = FastAPI(title="AI Cartoon Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WAN_SPACE = "AST-1320/Wan-2.2-14B-Image-to-Video-Lightning"


class ScriptRequest(BaseModel):
    topic: str
    characters: str = "Мистер Блэк и Смит"
    scenes: int = 5


@app.get("/")
def home():
    return {
        "status": "AI Cartoon Studio работает",
        "script_engine": "Groq",
        "video_engine": "Wan 2.2",
        "video_status": "Ожидает подключения"
    }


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
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": """
Ты профессиональный сценарист коротких
2D-мультфильмов для русскоязычной аудитории.

Главные герои:

Мистер Блэк — статный мужчина около 55 лет,
в чёрном цилиндре и длинном сюртуке.
Спокойный, умный, ироничный, говорит медленно.

Смит — молодой собеседник.
Любознательный, эмоциональный, задаёт вопросы.

Правила:
1. Пиши только на русском языке.
2. Используй реальные исторические факты.
3. Не выдумывай факты и диалоги исторических лиц.
4. Разделяй историю на указанное число сцен.
5. Для каждой сцены указывай место действия,
описание происходящего и диалог героев.
6. Диалоги должны быть живыми, с юмором и иронией.
7. В конце обязательно добавляй поучительный вывод.
8. Не делай историю слишком короткой.
9. Заголовки оформляй как «Сцена 1», «Сцена 2» и так далее.
"""
                },
                {
                    "role": "user",
                    "content": f"""
Создай сценарий мультфильма.

Тема: {data.topic}
Персонажи: {data.characters}
Количество сцен: {data.scenes}

Структура:
Название.
Краткое вступление.
Сцены с описанием и диалогами.
Поучительный финал.
"""
                }
            ],
            max_completion_tokens=6000
        )

        script = response.choices[0].message.content

        return {
            "success": True,
            "script": script
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.get("/wan-api-info")
def wan_api_info():
    try:
        client = Client(WAN_SPACE)

        api_info = client.view_api(
            return_format="dict"
        )

        return {
            "success": True,
            "space": WAN_SPACE,
            "api": api_info
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Не удалось получить API Wan 2.2: {str(e)}"
        )

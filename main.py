
import os
import base64
import tempfile
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from groq import Groq
from gradio_client import Client, handle_file

app = FastAPI(title="AI Cartoon Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WAN_SPACE = "AST-1320/Wan-2.2-14B-Image-to-Video-Lightning"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount("/videos", StaticFiles(directory=str(OUTPUT_DIR)), name="videos")


class ScriptRequest(BaseModel):
    topic: str
    characters: str = "Мистер Блэк и Смит"
    scenes: int = Field(default=5, ge=3, le=10)


class VideoRequest(BaseModel):
    image_data: str
    prompt: str
    duration_seconds: float = 5.1
    steps: int = 6


@app.get("/")
def home():
    return {
        "status": "AI Cartoon Studio работает",
        "script_engine": "Groq",
        "video_engine": "Wan 2.2",
        "video_status": "Подключён"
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

Мистер Блэк:
Высокий статный мужчина около 55 лет.
Чёрный цилиндр, длинный чёрный сюртук,
тёмный жилет, седые усы, трость
с серебряным набалдашником.
Серьёзный, умный, спокойный.
Говорит медленно. Никогда не улыбается.

Мистер Смит:
Стройный молодой мужчина 23 лет.
Высокая светлая причёска-квифф,
яркий бомбер, белая футболка,
современные кроссовки, смартфон.
Уверенный, эмоциональный, любознательный.
Говорит быстро.

Правила:
1. Только русский язык.
2. Используй реальные исторические факты.
3. Не выдумывай исторические события.
4. Разделяй историю на указанное число сцен.
5. Каждая сцена должна иметь место,
описание действий и диалог.
6. Диалоги живые, с юмором и иронией.
7. В конце добавляй поучительный вывод.
8. Заголовки: Сцена 1, Сцена 2 и так далее.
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
Вступление.
Сцены с описанием и диалогами.
Поучительный финал.
"""
                }
            ],
            max_completion_tokens=6000
        )

        return {
            "success": True,
            "script": response.choices[0].message.content
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-video")
def generate_video(data: VideoRequest):
    temp_image = None

    try:
        image_data = data.image_data

        if "," in image_data and image_data.startswith("data:"):
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data)

        if not image_bytes:
            raise ValueError("Изображение пустое")

        with tempfile.NamedTemporaryFile(
            suffix=".png", delete=False
        ) as temp:
            temp.write(image_bytes)
            temp_image = temp.name

        client = Client(WAN_SPACE)

        result = client.predict(
            handle_file(temp_image),
            None,
            data.prompt,
            float(data.steps),
            "Bright tones, overexposed, static, blurred details, subtitles, low quality, deformed faces, extra fingers",
            float(data.duration_seconds),
            1.0,
            1.0,
            0,
            True,
            6,
            "UniPCMultistep",
            3.0,
            "16",
            True,
            False,
            True,
            api_name="/generate_video"
        )

        video_result = result[0]

        if isinstance(video_result, dict):
            video_path = video_result.get("path")
        else:
            video_path = str(video_result)

        if not video_path or not os.path.isfile(video_path):
            raise RuntimeError("Wan 2.2 не вернул готовый видеофайл")

        filename = f"video_{os.urandom(6).hex()}.mp4"
        destination = OUTPUT_DIR / filename

        shutil.copy2(video_path, destination)

        return {
            "success": True,
            "video_url": f"/videos/{filename}",
            "filename": filename
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка генерации видео: {str(e)}"
        )

    finally:
        if temp_image and os.path.exists(temp_image):
            os.remove(temp_image)


@app.get("/wan-api-info")
def wan_api_info():
    try:
        client = Client(WAN_SPACE)
        api_info = client.view_api(return_format="dict")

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

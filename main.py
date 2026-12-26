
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


# =========================
# НАСТРОЙКИ
# =========================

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

app.mount(
    "/videos",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="videos"
)


# =========================
# МОДЕЛИ ДАННЫХ
# =========================

class ScriptRequest(BaseModel):
    topic: str
    characters: str = "Мистер Блэк и Смит"
    scenes: int = Field(default=5, ge=3, le=10)


class VideoRequest(BaseModel):
    image_data: str
    prompt: str
    duration_seconds: float = Field(default=5.1, ge=0.5, le=20.1)
    steps: int = Field(default=6, ge=1, le=30)


# =========================
# ГЛАВНАЯ СТРАНИЦА
# =========================

@app.get("/")
def home():
    return {
        "status": "AI Cartoon Studio работает",
        "script_engine": "Groq",
        "video_engine": "Wan 2.2",
        "video_endpoint": "/generate-video",
        "video_status": "Готов к тестированию"
    }


# =========================
# ГЕНЕРАЦИЯ СЦЕНАРИЯ
# =========================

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

ГЛАВНЫЕ ПЕРСОНАЖИ:

МИСТЕР БЛЭК:
Высокий статный мужчина около 55 лет.
Чёрный цилиндр, длинный чёрный сюртук,
тёмный жилет, белая рубашка.
Аккуратные седые усы, густые тяжёлые брови.
Трость с серебряным набалдашником.
Серьёзный проницательный взгляд.
Никогда не улыбается.
Говорит спокойно, медленно и с иронией.

МИСТЕР СМИТ:
Стройный молодой мужчина 23 лет.
Высокая светлая причёска-квифф.
Яркий бомбер, белая футболка,
современные кроссовки и смартфон.
Уверенный, эмоциональный и любознательный.
Говорит быстро.

ПРАВИЛА:
1. Только русский язык.
2. Используй реальные исторические факты.
3. Не выдумывай исторические события.
4. Разделяй историю на указанное число сцен.
5. Каждая сцена содержит место действия,
описание происходящего и диалог.
6. Диалоги живые, с юмором и иронией.
7. В конце обязательно поучительный вывод.
8. Заголовки: Сцена 1, Сцена 2 и так далее.
9. Не меняй характеры персонажей.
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

        script = response.choices[0].message.content

        if not script:
            raise RuntimeError("Groq вернул пустой сценарий")

        return {
            "success": True,
            "script": script
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка генерации сценария: {str(e)}"
        )


# =========================
# ГЕНЕРАЦИЯ ВИДЕО WAN 2.2
# =========================

@app.post("/generate-video")
def generate_video(data: VideoRequest):

    temp_image = None

    try:

        # Получаем изображение
        image_data = data.image_data.strip()

        if image_data.startswith("data:"):
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(
            image_data,
            validate=True
        )

        if not image_bytes:
            raise ValueError("Изображение пустое")

        # Создаём временный файл
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False
        ) as temp:

            temp.write(image_bytes)
            temp_image = temp.name

        # Подключаем Wan 2.2
        client = Client(WAN_SPACE)

        # Отправляем параметры строго
        # в порядке API Wan 2.2
        result = client.predict(
            handle_file(temp_image),       # input_image
            None,                          # last_image
            data.prompt,                   # prompt
            float(data.steps),             # steps

            "Bright tones, overexposed, "
            "static, blurred details, "
            "subtitles, low quality, "
            "deformed faces, extra fingers",  # negative_prompt

            float(data.duration_seconds),  # duration_seconds
            1.0,                           # guidance_scale
            1.0,                           # guidance_scale_2
            0,                             # seed
            True,                          # randomize_seed
            6,                             # quality
            "UniPCMultistep",              # scheduler
            3.0,                           # flow_shift
            "16",                          # frame_multiplier
            True,                          # safe_mode
            False,                         # auto_lora_enabled
            True,                          # video_component

            api_name="/generate_video"
        )

        # Wan возвращает:
        # result[0] — Preview
        # result[1] — Download Video
        # result[2] — Seed

        if not isinstance(result, (list, tuple)):
            raise RuntimeError(
                "Неожиданный формат ответа Wan 2.2"
            )

        if len(result) < 2:
            raise RuntimeError(
                f"Wan вернул недостаточно данных: {result}"
            )

        video_result = result[1]

        if isinstance(video_result, dict):
            video_path = video_result.get("path")
        else:
            video_path = str(video_result)

        if not video_path or not os.path.isfile(video_path):
            raise RuntimeError(
                f"Видео не найдено. Ответ Wan: {video_result}"
            )

        # Сохраняем MP4
        filename = f"video_{os.urandom(6).hex()}.mp4"
        destination = OUTPUT_DIR / filename

        shutil.copy2(video_path, destination)

        return {
            "success": True,
            "message": "Видео успешно создано",
            "filename": filename,
            "video_url": f"/videos/{filename}",
            "seed": result[2] if len(result) > 2 else None
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Ошибка генерации видео: {str(e)}"
        )

    finally:

        if temp_image and os.path.exists(temp_image):
            os.remove(temp_image)


# =========================
# ПРОВЕРКА API WAN 2.2
# =========================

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
            detail=f"Ошибка подключения к Wan 2.2: {str(e)}"
        )

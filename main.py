
import os
import base64
import json
import time
import shutil
import urllib.request
import urllib.error
import urllib.parse
import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from groq import Groq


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

AGNES_API_KEY = os.getenv("AGNES_API_KEY")

AGNES_BASE_URL = os.getenv(
    "AGNES_BASE_URL",
    "https://apihub.agnes-ai.com/v1"
)

AGNES_MODEL = "agnes-video-2.5-flash"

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
    duration_seconds: int = Field(default=5, ge=4, le=12)
    steps: int = Field(default=6, ge=1, le=30)


# =========================
# HTTP ЗАПРОСЫ AGNES
# =========================

def agnes_request(url, method="GET", payload=None):

    if not AGNES_API_KEY:
        raise RuntimeError(
            "Переменная AGNES_API_KEY не настроена в Render"
        )

    headers = {
        "Authorization": f"Bearer {AGNES_API_KEY}",
        "Content-Type": "application/json"
    }

    body = None

    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=180
        ) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as e:
        error_body = e.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Agnes API HTTP {e.code}: {error_body[:2000]}"
        )

    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Ошибка соединения с Agnes API: {str(e)}"
        )


# =========================
# СОЗДАНИЕ DATA URI
# =========================

def make_image_data_uri(image_bytes, extension):

    mime_type = mimetypes.guess_type(
        "image" + extension
    )[0]

    if not mime_type:
        mime_type = "image/png"

    encoded = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


# =========================
# СКАЧИВАНИЕ ВИДЕО
# =========================

def download_video(video_url, destination):

    request = urllib.request.Request(
        video_url,
        headers={
            "Authorization": f"Bearer {AGNES_API_KEY}"
        }
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=300
        ) as response:
            with open(destination, "wb") as output:
                shutil.copyfileobj(response, output)

    except urllib.error.HTTPError as e:
        raise RuntimeError(
            f"Ошибка скачивания видео: HTTP {e.code}"
        )


# =========================
# ГЕНЕРАЦИЯ ВИДЕО AGNES
# =========================

def create_video(
    image_bytes,
    extension,
    prompt,
    duration_seconds,
    steps=6
):

    if not AGNES_API_KEY:
        raise RuntimeError(
            "Добавь AGNES_API_KEY в Render Environment"
        )

    if not image_bytes:
        raise RuntimeError("Изображение пустое")

    duration_seconds = int(round(duration_seconds))

    if not 4 <= duration_seconds <= 12:
        raise RuntimeError(
            "Длительность должна быть от 4 до 12 секунд"
        )

    destination = None

    try:

        image_uri = make_image_data_uri(
            image_bytes,
            extension
        )

        # Создание задачи Agnes

        payload = {
            "model": AGNES_MODEL,
            "prompt": prompt,
            "mode": "keyframe",
            "first_frame": image_uri,
            "seconds": str(duration_seconds),
            "size": "720P",
            "n": 1
        }

        # ВАЖНО:
        # aspect_ratio не передаём.
        # В режиме keyframe пропорции
        # берутся из исходного изображения.

        create_url = (
            AGNES_BASE_URL.rstrip("/") + "/videos"
        )

        result = agnes_request(
            create_url,
            method="POST",
            payload=payload
        )

        video_id = (
            result.get("video_id")
            or result.get("id")
        )

        if not video_id:
            raise RuntimeError(
                f"Agnes не вернул video_id: {result}"
            )

        # Ожидание готовности видео

        poll_url = (
            "https://apihub.agnes-ai.com/agnesapi?"
            + urllib.parse.urlencode({
                "video_id": video_id,
                "model_name": AGNES_MODEL
            })
        )

        deadline = time.time() + 1800

        video_url = None
        final_status = None

        while time.time() < deadline:

            time.sleep(10)

            status_result = agnes_request(
                poll_url,
                method="GET"
            )

            final_status = status_result.get("status")

            if final_status == "completed":

                video_url = status_result.get("url")

                if not video_url:
                    raise RuntimeError(
                        "Видео готово, но ссылка отсутствует: "
                        f"{status_result}"
                    )

                break

            if final_status == "failed":
                raise RuntimeError(
                    f"Agnes не смог создать видео: {status_result}"
                )

        if not video_url:
            raise RuntimeError(
                "Время ожидания истекло. "
                f"Последний статус: {final_status}"
            )

        # Сохранение MP4

        filename = (
            f"video_{os.urandom(6).hex()}.mp4"
        )

        destination = OUTPUT_DIR / filename

        download_video(
            video_url,
            destination
        )

        if (
            not destination.exists()
            or destination.stat().st_size == 0
        ):
            raise RuntimeError(
                "Сохранённый видеофайл пуст"
            )

        return {
            "success": True,
            "message": "Видео успешно создано через Agnes AI",
            "engine": AGNES_MODEL,
            "video_id": video_id,
            "filename": filename,
            "video_url": f"/videos/{filename}"
        }

    except Exception as e:

        if destination and destination.exists():
            destination.unlink()

        raise RuntimeError(str(e))


# =========================
# ГЛАВНАЯ СТРАНИЦА
# =========================

@app.get("/")
def home():

    return {
        "status": "AI Cartoon Studio работает",
        "script_engine": "Groq",
        "video_engine": AGNES_MODEL,
        "video_endpoint": "/generate-video-upload",
        "agnes_api_key": (
            "configured" if AGNES_API_KEY else "missing"
        ),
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
4. Строго соблюдай тему пользователя.
5. Не заменяй тему другой историей.
6. Разделяй историю на указанное число сцен.
7. Каждая сцена содержит место действия,
описание происходящего и диалог.
8. Диалоги живые, с юмором и иронией.
9. В конце обязательно поучительный вывод.
10. Заголовки: Сцена 1, Сцена 2 и так далее.
11. Не меняй характеры персонажей.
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

Не отклоняйся от указанной темы.
"""
                }
            ],
            max_completion_tokens=6000
        )

        script = response.choices[0].message.content

        if not script:
            raise RuntimeError(
                "Groq вернул пустой сценарий"
            )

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
# ВИДЕО: ЗАГРУЗКА ФАЙЛА
# =========================

@app.post("/generate-video-upload")
def generate_video_upload(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    duration_seconds: int = Form(5),
    steps: int = Form(6)
):

    try:

        if (
            not image.content_type
            or not image.content_type.startswith("image/")
        ):
            raise HTTPException(
                status_code=400,
                detail="Загрузи файл изображения"
            )

        if not 4 <= duration_seconds <= 12:
            raise HTTPException(
                status_code=400,
                detail="Длительность должна быть от 4 до 12 секунд"
            )

        extension = Path(
            image.filename or "image.png"
        ).suffix.lower()

        if extension not in [
            ".png", ".jpg", ".jpeg", ".webp"
        ]:
            extension = ".png"

        image_bytes = image.file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Файл изображения пуст"
            )

        return create_video(
            image_bytes,
            extension,
            prompt,
            duration_seconds,
            steps
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка генерации видео: {str(e)}"
        )

    finally:
        image.file.close()


# =========================
# ВИДЕО: BASE64 ENDPOINT
# =========================

@app.post("/generate-video")
def generate_video(data: VideoRequest):

    try:

        image_data = data.image_data.strip()
        extension = ".png"

        if image_data.startswith("data:"):

            header, image_data = image_data.split(",", 1)

            if (
                "image/jpeg" in header
                or "image/jpg" in header
            ):
                extension = ".jpg"

            elif "image/webp" in header:
                extension = ".webp"

        image_bytes = base64.b64decode(
            image_data,
            validate=True
        )

        if not image_bytes:
            raise ValueError("Изображение пустое")

        return create_video(
            image_bytes,
            extension,
            data.prompt,
            data.duration_seconds,
            data.steps
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Ошибка генерации видео: {str(e)}"
        )


# =========================
# ПРОВЕРКА AGNES API
# =========================

@app.get("/agnes-api-info")
def agnes_api_info():

    return {
        "success": bool(AGNES_API_KEY),
        "video_engine": AGNES_MODEL,
        "api_base": AGNES_BASE_URL,
        "agnes_api_key": (
            "configured" if AGNES_API_KEY else "missing"
        ),
        "video_endpoint": "/generate-video-upload",
        "mode": "keyframe",
        "resolution": "720P"
    }


# =========================
# СОВМЕСТИМОСТЬ СО СТАРЫМ URL
# =========================

@app.get("/wan-api-info")
def old_wan_api_info():

    return {
        "success": bool(AGNES_API_KEY),
        "message": "Wan 2.2 заменён на Agnes AI",
        "video_engine": AGNES_MODEL,
        "agnes_api_key": (
            "configured" if AGNES_API_KEY else "missing"
        )
    }

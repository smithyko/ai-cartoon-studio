
import os
import base64
import tempfile
import shutil
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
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

HF_TOKEN = os.getenv("HF_TOKEN")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount(
    "/videos",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="videos"
)


# =========================
# ПОДКЛЮЧЕНИЕ WAN 2.2
# =========================

def get_wan_client():
    try:
        if not HF_TOKEN:
            raise RuntimeError(
                "Переменная HF_TOKEN не настроена в Render"
            )

        return Client(
            WAN_SPACE,
            token=HF_TOKEN,
            verbose=False
        )

    except Exception as e:
        raise RuntimeError(
            f"Ошибка авторизации Hugging Face: {str(e)}"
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
# СОХРАНЕНИЕ ВИДЕО
# =========================

def save_wan_video(video_result, destination):

    video_path = None
    video_url = None

    if isinstance(video_result, dict):
        video_path = video_result.get("path")
        video_url = video_result.get("url")

    elif isinstance(video_result, str):
        video_path = video_result

    else:
        video_path = getattr(video_result, "path", None)
        video_url = getattr(video_result, "url", None)

    if video_path and os.path.isfile(video_path):
        shutil.copy2(video_path, destination)
        return

    if video_url and video_url.startswith("http"):
        with urllib.request.urlopen(
            video_url,
            timeout=180
        ) as response:
            with open(destination, "wb") as output:
                shutil.copyfileobj(response, output)
        return

    raise RuntimeError(
        f"Не удалось получить видео: path={video_path}, url={video_url}"
    )


# =========================
# ОБЩАЯ ФУНКЦИЯ WAN 2.2
# =========================

def create_video(
    image_bytes,
    extension,
    prompt,
    duration_seconds,
    steps
):

    temp_image = None
    destination = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp:
            temp.write(image_bytes)
            temp_image = temp.name

        client = get_wan_client()

        result = client.predict(
            handle_file(temp_image),
            None,
            prompt,
            int(steps),
            "Bright tones, overexposed, static, blurred details, subtitles, low quality, deformed faces, extra fingers",
            float(duration_seconds),
            1.0,
            1.0,
            0,
            True,
            6,
            "UniPCMultistep",
            3.0,
            16,
            True,
            False,
            True,
            api_name="/generate_video"
        )

        if not isinstance(result, (list, tuple)):
            raise RuntimeError(
                f"Неожиданный ответ Wan: {result}"
            )

        if len(result) < 3:
            raise RuntimeError(
                f"Wan вернул недостаточно данных: {result}"
            )

        video_result = result[1]

        filename = f"video_{os.urandom(6).hex()}.mp4"
        destination = OUTPUT_DIR / filename

        save_wan_video(video_result, destination)

        if (
            not destination.exists()
            or destination.stat().st_size == 0
        ):
            raise RuntimeError(
                "Сохранённый видеофайл пуст"
            )

        return {
            "success": True,
            "message": "Видео успешно создано",
            "filename": filename,
            "video_url": f"/videos/{filename}",
            "seed": result[2]
        }

    except Exception as e:

        if destination and destination.exists():
            destination.unlink()

        raise RuntimeError(str(e))

    finally:

        if temp_image and os.path.exists(temp_image):
            os.remove(temp_image)


# =========================
# ГЛАВНАЯ СТРАНИЦА
# =========================

@app.get("/")
def home():

    return {
        "status": "AI Cartoon Studio работает",
        "script_engine": "Groq",
        "video_engine": "Wan 2.2",
        "video_endpoint": "/generate-video-upload",
        "huggingface_token": (
            "configured" if HF_TOKEN else "missing"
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
# ГЕНЕРАЦИЯ ВИДЕО ЧЕРЕЗ ЗАГРУЗКУ ФАЙЛА
# =========================

@app.post("/generate-video-upload")
def generate_video_upload(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    duration_seconds: float = Form(5.1),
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

        if not 0.5 <= duration_seconds <= 20.1:
            raise HTTPException(
                status_code=400,
                detail="Длительность должна быть от 0.5 до 20.1 секунды"
            )

        if not 1 <= steps <= 30:
            raise HTTPException(
                status_code=400,
                detail="Steps должен быть от 1 до 30"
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
# СТАРЫЙ BASE64 ENDPOINT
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
# ПРОВЕРКА API WAN 2.2
# =========================

@app.get("/wan-api-info")
def wan_api_info():

    try:
        client = get_wan_client()

        api_info = client.view_api(
            return_format="dict"
        )

        return {
            "success": True,
            "space": WAN_SPACE,
            "huggingface_token": (
                "configured" if HF_TOKEN else "missing"
            ),
            "api": api_info
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка подключения к Wan 2.2: {str(e)}"
        )

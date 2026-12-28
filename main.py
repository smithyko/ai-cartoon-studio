
import os
import re
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from groq import Groq


# ==========================================
# НАСТРОЙКИ
# ==========================================

app = FastAPI(title="AI Cartoon Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

app.mount(
    "/videos",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="videos"
)


# ==========================================
# ПОСТОЯННЫЕ ПЕРСОНАЖИ
# ==========================================

MR_BLACK = """
MR. BLACK:
A tall, imposing, elegant man, approximately 55 years old.
Black top hat.
Long black Victorian frock coat.
Dark waistcoat and white shirt.
Neatly groomed grey moustache.
Thick heavy eyebrows.
Serious, intelligent, penetrating eyes.
Walking cane with a silver knob.

He NEVER smiles.
He is calm, intelligent, skeptical and ironic.
He speaks slowly and deliberately.
"""

MR_SMITH = """
MR. SMITH:
A slim young man, exactly 23 years old.
High-volume blond quiff hairstyle, swept upwards and backwards.
Bright colorful bomber jacket.
Plain white T-shirt.
Modern sneakers.
Smartphone.

Confident, energetic, curious and slightly cheeky.
Expressive gestures and fast speech.
"""

CHARACTER_RULES = """
STRICT CHARACTER CONSISTENCY:

- Never redesign either character.
- Never change their faces or ages.
- Never change hair color or hairstyle.
- Never change clothes or accessories.
- Never swap their identities.
- Never merge the two characters.
- Mr. Black must NEVER smile.
- Mr. Black always has his grey moustache and black top hat.
- Mr. Smith always has his blond high-volume quiff.
- Keep the same recognizable 2D cartoon art style.
- Preserve character proportions in every scene.
"""


# ==========================================
# МОДЕЛИ ДАННЫХ
# ==========================================

class ScriptRequest(BaseModel):
    topic: str
    characters: str = "Мистер Блэк и мистер Смит"
    scenes: int = Field(default=5, ge=1, le=10)


class FlowPromptRequest(BaseModel):
    script: str
    model: str = "Veo 3.1 Lite"
    duration_seconds: int = Field(default=8, ge=4, le=8)


# ==========================================
# GROQ
# ==========================================

def get_groq_client():

    if not GROQ_API_KEY:
        raise RuntimeError(
            "Не настроен GROQ_API_KEY в Render Environment"
        )

    return Groq(api_key=GROQ_API_KEY)


def ask_groq(system_prompt, user_prompt, max_tokens=6000):

    client = get_groq_client()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        max_completion_tokens=max_tokens
    )

    result = response.choices[0].message.content

    if not result:
        raise RuntimeError("Groq вернул пустой ответ")

    return result


# ==========================================
# ГЛАВНАЯ СТРАНИЦА
# ==========================================

@app.get("/")
def home():

    return {
        "status": "AI Cartoon Studio работает",
        "script_engine": "Groq",
        "video_engine": "Google Flow (manual generation)",
        "flow_models": [
            "Veo 3.1 Lite",
            "Omni Flash 1.2"
        ],
        "flow_prompt_endpoint": "/generate-flow-prompts",
        "video_upload_endpoint": "/upload-video",
        "video_library": "/videos/",
        "agnes": "removed",
        "google_api_key_required": False
    }


# ==========================================
# ПРОВЕРКА СТУДИИ
# ==========================================

@app.get("/health")
def health():

    return {
        "success": True,
        "status": "online",
        "groq_configured": bool(GROQ_API_KEY),
        "video_generation": "Google Flow website"
    }


# ==========================================
# ГЕНЕРАЦИЯ СЦЕНАРИЯ
# ==========================================

@app.post("/generate")
def generate_script(data: ScriptRequest):

    try:

        system_prompt = f"""
Ты профессиональный сценарист коротких
2D-мультфильмов для русскоязычной аудитории.

ПЕРСОНАЖИ:

{MR_BLACK}

{MR_SMITH}

ПРАВИЛА:

1. Пиши только на русском языке.
2. Используй реальные исторические факты.
3. Не выдумывай исторические события.
4. Строго соблюдай тему пользователя.
5. Не заменяй тему другой историей.
6. Разделяй историю на указанное число сцен.
7. Каждая сцена содержит место действия,
описание происходящего и диалог.
8. Диалоги живые, с юмором и иронией.
9. Блэк говорит спокойно и медленно.
10. Смит говорит быстро и эмоционально.
11. Не меняй характеры персонажей.
12. В конце обязательно сделай поучительный вывод.

ФОРМАТ:

Название.
Вступление.
Сцена 1.
Место действия.
Описание.
Диалог.

Сцена 2 и далее по аналогии.
Финал.
"""

        script = ask_groq(
            system_prompt,
            f"""
Создай сценарий мультфильма.

Тема: {data.topic}
Персонажи: {data.characters}
Количество сцен: {data.scenes}

Не отклоняйся от темы.
Каждая сцена должна быть пригодна
для последующей видеогенерации.
""",
            max_tokens=6000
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


# ==========================================
# ПОДГОТОВКА ПРОМПТОВ GOOGLE FLOW
# ==========================================

@app.post("/generate-flow-prompts")
def generate_flow_prompts(data: FlowPromptRequest):

    try:

        if not data.script.strip():
            raise HTTPException(
                status_code=400,
                detail="Сценарий не может быть пустым"
            )

        allowed_models = [
            "Veo 3.1 Lite",
            "Omni Flash 1.2"
        ]

        if data.model not in allowed_models:
            raise HTTPException(
                status_code=400,
                detail="Выбери Veo 3.1 Lite или Omni Flash 1.2"
            )

        model_instructions = {
            "Veo 3.1 Lite": """
Prepare prompts optimized for Veo 3.1 Lite.
Focus on cinematic movement, stable camera,
natural character animation and visual continuity.
""",
            "Omni Flash 1.2": """
Prepare concise prompts optimized for Omni Flash 1.2.
Focus on clear actions, expressive gestures,
consistent character appearance and simple camera movement.
"""
        }

        system_prompt = f"""
You are an expert AI animation director
and Google Flow prompt engineer.

YOUR TASK:
Convert a Russian cartoon script into separate
English video-generation prompts.

PERMANENT CHARACTER DESIGNS:

{MR_BLACK}

{MR_SMITH}

{CHARACTER_RULES}

VISUAL STYLE:
Premium high-quality 2D animated cartoon.
Clean outlines, expressive faces,
consistent proportions, detailed backgrounds,
smooth natural animation.
Not photorealistic. Not 3D.

{model_instructions[data.model]}

RULES:

1. Create one separate prompt for every scene.
2. Preserve the original story and dialogue meaning.
3. Describe the location and background.
4. Describe exactly what each character does.
5. Describe facial expressions and body movements.
6. Include camera movement only when useful.
7. Keep the characters visually identical between scenes.
8. Do not introduce new characters unless the script requires them.
9. Do not change clothes, faces, hairstyles or accessories.
10. Do not put subtitles or written text into the video.
11. Do not invent additional events.
12. Write prompts in English.
13. Keep Russian dialogue in Russian if dialogue is included.
14. Each prompt must be understandable independently.

OUTPUT FORMAT:

MODEL: [selected model]

SCENE 1
Duration: [requested duration]
Prompt:
[Complete English prompt]

Russian dialogue:
[Dialogue from the script]

SCENE 2
Duration: [requested duration]
Prompt:
[Complete English prompt]

Russian dialogue:
[Dialogue from the script]

Continue until all scenes are covered.

At the end add:
CHARACTER CONSISTENCY REMINDER:
[Short reminder of the permanent character designs]
"""

        result = ask_groq(
            system_prompt,
            f"""
Selected Google Flow model: {data.model}

Requested scene duration: {data.duration_seconds} seconds.

Original Russian script:

{data.script}

Create separate ready-to-copy prompts
for every scene in the script.
Do not omit any scene.
""",
            max_tokens=8000
        )

        return {
            "success": True,
            "video_platform": "Google Flow",
            "model": data.model,
            "duration_seconds": data.duration_seconds,
            "generation_mode": "Manual generation in official Google Flow",
            "prompts": result
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Ошибка подготовки Flow-промптов: {str(e)}"
        )


# ==========================================
# ЗАГРУЗКА ГОТОВОГО ВИДЕО ИЗ GOOGLE FLOW
# ==========================================

@app.post("/upload-video")
def upload_video(
    video: UploadFile = File(...)
):

    try:

        filename = video.filename or "video.mp4"

        extension = Path(filename).suffix.lower()

        if extension not in [".mp4", ".webm", ".mov"]:
            raise HTTPException(
                status_code=400,
                detail="Поддерживаются MP4, WEBM и MOV"
            )

        content = video.file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Видеофайл пуст"
            )

        if len(content) > 100 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Максимальный размер видео — 100 МБ"
            )

        new_filename = (
            f"flow_{uuid.uuid4().hex}{extension}"
        )

        destination = OUTPUT_DIR / new_filename

        with open(destination, "wb") as output:
            output.write(content)

        return {
            "success": True,
            "message": "Видео из Google Flow загружено",
            "filename": new_filename,
            "video_url": f"/videos/{new_filename}"
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Ошибка загрузки видео: {str(e)}"
        )

    finally:
        video.file.close()


# ==========================================
# СПИСОК СОХРАНЁННЫХ ВИДЕО
# ==========================================

@app.get("/videos-list")
def videos_list():

    videos = []

    for file in OUTPUT_DIR.iterdir():

        if file.is_file() and file.suffix.lower() in [
            ".mp4", ".webm", ".mov"
        ]:

            videos.append({
                "filename": file.name,
                "video_url": f"/videos/{file.name}",
                "size_mb": round(
                    file.stat().st_size / (1024 * 1024),
                    2
                )
            })

    return {
        "success": True,
        "count": len(videos),
        "videos": videos
    }


# ==========================================
# СТАТУС GOOGLE FLOW
# ==========================================

@app.get("/flow-info")
def flow_info():

    return {
        "success": True,
        "platform": "Google Flow",
        "models": [
            "Veo 3.1 Lite",
            "Omni Flash 1.2"
        ],
        "integration": "Official website",
        "api_connection": False,
        "free_credits": "Managed by Google account",
        "prompt_endpoint": "/generate-flow-prompts",
        "upload_endpoint": "/upload-video",
        "note": (
            "Video generation happens in the official "
            "Google Flow interface. This application "
            "prepares prompts and accepts finished videos."
        )
    }

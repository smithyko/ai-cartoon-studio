
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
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
# ПЕРСОНАЖИ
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
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_completion_tokens=max_tokens
    )

    result = response.choices[0].message.content

    if not result:
        raise RuntimeError("Groq вернул пустой ответ")

    return result


# ==========================================
# ГЛАВНЫЙ ИНТЕРФЕЙС
# ==========================================

@app.get("/", response_class=HTMLResponse)
def home():

    return HTMLResponse(r"""
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#080808">
<title>AI Cartoon Studio</title>

<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: #080808;
    color: #f5f5f5;
    font-family: Arial, sans-serif;
}

header {
    padding: 24px 16px;
    text-align: center;
    border-bottom: 1px solid #292929;
}

.logo {
    font-size: 25px;
    font-weight: 900;
    letter-spacing: 2px;
}

.logo span {
    color: #999;
}

.subtitle {
    color: #888;
    font-size: 12px;
    margin-top: 8px;
}

.container {
    width: 100%;
    max-width: 760px;
    margin: auto;
    padding: 16px;
}

.card {
    background: #141414;
    border: 1px solid #303030;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 16px;
}

h2 {
    font-size: 17px;
    margin: 0 0 16px;
}

label {
    display: block;
    font-size: 13px;
    color: #aaa;
    margin: 14px 0 7px;
}

input, select, textarea {
    width: 100%;
    background: #080808;
    color: white;
    border: 1px solid #393939;
    border-radius: 9px;
    padding: 13px;
    font-size: 15px;
    outline: none;
}

textarea {
    min-height: 150px;
    resize: vertical;
    line-height: 1.5;
}

button {
    width: 100%;
    border: none;
    border-radius: 9px;
    padding: 14px;
    margin-top: 14px;
    font-size: 14px;
    font-weight: bold;
    cursor: pointer;
    background: #e5e5e5;
    color: #080808;
}

button.secondary {
    background: #292929;
    color: white;
    border: 1px solid #444;
}

button:disabled {
    opacity: 0.5;
    cursor: wait;
}

.status {
    font-size: 13px;
    color: #aaa;
    margin-top: 12px;
    white-space: pre-wrap;
}

.output {
    display: none;
    margin-top: 15px;
}

.output textarea {
    min-height: 250px;
}

.video-item {
    border-top: 1px solid #333;
    padding: 14px 0;
    overflow-wrap: anywhere;
}

.video-item video {
    width: 100%;
    border-radius: 8px;
    margin-top: 10px;
    background: black;
}

.small {
    color: #888;
    font-size: 12px;
}

footer {
    text-align: center;
    color: #666;
    font-size: 11px;
    padding: 25px;
}

@media (min-width: 600px) {
    .container {
        padding: 28px 20px;
    }
}
</style>
</head>

<body>

<header>
    <div class="logo">AI <span>CARTOON</span> STUDIO</div>
    <div class="subtitle">YOUR PERSONAL AI ANIMATION WORKSHOP</div>
</header>

<main class="container">

    <section class="card">
        <h2>01. Создание мультфильма</h2>

        <label for="topic">Тема мультфильма</label>
        <input id="topic"
               placeholder="Например: Как продали Эйфелеву башню">

        <label for="scenes">Количество сцен</label>
        <select id="scenes">
            <option value="3">3 сцены</option>
            <option value="5" selected>5 сцен</option>
            <option value="7">7 сцен</option>
            <option value="10">10 сцен</option>
        </select>

        <label for="characters">Персонажи</label>
        <select id="characters">
            <option>Мистер Блэк и мистер Смит</option>
            <option>Мистер Блэк</option>
            <option>Мистер Смит</option>
        </select>

        <button id="generateScript" onclick="generateScript()">
            СОЗДАТЬ СЦЕНАРИЙ
        </button>

        <div id="scriptStatus" class="status"></div>

        <div id="scriptOutput" class="output">
            <label>Готовый сценарий</label>
            <textarea id="script" placeholder="Здесь появится сценарий"></textarea>
            <button class="secondary" onclick="copyText('script')">
                КОПИРОВАТЬ СЦЕНАРИЙ
            </button>
        </div>
    </section>


    <section class="card">
        <h2>02. Подготовка Google Flow</h2>

        <label for="model">Модель видео</label>
        <select id="model">
            <option>Veo 3.1 Lite</option>
            <option>Omni Flash 1.2</option>
        </select>

        <label for="duration">Длительность одной сцены</label>
        <select id="duration">
            <option value="4">4 секунды</option>
            <option value="5">5 секунд</option>
            <option value="6">6 секунд</option>
            <option value="7">7 секунд</option>
            <option value="8" selected>8 секунд</option>
        </select>

        <button id="generatePrompts" onclick="generatePrompts()">
            ПОДГОТОВИТЬ FLOW-ПРОМПТЫ
        </button>

        <div id="promptStatus" class="status"></div>

        <div id="promptOutput" class="output">
            <label>Готовые промпты</label>
            <textarea id="prompts" placeholder="Здесь появятся промпты"></textarea>

            <button onclick="copyText('prompts')">
                КОПИРОВАТЬ ВСЕ ПРОМПТЫ
            </button>

            <button class="secondary"
                    onclick="window.open('https://labs.google/fx/tools/flow','_blank')">
                ОТКРЫТЬ GOOGLE FLOW
            </button>
        </div>
    </section>


    <section class="card">
        <h2>03. Загрузка готового видео</h2>

        <label for="videoFile">Выбери видео из Google Flow</label>
        <input type="file" id="videoFile"
               accept=".mp4,.webm,.mov,video/*">

        <button id="uploadButton" onclick="uploadVideo()">
            ЗАГРУЗИТЬ ВИДЕО
        </button>

        <div id="uploadStatus" class="status"></div>
    </section>


    <section class="card">
        <h2>04. Библиотека мультфильмов</h2>

        <button class="secondary" onclick="loadVideos()">
            ОБНОВИТЬ БИБЛИОТЕКУ
        </button>

        <div id="videoLibrary" class="status">
            Нажми «Обновить библиотеку».
        </div>
    </section>

</main>

<footer>
    AI CARTOON STUDIO · GROQ + GOOGLE FLOW
</footer>


<script>
async function apiRequest(url, options) {
    const response = await fetch(url, options);
    const data = await response.json();

    if (!response.ok) {
        let message = data.detail || "Ошибка запроса";
        if (Array.isArray(message)) {
            message = message.map(x => x.msg).join("; ");
        }
        throw new Error(message);
    }

    return data;
}


function setBusy(buttonId, busy, normalText, busyText) {
    const button = document.getElementById(buttonId);
    button.disabled = busy;
    button.textContent = busy ? busyText : normalText;
}


async function generateScript() {
    const topic = document.getElementById("topic").value.trim();
    const status = document.getElementById("scriptStatus");

    if (!topic) {
        status.textContent = "Сначала введи тему мультфильма.";
        return;
    }

    setBusy("generateScript", true, "СОЗДАТЬ СЦЕНАРИЙ", "СОЗДАЁМ СЦЕНАРИЙ...");
    status.textContent = "Groq пишет сценарий. Подожди немного.";

    try {
        const data = await apiRequest("/generate", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                topic: topic,
                characters: document.getElementById("characters").value,
                scenes: Number(document.getElementById("scenes").value)
            })
        });

        document.getElementById("script").value = data.script;
        document.getElementById("scriptOutput").style.display = "block";
        status.textContent = "Сценарий успешно создан.";
    } catch (error) {
        status.textContent = "Ошибка: " + error.message;
    } finally {
        setBusy("generateScript", false, "СОЗДАТЬ СЦЕНАРИЙ", "СОЗДАЁМ СЦЕНАРИЙ...");
    }
}


async function generatePrompts() {
    const script = document.getElementById("script").value.trim();
    const status = document.getElementById("promptStatus");

    if (!script) {
        status.textContent = "Сначала создай сценарий или вставь готовый.";
        return;
    }

    setBusy("generatePrompts", true, "ПОДГОТОВИТЬ FLOW-ПРОМПТЫ", "ГОТОВИМ ПРОМПТЫ...");
    status.textContent = "Подготавливаем промпты для Google Flow.";

    try {
        const data = await apiRequest("/generate-flow-prompts", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                script: script,
                model: document.getElementById("model").value,
                duration_seconds: Number(document.getElementById("duration").value)
            })
        });

        document.getElementById("prompts").value = data.prompts;
        document.getElementById("promptOutput").style.display = "block";
        status.textContent = "Промпты успешно подготовлены.";
    } catch (error) {
        status.textContent = "Ошибка: " + error.message;
    } finally {
        setBusy("generatePrompts", false, "ПОДГОТОВИТЬ FLOW-ПРОМПТЫ", "ГОТОВИМ ПРОМПТЫ...");
    }
}


async function copyText(elementId) {
    const field = document.getElementById(elementId);

    try {
        await navigator.clipboard.writeText(field.value);
        alert("Скопировано!");
    } catch (error) {
        field.select();
        document.execCommand("copy");
        alert("Скопировано!");
    }
}


async function uploadVideo() {
    const fileInput = document.getElementById("videoFile");
    const status = document.getElementById("uploadStatus");

    if (!fileInput.files.length) {
        status.textContent = "Сначала выбери видео.";
        return;
    }

    const file = fileInput.files[0];

    if (file.size > 100 * 1024 * 1024) {
        status.textContent = "Размер видео превышает 100 МБ.";
        return;
    }

    const formData = new FormData();
    formData.append("video", file);

    setBusy("uploadButton", true, "ЗАГРУЗИТЬ ВИДЕО", "ЗАГРУЖАЕМ...");
    status.textContent = "Загружаем видео.";

    try {
        const data = await apiRequest("/upload-video", {
            method: "POST",
            body: formData
        });

        status.textContent = "Видео загружено: " + data.filename;
        fileInput.value = "";
        await loadVideos();
    } catch (error) {
        status.textContent = "Ошибка: " + error.message;
    } finally {
        setBusy("uploadButton", false, "ЗАГРУЗИТЬ ВИДЕО", "ЗАГРУЖАЕМ...");
    }
}


async function loadVideos() {
    const library = document.getElementById("videoLibrary");
    library.textContent = "Загружаем библиотеку...";

    try {
        const data = await apiRequest("/videos-list");
        library.replaceChildren();

        if (!data.videos.length) {
            library.textContent = "Пока нет сохранённых видео.";
            return;
        }

        const count = document.createElement("p");
        count.textContent = "Всего видео: " + data.count;
        library.appendChild(count);

        data.videos.forEach(video => {
            const item = document.createElement("div");
            item.className = "video-item";

            const name = document.createElement("div");
            name.textContent = video.filename;

            const size = document.createElement("div");
            size.className = "small";
            size.textContent = video.size_mb + " МБ";

            const player = document.createElement("video");
            player.controls = true;
            player.preload = "metadata";
            player.src = video.video_url;

            const link = document.createElement("a");
            link.href = video.video_url;
            link.target = "_blank";
            link.textContent = "Открыть видео";
            link.style.color = "#ddd";
            link.style.display = "block";
            link.style.marginTop = "10px";

            item.append(name, size, player, link);
            library.appendChild(item);
        });

    } catch (error) {
        library.textContent = "Ошибка библиотеки: " + error.message;
    }
}
</script>

</body>
</html>
""")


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
5. Разделяй историю на указанное число сцен.
6. Каждая сцена содержит место действия,
описание происходящего и диалог.
7. Диалоги живые, с юмором и иронией.
8. Блэк говорит спокойно и медленно.
9. Смит говорит быстро и эмоционально.
10. Не меняй характеры персонажей.
11. В конце обязательно сделай поучительный вывод.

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
# ЗАГРУЗКА ГОТОВОГО ВИДЕО
# ==========================================

@app.post("/upload-video")
def upload_video(video: UploadFile = File(...)):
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

        new_filename = f"flow_{uuid.uuid4().hex}{extension}"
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
# БИБЛИОТЕКА ВИДЕО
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

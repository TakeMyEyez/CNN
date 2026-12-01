import io
import os
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fashion_mnist_cnn.keras"

CLASS_NAMES = [
    "Футболка / топ",
    "Брюки",
    "Свитер",
    "Платье",
    "Пальто",
    "Сандалии",
    "Рубашка",
    "Кроссовки",
    "Сумка",
    "Ботильоны",
]

app = FastAPI(title="Fashion-MNIST: классификация одежды")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
model = load_model(MODEL_PATH)


def prepare_image(img):
    gray = img.convert("L")
    gray = gray.resize((28, 28), resample=Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)

    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if np.mean(border) > 127:
        pixels = 255 - pixels

    return (pixels / 255)[None, ..., None]


def predict_image(contents):
    img = Image.open(io.BytesIO(contents))
    x = prepare_image(img)
    probabilities = model(x, training=False).numpy()[0]
    predicted = int(probabilities.argmax())
    return predicted, float(probabilities[predicted]), probabilities.tolist()


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"class_names": CLASS_NAMES, "result": None},
    )


@app.post("/predict")
async def predict_page(request: Request, file: UploadFile = File(...)):
    try:
        predicted, probability, probabilities = predict_image(await file.read())
    except Exception:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "class_names": CLASS_NAMES,
                "result": None,
                "error": "Не удалось прочитать изображение. Загрузите PNG или JPG.",
            },
            status_code=400,
        )

    result = {
        "class_name": CLASS_NAMES[predicted],
        "probability": probability,
        "best_index": predicted,
        "probabilities": list(enumerate(probabilities)),
    }
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"class_names": CLASS_NAMES, "result": result},
    )


@app.post("/api/predict")
async def predict_api(file: UploadFile = File(...)):
    try:
        predicted, probability, probabilities = predict_image(await file.read())
    except Exception:
        return JSONResponse(
            {"error": "Не удалось прочитать изображение. Загрузите PNG или JPG."},
            status_code=400,
        )

    return {
        "predicted_index": predicted,
        "predicted_class": CLASS_NAMES[predicted],
        "probability": round(probability, 6),
        "probabilities": {
            CLASS_NAMES[i]: round(p, 6) for i, p in enumerate(probabilities)
        },
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"http://127.0.0.1:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port, access_log=False)

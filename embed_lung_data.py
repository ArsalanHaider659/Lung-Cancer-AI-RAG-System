import os
import json
import uuid
import numpy as np
import tensorflow as tf
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from openai import OpenAI
from PIL import Image
import io
import tempfile
import asyncio

# ==============================
# PYDANTIC MODELS
# ==============================
class LoginRequest(BaseModel):
    username: str
    password: str

class SearchRequest(BaseModel):
    query: str

class ChatRequest(BaseModel):
    message: str

# ==============================
# CONFIGURATION
# ==============================
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "lung_cancer_collection"
MODEL_PATH = "LungCancer_Final_Model.keras"
import os

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")git add .

IMG_SIZE = (300, 300)
CLASS_NAMES = ["Adenocarcinoma", "Normal", "Squamous_Cell_Carcinoma"]
CONFIDENCE_THRESHOLD = 0.5

# ==============================
# GLOBAL VARIABLES
# ==============================
embedding_model = None
qdrant_client = None
llm_client = None
cnn_model = None

# ==============================
# LIFESPAN (replaces on_event)
# ==============================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedding_model, qdrant_client, llm_client, cnn_model
    print("🚀 Loading System...")

    # Load Embedding Model in thread (fixes async issue)
    try:
        loop = asyncio.get_event_loop()
        embedding_model = await loop.run_in_executor(
            None, lambda: SentenceTransformer(EMBEDDING_MODEL_NAME)
        )
        print("✅ Embedding Model Loaded")
    except Exception as e:
        print(f"❌ Embedding Model Error: {e}")

    # Load Qdrant
    try:
        qdrant_client = QdrantClient(path=QDRANT_PATH)
        print("✅ Qdrant Loaded")
    except Exception as e:
        print(f"❌ Qdrant Error: {e}")

    # Load LLM Client
    try:
        llm_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY
        )
        print("✅ LLM Client Ready")
    except Exception as e:
        print(f"❌ LLM Client Error: {e}")

    # Load CNN Model
    if os.path.exists(MODEL_PATH):
        try:
            cnn_model = tf.keras.models.load_model(MODEL_PATH)
            print(f"✅ CNN Model Loaded | Input: {cnn_model.input_shape} | Output: {cnn_model.output_shape}")
        except Exception as e:
            print(f"❌ CNN Model Error: {e}")
            cnn_model = None
    else:
        print(f"❌ Model file not found: {MODEL_PATH}")

    yield  # App runs here

# ==============================
# APP SETUP
# ==============================
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ==============================
# HELPER: Validate Histopathology Image
# ==============================
def validate_histopathology(contents: bytes) -> tuple[bool, str]:
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        width, height = img.size

        if width < 50 or height < 50:
            return False, "Image too small. Please upload a proper histopathology scan."

        aspect_ratio = max(width, height) / min(width, height)
        if aspect_ratio > 4.0:
            return False, "Invalid image shape. Histopathology scans should be roughly square."

        img_array = np.array(img, dtype=np.float32)
        r = img_array[:, :, 0]
        g = img_array[:, :, 1]
        b = img_array[:, :, 2]

        r_mean = float(np.mean(r))
        g_mean = float(np.mean(g))
        b_mean = float(np.mean(b))

        # Reject blank/solid images
        if np.std(img_array) < 8:
            return False, "Image appears blank. Please upload a real histopathology scan."

        # Reject grayscale (documents, screenshots)
        if abs(r_mean - g_mean) < 8 and abs(r_mean - b_mean) < 8 and abs(g_mean - b_mean) < 8:
            return False, "Image appears grayscale. H&E histopathology images must have pink/purple colors."

        # Reject dark images (CT, MRI, X-ray)
        brightness = (r_mean + g_mean + b_mean) / 3
        if brightness < 40:
            return False, "Image too dark. CT scans, X-rays and MRI are not accepted. Please upload an H&E stained tissue image."

        # Reject too bright/white (documents, screenshots)
        if brightness > 240:
            return False, "Image too bright. Please upload a proper H&E stained histopathology image."

        # Reject low red channel (H&E images have high red)
        if r_mean < 100:
            return False, "Image does not match H&E staining. Please upload a lung histopathology image."

        # Check pink/purple pixel ratio (H&E specific)
        pink_mask = (r > 150) & (r > g + 15) & (r > b - 30)
        purple_mask = (b > 100) & (r > 100) & (g < r) & (g < b)
        he_ratio = (np.sum(pink_mask) + np.sum(purple_mask)) / (width * height)

        if he_ratio < 0.15:
            return False, "Image does not appear to be an H&E stained histopathology scan. Please upload a proper lung tissue image."

        return True, ""

    except Exception as e:
        return False, f"Invalid image file: {str(e)}"

# ==============================
# API ENDPOINTS
# ==============================

@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    """Predict Lung Cancer type from uploaded histopathology image"""
    if cnn_model is None:
        raise HTTPException(status_code=503, detail="CNN Model not loaded.")

    # Validate file type
    allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/tiff", "image/bmp"]
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Invalid file type. Only JPEG, PNG, TIFF accepted.")

    try:
        contents = await file.read()

        # Validate histopathology image
        is_valid, error_msg = validate_histopathology(contents)
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"⚠️ {error_msg}")

        # Save to temp file - exact same loading as training
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        img = load_img(tmp_path, target_size=(300, 300))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        os.unlink(tmp_path)

        predictions = cnn_model.predict(img_array, verbose=0)
        class_idx = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))

        if confidence < CONFIDENCE_THRESHOLD:
            raise HTTPException(
                status_code=400,
                detail=f"⚠️ Image does not appear to be a lung histopathology scan. Confidence too low ({confidence*100:.1f}%)."
            )

        return {
            "prediction": CLASS_NAMES[class_idx],
            "confidence": f"{confidence * 100:.2f}%",
            "all_scores": {
                CLASS_NAMES[i]: f"{float(predictions[0][i]) * 100:.2f}%"
                for i in range(len(CLASS_NAMES))
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/api/login")
async def login(request: LoginRequest):
    if request.username == "user" and request.password == "password":
        token = str(uuid.uuid4())
        return {"success": True, "token": token, "message": "Login successful"}
    raise HTTPException(status_code=401, detail="Invalid credentials")


@app.post("/api/search")
async def search_rag(request: SearchRequest):
    if embedding_model is None or qdrant_client is None:
        raise HTTPException(status_code=503, detail="RAG system not loaded.")
    try:
        query_embedding = embedding_model.encode(request.query).tolist()
        results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            with_payload=["content"],
            limit=5,
        )
        documents = []
        for result in results.points:
            payload = result.payload or {}
            documents.append({
                "content": payload.get("content", ""),
                "score": round(float(result.score), 4) if hasattr(result, "score") else None,
            })
        return {"documents": documents}
    except Exception as e:
        return {"documents": [], "error": str(e)}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    if embedding_model is None or qdrant_client is None:
        raise HTTPException(status_code=503, detail="RAG system not loaded.")
    try:
        query_embedding = embedding_model.encode(request.message).tolist()
        search_results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            with_payload=["content"],
            limit=3,
        )
        context = "\n".join([
            (result.payload or {}).get("content", "")
            for result in search_results.points
        ])

        system_prompt = (
            "You are a helpful medical AI assistant specializing in lung cancer. "
            "Use the provided context to answer questions accurately and clearly. "
            "If the context does not contain enough information, say so honestly."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {request.message}"

        response = llm_client.chat.completions.create(
            model="meta-llama/llama-3-8b-instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        return {"response": response.choices[0].message.content}
    except Exception as e:
        return {"response": f"Error: {str(e)}", "error": str(e)}


# ==============================
# FRONTEND
# ==============================
@app.get("/", response_class=HTMLResponse)
async def root():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>🫁 Lung Cancer AI Portal</title>
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body { font-family: 'Segoe UI', sans-serif; display: flex; height: 100vh; background: #f0f4f8; }
            #sidebar {
                width: 320px; background: #1a2940; color: white;
                padding: 24px; display: flex; flex-direction: column; gap: 16px;
                overflow-y: auto;
            }
            #sidebar h2 { font-size: 1.4rem; display: flex; align-items: center; gap: 8px; }
            .upload-box {
                background: #243447; border-radius: 10px; padding: 16px;
                display: flex; flex-direction: column; gap: 10px;
            }
            .upload-box h4 { font-size: 0.95rem; color: #a0b4c8; }
            .upload-hint { font-size: 0.75rem; color: #6b8499; font-style: italic; }
            #imageInput { font-size: 0.85rem; color: #ccc; }
            .btn {
                background: #27ae60; color: white; border: none;
                padding: 10px 16px; border-radius: 6px; cursor: pointer;
                font-size: 0.9rem; transition: background 0.2s;
            }
            .btn:hover { background: #219a52; }
            .prediction-card {
                background: #243447; border-radius: 10px; padding: 16px;
                border-left: 4px solid #e74c3c; font-size: 0.9rem; color: #eee;
                line-height: 1.8;
            }
            .prediction-card.normal { border-left-color: #27ae60; }
            .prediction-card .label { color: #a0b4c8; font-size: 0.8rem; }
            .prediction-card .value { font-weight: bold; color: #fff; font-size: 1rem; }
            .score-bar { margin-top: 8px; }
            .score-item { display: flex; justify-content: space-between; font-size: 0.8rem; margin: 4px 0; color: #ccc; }
            #main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
            #chat-header {
                background: white; padding: 16px 24px;
                border-bottom: 1px solid #ddd; font-weight: bold;
                color: #1a2940; font-size: 1rem;
            }
            #chat-box {
                flex: 1; padding: 20px; overflow-y: auto;
                display: flex; flex-direction: column; gap: 12px;
            }
            .msg {
                padding: 12px 16px; border-radius: 10px;
                max-width: 75%; font-size: 0.92rem; line-height: 1.5;
            }
            .user { background: #2980b9; color: white; align-self: flex-end; border-radius: 10px 10px 0 10px; }
            .ai { background: white; border: 1px solid #ddd; align-self: flex-start; color: #333; border-radius: 10px 10px 10px 0; }
            .ai.error { border-left: 3px solid #e74c3c; color: #c0392b; background: #fff5f5; }
            #input-area {
                padding: 16px 20px; background: white;
                border-top: 1px solid #ddd; display: flex; gap: 10px;
            }
            #query {
                flex: 1; padding: 12px; border-radius: 8px;
                border: 1px solid #ccc; font-size: 0.9rem; outline: none;
            }
            #query:focus { border-color: #2980b9; }
            .loading { opacity: 0.6; font-style: italic; }
        </style>
    </head>
    <body>
        <div id="sidebar">
            <h2><i class="fas fa-lungs"></i> LungAI Portal</h2>
            <div class="upload-box">
                <h4><i class="fas fa-microscope"></i> Upload Histopathology Scan</h4>
                <p class="upload-hint">⚠️ Only H&E stained lung tissue images accepted (JPEG, PNG, TIFF)</p>
                <input type="file" id="imageInput" accept=".jpg,.jpeg,.png,.tiff,.bmp">
                <button class="btn" onclick="uploadImage()">
                    <i class="fas fa-search"></i> Analyze Scan
                </button>
            </div>
            <div id="predictionResult"></div>
        </div>

        <div id="main">
            <div id="chat-header">
                <i class="fas fa-robot"></i> RAG Medical Assistant
            </div>
            <div id="chat-box">
                <div class="msg ai">
                    Welcome to LungAI Portal!<br><br>
                    📌 <b>How to use:</b><br>
                    1. Upload an <b>H&E stained lung histopathology image</b><br>
                    2. Click <b>Analyze Scan</b> to get diagnosis<br>
                    3. Ask questions about the condition below<br><br>
                    ⚠️ Only lung histopathology images are accepted.
                </div>
            </div>
            <div id="input-area">
                <input type="text" id="query" placeholder="Ask about lung cancer symptoms, treatments...">
                <button class="btn" onclick="sendQuery()">
                    <i class="fas fa-paper-plane"></i> Send
                </button>
            </div>
        </div>

        <script>
            async function uploadImage() {
                const fileInput = document.getElementById('imageInput');
                if (!fileInput.files[0]) {
                    alert("Please select a histopathology image first.");
                    return;
                }
                const file = fileInput.files[0];
                const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/tiff', 'image/bmp'];
                if (!allowedTypes.includes(file.type)) {
                    addMsg("⚠️ Invalid file type. Please upload a JPEG, PNG, or TIFF image.", "ai error");
                    return;
                }
                addMsg("🔬 Analyzing histopathology scan...", "user");
                const formData = new FormData();
                formData.append('file', file);
                try {
                    const res = await fetch('/api/predict', { method: 'POST', body: formData });
                    const data = await res.json();
                    if (!res.ok) {
                        addMsg(data.detail || data.error || "Unknown error", "ai error");
                        document.getElementById('predictionResult').innerHTML = '';
                        return;
                    }
                    const isNormal = data.prediction === 'Normal';
                    const cardClass = isNormal ? 'prediction-card normal' : 'prediction-card';
                    let scoresHtml = '<div class="score-bar">';
                    if (data.all_scores) {
                        for (const [name, score] of Object.entries(data.all_scores)) {
                            scoresHtml += `<div class="score-item"><span>${name}</span><span>${score}</span></div>`;
                        }
                    }
                    scoresHtml += '</div>';
                    document.getElementById('predictionResult').innerHTML = `
                        <div class="${cardClass}">
                            <div class="label">Diagnosis Result</div>
                            <div class="value">${data.prediction}</div>
                            <div class="label" style="margin-top:6px">Confidence</div>
                            <div class="value">${data.confidence}</div>
                            ${scoresHtml}
                        </div>
                    `;
                    const icon = isNormal ? '✅' : '🔬';
                    addMsg(`${icon} <b>Analysis Complete</b><br>Diagnosis: <b>${data.prediction}</b><br>Confidence: <b>${data.confidence}</b><br><br>You can now ask questions about this condition below.`, "ai");
                } catch (err) {
                    addMsg("Network error: " + err.message, "ai error");
                }
            }

            async function sendQuery() {
                const queryInput = document.getElementById('query');
                const message = queryInput.value.trim();
                if (!message) return;
                addMsg(message, "user");
                queryInput.value = "";
                const loadingEl = addMsg("💭 Thinking...", "ai loading");
                try {
                    const res = await fetch('/api/chat', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ message })
                    });
                    const data = await res.json();
                    loadingEl.remove();
                    if (!res.ok) {
                        addMsg("Chat error: " + (data.detail || data.error || JSON.stringify(data)), "ai error");
                    addMsg(data.response, "ai");
                } catch (err) {
                    loadingEl.remove();
                    addMsg("Network error: " + err.message, "ai error");
                }
            }

            function addMsg(txt, cls) {
                const d = document.createElement('div');
                d.className = 'msg ' + cls;
                d.innerHTML = txt;
                const box = document.getElementById('chat-box');
                box.appendChild(d);
                box.scrollTop = box.scrollHeight;
                return d;
            }

            document.getElementById('query').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') sendQuery();
            });
        </script>
    </body>
    </html>
    """
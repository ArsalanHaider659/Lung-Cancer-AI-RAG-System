# -*- coding: utf-8 -*-
import os
import uuid
import json
import hashlib
import numpy as np
import tensorflow as tf
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from PIL import Image
import io
import tempfile
import asyncio
from datetime import datetime

# --- Local LLM ---
import torch
from transformers import pipeline

# ==============================
# PYDANTIC MODELS
# ==============================
class LoginRequest(BaseModel):
    username: str
    password: str

class ChatRequest(BaseModel):
    message: str

class AddUserRequest(BaseModel):
    username: str
    password: str
    role: str

class DeleteUserRequest(BaseModel):
    username: str

# ==============================
# CONFIGURATION
# ==============================
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
QDRANT_PATH          = "./qdrant_db"
COLLECTION_NAME      = "lung_cancer_collection"
MODEL_PATH           = "model/LungCancer_Final_Model.keras"
USERS_FILE           = "users.json"

# Local LLM (TinyLlama is lightweight and runs fully offline)
LOCAL_LLM_MODEL      = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

IMG_SIZE             = (300, 300)
CLASS_NAMES          = ["Adenocarcinoma", "Normal", "Squamous_Cell_Carcinoma"]
CONFIDENCE_THRESHOLD = 0.5

# ==============================
# PERSISTENT USER STORAGE
# ==============================
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def load_users() -> dict:
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r") as f:
                data = json.load(f)
                print(f"✅ Loaded {len(data)} users from {USERS_FILE}")
                return data
        except Exception as e:
            print(f"⚠️ Error loading users file: {e}")

    default_users = {
        "admin":  {"password": hash_password("admin123"),  "role": "admin"},
        "doctor": {"password": hash_password("doctor123"), "role": "doctor"},
        "user":   {"password": hash_password("password"),  "role": "user"},
    }
    save_users(default_users)
    print("✅ Created default users.json")
    return default_users

def save_users(users: dict):
    try:
        with open(USERS_FILE, "w") as f:
            json.dump(users, f, indent=2)
    except Exception as e:
        print(f"❌ Error saving users: {e}")

USERS        = load_users()
scan_history = []

# ==============================
# GLOBAL VARIABLES
# ==============================
embedding_model  = None
qdrant_client    = None
local_llm_pipe   = None   # Replaces llm_client (OpenAI/OpenRouter)
cnn_model        = None
system_status    = {
    "embedding_model": False,
    "qdrant":          False,
    "llm":             False,
    "cnn_model":       False,
    "start_time":      None
}

# ==============================
# LIFESPAN
# ==============================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedding_model, qdrant_client, local_llm_pipe, cnn_model, system_status
    print("🚀 Loading System...")
    system_status["start_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Embedding Model
    try:
        loop = asyncio.get_event_loop()
        embedding_model = await loop.run_in_executor(
            None, lambda: SentenceTransformer(EMBEDDING_MODEL_NAME)
        )
        system_status["embedding_model"] = True
        print("✅ Embedding Model Loaded")
    except Exception as e:
        print(f"❌ Embedding Model Error: {e}")

    # 2. Qdrant
    try:
        qdrant_client = QdrantClient(path=QDRANT_PATH)
        system_status["qdrant"] = True
        print("✅ Qdrant Loaded")
    except Exception as e:
        print(f"❌ Qdrant Error: {e}")

    # 3. Local LLM (TinyLlama — no API key, runs fully offline)
    try:
        print(f"🤖 Loading Local LLM: {LOCAL_LLM_MODEL} ...")
        local_llm_pipe = pipeline(
            "text-generation",
            model=LOCAL_LLM_MODEL,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        system_status["llm"] = True
        print("✅ Local LLM Ready")
    except Exception as e:
        print(f"❌ Local LLM Error: {e}")

    # 4. CNN Model
    if os.path.exists(MODEL_PATH):
        try:
            cnn_model = tf.keras.models.load_model(MODEL_PATH)
            system_status["cnn_model"] = True
            print(f"✅ CNN Model Loaded | Input: {cnn_model.input_shape} | Output: {cnn_model.output_shape}")
        except Exception as e:
            print(f"❌ CNN Model Error: {e}")
    else:
        print(f"❌ Model file not found: {MODEL_PATH}")

    yield

# ==============================
# APP SETUP
# ==============================
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==============================
# HELPER: Validate Histopathology
# ==============================
def validate_histopathology(contents: bytes) -> tuple[bool, str]:
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        width, height = img.size
        if width < 50 or height < 50:
            return False, "Image too small."
        if max(width, height) / min(width, height) > 4.0:
            return False, "Invalid image shape. Should be roughly square."
        img_array = np.array(img, dtype=np.float32)
        r, g, b   = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
        r_mean    = float(np.mean(r))
        g_mean    = float(np.mean(g))
        b_mean    = float(np.mean(b))
        if np.std(img_array) < 8:
            return False, "Image appears blank."
        if abs(r_mean-g_mean) < 8 and abs(r_mean-b_mean) < 8 and abs(g_mean-b_mean) < 8:
            return False, "Image appears grayscale. H&E images must have pink/purple colors."
        brightness = (r_mean + g_mean + b_mean) / 3
        if brightness < 40:
            return False, "Image too dark. CT/MRI/X-ray not accepted."
        if brightness > 240:
            return False, "Image too bright. Please upload H&E stained tissue image."
        if r_mean < 100:
            return False, "Does not match H&E staining pattern."
        pink_mask   = (r > 150) & (r > g + 15) & (r > b - 30)
        purple_mask = (b > 100) & (r > 100) & (g < r) & (g < b)
        he_ratio    = (np.sum(pink_mask) + np.sum(purple_mask)) / (width * height)
        if he_ratio < 0.15:
            return False, "Not an H&E stained histopathology scan."
        return True, ""
    except Exception as e:
        return False, f"Invalid image: {str(e)}"

# ==============================
# API ENDPOINTS
# ==============================

@app.post("/api/login")
async def login(request: LoginRequest):
    username = request.username.strip()
    password = request.password.strip()
    print(f"🔐 Login attempt: '{username}'")
    hashed = hash_password(password)
    if username in USERS and USERS[username]["password"] == hashed:
        token = str(uuid.uuid4())
        role  = USERS[username]["role"]
        print(f"✅ Login success: {username} ({role})")
        return {"success": True, "token": token, "username": username, "role": role}
    print(f"❌ Login failed for: '{username}'")
    raise HTTPException(status_code=401, detail="Invalid username or password")


@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    if cnn_model is None:
        raise HTTPException(status_code=503, detail="CNN Model not loaded.")
    allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/tiff", "image/bmp"]
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Invalid file type.")
    try:
        contents = await file.read()
        is_valid, error_msg = validate_histopathology(contents)
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"⚠️ {error_msg}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        from tensorflow.keras.preprocessing.image import load_img, img_to_array
        img       = load_img(tmp_path, target_size=(300, 300))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        os.unlink(tmp_path)

        predictions = cnn_model.predict(img_array, verbose=0)
        class_idx   = int(np.argmax(predictions[0]))
        confidence  = float(np.max(predictions[0]))

        if confidence < CONFIDENCE_THRESHOLD:
            raise HTTPException(
                status_code=400,
                detail=f"⚠️ Confidence too low ({confidence*100:.1f}%). Not a lung histopathology scan."
            )

        result = {
            "prediction": CLASS_NAMES[class_idx],
            "confidence": f"{confidence * 100:.2f}%",
            "all_scores": {CLASS_NAMES[i]: f"{float(predictions[0][i]) * 100:.2f}%" for i in range(len(CLASS_NAMES))},
            "filename":   file.filename,
            "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        scan_history.append(result)
        if len(scan_history) > 100:
            scan_history.pop(0)
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/api/history")
async def get_history():
    return {"history": list(reversed(scan_history))}


@app.delete("/api/history/clear")
async def clear_history():
    scan_history.clear()
    return {"success": True}


@app.get("/api/system-status")
async def get_system_status():
    return {
        "status":            system_status,
        "total_scans":       len(scan_history),
        "users_count":       len(USERS),
        "qdrant_collection": COLLECTION_NAME
    }


@app.get("/api/users")
async def get_users():
    return {"users": [{"username": u, "role": USERS[u]["role"]} for u in USERS]}


@app.post("/api/users/add")
async def add_user(request: AddUserRequest):
    if request.username in USERS:
        raise HTTPException(status_code=400, detail="User already exists.")
    if request.role not in ["admin", "doctor", "user"]:
        raise HTTPException(status_code=400, detail="Invalid role.")
    if len(request.username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters.")
    if len(request.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    USERS[request.username] = {"password": hash_password(request.password), "role": request.role}
    save_users(USERS)
    return {"success": True, "message": f"User '{request.username}' added successfully."}


@app.post("/api/users/delete")
async def delete_user(request: DeleteUserRequest):
    if request.username not in USERS:
        raise HTTPException(status_code=404, detail="User not found.")
    if request.username == "admin":
        raise HTTPException(status_code=400, detail="Cannot delete admin.")
    del USERS[request.username]
    save_users(USERS)
    return {"success": True, "message": f"User '{request.username}' deleted."}


# ==============================
# CHAT  —  LOCAL LLM (replaces OpenAI/OpenRouter)
# ==============================
@app.post("/api/chat")
async def chat(request: ChatRequest):
    if embedding_model is None or qdrant_client is None:
        raise HTTPException(status_code=503, detail="RAG system not loaded.")
    if local_llm_pipe is None:
        return {"response": "Local AI is still loading. Please wait a moment and try again."}
    try:
        # 1. RAG: embed the query and retrieve relevant context
        query_embedding = embedding_model.encode(request.message).tolist()
        search_results  = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            with_payload=["content"],
            limit=3,
        )
        points  = search_results.points if hasattr(search_results, "points") else search_results
        context = "\n".join([(p.payload or {}).get("content", "") for p in points])

        # 2. Build TinyLlama chat prompt
        prompt = (
            f"<|system|>\n"
            f"You are a helpful medical AI assistant specializing in lung cancer. "
            f"Use the provided context to answer questions accurately and clearly.\n"
            f"Context:\n{context}</s>\n"
            f"<|user|>\n{request.message}</s>\n"
            f"<|assistant|>\n"
        )

        # 3. Generate response locally
        outputs  = local_llm_pipe(
            prompt,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            repetition_penalty=1.1
        )
        full_text = outputs[0]["generated_text"]
        # Extract only the assistant's reply
        response  = full_text.split("<|assistant|>\n")[-1].strip()

        return {"response": response}

    except Exception as e:
        return {"response": f"Local AI Error: {str(e)}", "error": str(e)}


# ==============================
# FRONTEND  (original professional UI — unchanged)
# ==============================
@app.get("/")
async def root():
    from fastapi.responses import Response
    html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title> Lung Cancer AI Portal</title>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; }

        /* ===== LOGIN PAGE ===== */
        #loginPage {
            display: flex; align-items: center; justify-content: center;
            min-height: 100vh;
            background: linear-gradient(135deg, #1a2940 0%, #2c4a6e 100%);
        }
        .login-card, .signup-card {
            background: white; border-radius: 16px; padding: 40px;
            width: 420px; box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            display: flex; flex-direction: column; gap: 18px;
        }
        .signup-card { display: none; }
        .login-logo { text-align: center; }
        .login-logo i  { font-size: 3rem; color: #1a2940; }
        .login-logo h1 { font-size: 1.5rem; color: #1a2940; margin-top: 8px; }
        .login-logo p  { color: #888; font-size: 0.88rem; margin-top: 4px; }
        .input-group { display: flex; flex-direction: column; gap: 6px; }
        .input-group label { font-size: 0.85rem; color: #555; font-weight: 600; }
        .input-field {
            padding: 11px 14px; border: 1.5px solid #ddd; border-radius: 8px;
            font-size: 0.93rem; outline: none; transition: border 0.2s; width: 100%;
        }
        .input-field:focus { border-color: #2980b9; }
        .role-select {
            padding: 11px 14px; border: 1.5px solid #ddd; border-radius: 8px;
            font-size: 0.93rem; outline: none; background: white; cursor: pointer; width: 100%;
        }
        .role-select:focus { border-color: #2980b9; }
        .login-btn {
            background: #1a2940; color: white; border: none;
            padding: 13px; border-radius: 8px; font-size: 1rem;
            cursor: pointer; font-weight: 600; transition: background 0.2s; width: 100%;
        }
        .login-btn:hover { background: #2c4a6e; }
        .login-btn:disabled { background: #888; cursor: not-allowed; }
        .error-box {
            background: #fff5f5; border: 1px solid #e74c3c;
            color: #c0392b; padding: 10px 14px; border-radius: 8px;
            font-size: 0.85rem; display: none;
        }
        .success-box {
            background: #f0fff4; border: 1px solid #27ae60;
            color: #1e8449; padding: 10px 14px; border-radius: 8px;
            font-size: 0.85rem; display: none;
        }
        .divider { display: flex; align-items: center; gap: 10px; color: #bbb; font-size: 0.8rem; }
        .divider::before, .divider::after { content:''; flex:1; height:1px; background:#e0e0e0; }
        .toggle-link { text-align: center; font-size: 0.88rem; color: #666; }
        .toggle-link a { color: #2980b9; font-weight: 600; cursor: pointer; }
        .toggle-link a:hover { text-decoration: underline; }
        .login-footer { text-align: center; color: #bbb; font-size: 0.78rem; }
        .hint { font-size: 0.78rem; color: #aaa; text-align: center; }

        /* ===== MAIN APP ===== */
        #mainApp { display: none; height: 100vh; flex-direction: column; overflow: hidden; }
        #topbar { color: white; padding: 12px 24px; display: flex; align-items: center; justify-content: space-between; flex-shrink: 0; }
        #topbar.role-admin  { background: #922b21; }
        #topbar.role-doctor { background: #1a5276; }
        #topbar.role-user   { background: #1e8449; }
        .topbar-logo { display: flex; align-items: center; gap: 10px; font-size: 1.1rem; font-weight: bold; }
        .topbar-right { display: flex; align-items: center; gap: 16px; }
        .role-badge { padding: 4px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: bold; text-transform: uppercase; }
        .badge-admin  { background: #f1948a; color: #7b241c; }
        .badge-doctor { background: #7fb3d3; color: #1a5276; }
        .badge-user   { background: #82e0aa; color: #1e8449; }
        .logout-btn {
            background: rgba(255,255,255,0.2); color: white; border: 1px solid rgba(255,255,255,0.4);
            padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 0.85rem;
        }
        .logout-btn:hover { background: rgba(255,255,255,0.3); }
        #navTabs { background: white; border-bottom: 2px solid #e0e0e0; display: flex; padding: 0 24px; flex-shrink: 0; }
        .nav-tab { padding: 12px 20px; cursor: pointer; font-size: 0.9rem; border-bottom: 3px solid transparent; color: #666; }
        .nav-tab:hover { color: #1a2940; }
        .nav-tab.active { color: #1a2940; border-bottom-color: #1a2940; font-weight: 600; }
        .nav-tab i { margin-right: 6px; }
        #pagesContainer { flex: 1; overflow: hidden; display: flex; flex-direction: column; }
        .page { display: none; flex: 1; overflow: hidden; }
        .page.active { display: flex; }
        #scanPage { flex-direction: row; }
        #sidebar { width: 300px; background: #1a2940; color: white; padding: 20px; display: flex; flex-direction: column; gap: 16px; overflow-y: auto; flex-shrink: 0; }
        .upload-box { background: #243447; border-radius: 10px; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
        .upload-box h4 { font-size: 0.95rem; color: #a0b4c8; }
        .upload-hint { font-size: 0.75rem; color: #6b8499; font-style: italic; }
        .prediction-card { background: #243447; border-radius: 10px; padding: 16px; border-left: 4px solid #e74c3c; font-size: 0.9rem; color: #eee; line-height: 1.8; }
        .prediction-card.normal { border-left-color: #27ae60; }
        .pred-label { color: #a0b4c8; font-size: 0.8rem; }
        .pred-value { font-weight: bold; color: #fff; font-size: 1rem; }
        .score-item { display: flex; justify-content: space-between; font-size: 0.8rem; margin: 4px 0; color: #ccc; }
        #chatArea { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
        #chat-header { background: white; padding: 14px 20px; border-bottom: 1px solid #ddd; font-weight: bold; color: #1a2940; flex-shrink: 0; }
        #chat-box { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; background: #f0f4f8; }
        .msg { padding: 12px 16px; border-radius: 10px; max-width: 75%; font-size: 0.92rem; line-height: 1.5; }
        .user { background: #2980b9; color: white; align-self: flex-end; border-radius: 10px 10px 0 10px; }
        .ai { background: white; border: 1px solid #ddd; align-self: flex-start; color: #333; border-radius: 10px 10px 10px 0; }
        .ai.error { border-left: 3px solid #e74c3c; color: #c0392b; background: #fff5f5; }
        #input-area { padding: 14px 18px; background: white; border-top: 1px solid #ddd; display: flex; gap: 10px; flex-shrink: 0; }
        #query { flex: 1; padding: 11px; border-radius: 8px; border: 1px solid #ccc; font-size: 0.9rem; outline: none; }
        #query:focus { border-color: #2980b9; }
        .btn { background: #27ae60; color: white; border: none; padding: 10px 16px; border-radius: 6px; cursor: pointer; font-size: 0.9rem; }
        .btn:hover { background: #219a52; }
        .btn-danger { background: #e74c3c; } .btn-danger:hover { background: #c0392b; }
        .btn-primary { background: #2980b9; } .btn-primary:hover { background: #2471a3; }
        #historyPage { flex-direction: column; overflow-y: auto; padding: 24px; gap: 16px; background: #f0f4f8; }
        .history-header { display: flex; justify-content: space-between; align-items: center; }
        .history-header h2 { color: #1a2940; }
        .history-table { background: white; border-radius: 12px; overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .history-table table { width: 100%; border-collapse: collapse; }
        .history-table th { background: #1a2940; color: white; padding: 12px 16px; text-align: left; font-size: 0.85rem; }
        .history-table td { padding: 12px 16px; border-bottom: 1px solid #f0f0f0; font-size: 0.9rem; }
        .history-table tr:hover td { background: #f8f9fa; }
        .badge { padding: 3px 10px; border-radius: 20px; font-size: 0.78rem; font-weight: bold; }
        .badge-cancer { background: #fde8e8; color: #c0392b; }
        .badge-normal { background: #e8f8ee; color: #1e8449; }
        #adminPage { flex-direction: column; overflow-y: auto; padding: 24px; gap: 20px; background: #f0f4f8; }
        .admin-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
        .admin-card { background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .admin-card h3 { color: #1a2940; margin-bottom: 16px; font-size: 1rem; }
        .status-item { display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-bottom: 1px solid #f0f0f0; font-size: 0.9rem; }
        .status-ok { color: #27ae60; font-weight: bold; } .status-err { color: #e74c3c; font-weight: bold; }
        .user-row { display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-bottom: 1px solid #f0f0f0; }
        .add-user-form { display: flex; flex-direction: column; gap: 10px; margin-top: 12px; }
        .add-user-form input, .add-user-form select { padding: 10px; border: 1px solid #ddd; border-radius: 6px; font-size: 0.9rem; outline: none; }
        .stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
        .stat-card { background: white; border-radius: 12px; padding: 20px; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
        .stat-number { font-size: 2rem; font-weight: bold; color: #1a2940; }
        .stat-label { font-size: 0.85rem; color: #888; margin-top: 4px; }
    </style>
</head>
<body>

<!-- ===== LOGIN PAGE ===== -->
<div id="loginPage">

    <!-- Login Card -->
    <div class="login-card" id="loginCard">
        <div class="login-logo">
            <i class="fas fa-lungs"></i>
            <h1>LungAI Portal</h1>
            <p>AI-Powered Lung Cancer Detection System</p>
        </div>
        <div class="input-group">
            <label><i class="fas fa-user-tag"></i> Quick Login As</label>
            <select id="roleSelect" class="role-select" onchange="autoFill()">
                <option value="">-- Select a role to auto-fill --</option>
                <option value="admin">[Admin] Admin</option>
                <option value="doctor">[Doctor] Doctor</option>
                <option value="user">[User] User</option>
            </select>
        </div>
        <p class="hint">Selecting a role auto-fills credentials below</p>
        <div class="divider">or enter manually</div>
        <div class="input-group">
            <label>Username</label>
            <input type="text" id="loginUsername" class="input-field" placeholder="Enter username" autocomplete="username" />
        </div>
        <div class="input-group">
            <label>Password</label>
            <input type="password" id="loginPassword" class="input-field" placeholder="Enter password" autocomplete="current-password" />
        </div>
        <div id="loginError" class="error-box"></div>
        <button class="login-btn" id="loginBtn" onclick="doLogin()">
            <i class="fas fa-sign-in-alt"></i> Login
        </button>
        <div class="toggle-link">Don't have an account? <a onclick="showSignup()">Sign Up</a></div>
        <div class="login-footer"> Authorized Medical Personnel Only</div>
    </div>

    <!-- Signup Card -->
    <div class="signup-card" id="signupCard">
        <div class="login-logo">
            <i class="fas fa-user-plus" style="font-size:2.5rem;color:#1a2940"></i>
            <h1>Create Account</h1>
            <p>Register to access LungAI Portal</p>
        </div>
        <div class="input-group">
            <label>Username</label>
            <input type="text" id="signupUsername" class="input-field" placeholder="Min 3 characters" autocomplete="off" />
        </div>
        <div class="input-group">
            <label>Password</label>
            <input type="password" id="signupPassword" class="input-field" placeholder="Min 6 characters" autocomplete="new-password" />
        </div>
        <div class="input-group">
            <label>Confirm Password</label>
            <input type="password" id="signupConfirm" class="input-field" placeholder="Repeat password" autocomplete="new-password" />
        </div>
        <div class="input-group">
            <label>Role</label>
            <select id="signupRole" class="role-select">
                <option value="user">[User] User</option>
                <option value="doctor">[Doctor] Doctor</option>
                <option value="admin">[Admin] Admin</option>
            </select>
        </div>
        <div id="signupError" class="error-box"></div>
        <div id="signupSuccess" class="success-box"></div>
        <button class="login-btn" onclick="doSignup()">
            <i class="fas fa-user-plus"></i> Create Account
        </button>
        <div class="toggle-link">Already have an account? <a onclick="showLogin()">Login</a></div>
    </div>

</div>

<!-- ===== MAIN APP ===== -->
<div id="mainApp">
    <div id="topbar">
        <div class="topbar-logo"><i class="fas fa-lungs"></i> LungAI Portal</div>
        <div class="topbar-right">
            <span class="role-badge" id="roleBadge"></span>
            <span style="font-size:0.9rem"><i class="fas fa-user-md"></i> <span id="loggedUser"></span></span>
            <button class="logout-btn" onclick="doLogout()"><i class="fas fa-sign-out-alt"></i> Logout</button>
        </div>
    </div>
    <div id="navTabs">
        <div class="nav-tab active" onclick="showPage('scan')" id="tab-scan"><i class="fas fa-microscope"></i> Scan Analysis</div>
        <div class="nav-tab" onclick="showPage('history')" id="tab-history" style="display:none"><i class="fas fa-history"></i> Scan History</div>
        <div class="nav-tab" onclick="showPage('admin')" id="tab-admin" style="display:none"><i class="fas fa-cogs"></i> Admin Panel</div>
    </div>
    <div id="pagesContainer">

        <!-- SCAN PAGE -->
        <div class="page active" id="scanPage">
            <div id="sidebar">
                <div class="upload-box">
                    <h4><i class="fas fa-microscope"></i> Upload Histopathology Scan</h4>
                    <p class="upload-hint">[!] Only H&E stained lung tissue images (JPEG, PNG, TIFF)</p>
                    <input type="file" id="imageInput" accept=".jpg,.jpeg,.png,.tiff,.bmp">
                    <button class="btn" onclick="uploadImage()"><i class="fas fa-search"></i> Analyze Scan</button>
                    <button class="btn btn-primary" id="downloadBtn" style="display:none" onclick="downloadReport()">
                        <i class="fas fa-download"></i> Download Report
                    </button>
                </div>
                <div id="predictionResult"></div>
            </div>
            <div id="chatArea">
                <div id="chat-header"><i class="fas fa-robot"></i> RAG Medical Assistant (Local AI)</div>
                <div id="chat-box">
                    <div class="msg ai">
                        Welcome to LungAI Portal! <br><br>
                         <b>How to use:</b><br>
                        1. Upload an H&amp;E stained lung histopathology image<br>
                        2. Click <b>Analyze Scan</b> to get AI diagnosis<br>
                        3. Ask questions about the condition below<br><br>
                        [!] Only lung histopathology images are accepted.
                    </div>
                </div>
                <div id="input-area">
                    <input type="text" id="query" placeholder="Ask about lung cancer symptoms, treatments...">
                    <button class="btn" onclick="sendQuery()"><i class="fas fa-paper-plane"></i> Send</button>
                </div>
            </div>
        </div>

        <!-- HISTORY PAGE -->
        <div class="page" id="historyPage">
            <div class="history-header">
                <h2><i class="fas fa-history"></i> Scan History</h2>
                <button class="btn btn-danger" onclick="clearHistory()"><i class="fas fa-trash"></i> Clear History</button>
            </div>
            <div class="history-table">
                <table>
                    <thead><tr><th>#</th><th>Filename</th><th>Diagnosis</th><th>Confidence</th><th>Timestamp</th></tr></thead>
                    <tbody id="historyBody"></tbody>
                </table>
            </div>
        </div>

        <!-- ADMIN PAGE -->
        <div class="page" id="adminPage">
            <div class="stats-row" id="statsRow"></div>
            <div class="admin-grid">
                <div class="admin-card">
                    <h3><i class="fas fa-server"></i> System Status</h3>
                    <div id="systemStatusList"></div>
                </div>
                <div class="admin-card">
                    <h3><i class="fas fa-users"></i> User Management</h3>
                    <div id="usersList"></div>
                    <div class="add-user-form">
                        <input type="text"     id="newUsername" placeholder="Username (min 3 chars)" />
                        <input type="password" id="newPassword" placeholder="Password (min 6 chars)" />
                        <select id="newRole">
                            <option value="user">[User] User</option>
                            <option value="doctor">[Doctor] Doctor</option>
                            <option value="admin">[Admin] Admin</option>
                        </select>
                        <button class="btn" onclick="addUser()"><i class="fas fa-plus"></i> Add User</button>
                    </div>
                </div>
            </div>
        </div>

    </div>
</div>

<script>
    let currentRole = '';
    let currentUser = '';
    let lastResult  = null;

    // ===== AUTO FILL =====
    const CREDS = {
        admin:  { username: 'admin',  password: 'admin123'  },
        doctor: { username: 'doctor', password: 'doctor123' },
        user:   { username: 'user',   password: 'password'  }
    };
    function autoFill() {
        const role = document.getElementById('roleSelect').value;
        document.getElementById('loginError').style.display = 'none';
        if (!role) {
            document.getElementById('loginUsername').value = '';
            document.getElementById('loginPassword').value = '';
            return;
        }
        if (CREDS[role]) {
            document.getElementById('loginUsername').value = CREDS[role].username;
            document.getElementById('loginPassword').value = CREDS[role].password;
        }
    }

    // ===== LOGIN =====
    async function doLogin() {
        const username = document.getElementById('loginUsername').value.trim();
        const password = document.getElementById('loginPassword').value.trim();
        const errDiv   = document.getElementById('loginError');
        const btn      = document.getElementById('loginBtn');

        if (!username || !password) {
            errDiv.innerHTML = '[!] Please enter username and password.';
            errDiv.style.display = 'block';
            return;
        }

        btn.disabled    = true;
        btn.innerHTML   = '<i class="fas fa-spinner fa-spin"></i> Logging in...';
        errDiv.style.display = 'none';

        try {
            const res  = await fetch('/api/login', {
                method:  'POST',
                headers: { 'Content-Type': 'application/json' },
                body:    JSON.stringify({ username: username, password: password })
            });
            const data = await res.json();

            if (res.ok && data.success) {
                localStorage.setItem('token',    data.token);
                localStorage.setItem('username', data.username);
                localStorage.setItem('role',     data.role);
                initApp(data.username, data.role);
            } else {
                errDiv.innerHTML     = '[!] ' + (data.detail || 'Invalid credentials.');
                errDiv.style.display = 'block';
            }
        } catch (err) {
            errDiv.innerHTML     = '[!] Cannot reach server. Is uvicorn running?';
            errDiv.style.display = 'block';
        } finally {
            btn.disabled  = false;
            btn.innerHTML = '<i class="fas fa-sign-in-alt"></i> Login';
        }
    }

    // ===== SIGNUP =====
    function showSignup() {
        document.getElementById('loginCard').style.display  = 'none';
        document.getElementById('signupCard').style.display = 'flex';
        document.getElementById('signupError').style.display   = 'none';
        document.getElementById('signupSuccess').style.display = 'none';
        ['signupUsername','signupPassword','signupConfirm'].forEach(id => document.getElementById(id).value = '');
    }
    function showLogin() {
        document.getElementById('signupCard').style.display = 'none';
        document.getElementById('loginCard').style.display  = 'flex';
        document.getElementById('loginError').style.display = 'none';
    }
    async function doSignup() {
        const username = document.getElementById('signupUsername').value.trim();
        const password = document.getElementById('signupPassword').value.trim();
        const confirm  = document.getElementById('signupConfirm').value.trim();
        const role     = document.getElementById('signupRole').value;
        const errDiv   = document.getElementById('signupError');
        const okDiv    = document.getElementById('signupSuccess');
        errDiv.style.display = 'none'; okDiv.style.display = 'none';
        if (!username || !password || !confirm) { errDiv.innerHTML = '[!] Please fill in all fields.'; errDiv.style.display = 'block'; return; }
        if (username.length < 3) { errDiv.innerHTML = '[!] Username must be at least 3 characters.'; errDiv.style.display = 'block'; return; }
        if (password.length < 6) { errDiv.innerHTML = '[!] Password must be at least 6 characters.'; errDiv.style.display = 'block'; return; }
        if (password !== confirm) { errDiv.innerHTML = '[!] Passwords do not match.'; errDiv.style.display = 'block'; return; }
        try {
            const res  = await fetch('/api/users/add', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ username, password, role })
            });
            const data = await res.json();
            if (res.ok) {
                okDiv.innerHTML = '[OK] Account created! Redirecting to login...';
                okDiv.style.display = 'block';
                setTimeout(() => {
                    showLogin();
                    document.getElementById('loginUsername').value = username;
                    document.getElementById('loginPassword').value = password;
                }, 1800);
            } else {
                errDiv.innerHTML = '[!] ' + (data.detail || 'Registration failed.');
                errDiv.style.display = 'block';
            }
        } catch (err) {
            errDiv.innerHTML = '[!] Connection error: ' + err.message;
            errDiv.style.display = 'block';
        }
    }

    // ===== INIT APP =====
    function initApp(username, role) {
        currentUser = username;
        currentRole = role;
        document.getElementById('loggedUser').textContent = username;
        document.getElementById('loginPage').style.display = 'none';
        document.getElementById('mainApp').style.display   = 'flex';
        document.getElementById('topbar').setAttribute('class', 'role-' + role);
        const badge = document.getElementById('roleBadge');
        badge.textContent = role.charAt(0).toUpperCase() + role.slice(1);
        badge.setAttribute('class', 'role-badge badge-' + role);
        if (role === 'doctor' || role === 'admin') document.getElementById('tab-history').style.display = 'block';
        if (role === 'admin')                       document.getElementById('tab-admin').style.display   = 'block';
        if (role === 'doctor' || role === 'admin')  document.getElementById('downloadBtn').style.display = 'block';
    }

    // ===== LOGOUT =====
    function doLogout() {
        localStorage.clear();
        currentRole = ''; currentUser = ''; lastResult = null;
        document.getElementById('mainApp').style.display    = 'none';
        document.getElementById('loginPage').style.display  = 'flex';
        document.getElementById('signupCard').style.display = 'none';
        document.getElementById('loginCard').style.display  = 'flex';
        document.getElementById('loginUsername').value = '';
        document.getElementById('loginPassword').value = '';
        document.getElementById('loginError').style.display  = 'none';
        document.getElementById('roleSelect').value          = '';
        document.getElementById('tab-history').style.display = 'none';
        document.getElementById('tab-admin').style.display   = 'none';
        document.getElementById('downloadBtn').style.display = 'none';
        document.getElementById('predictionResult').innerHTML = '';
        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
        document.getElementById('scanPage').classList.add('active');
        document.getElementById('tab-scan').classList.add('active');
    }

    // ===== NAVIGATION =====
    function showPage(page) {
        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
        document.getElementById(page + 'Page').classList.add('active');
        document.getElementById('tab-' + page).classList.add('active');
        if (page === 'history') loadHistory();
        if (page === 'admin')   loadAdminData();
    }

    // ===== SCAN =====
    async function uploadImage() {
        const fileInput = document.getElementById('imageInput');
        if (!fileInput.files[0]) { alert('Please select an image.'); return; }
        const file = fileInput.files[0];
        if (!['image/jpeg','image/jpg','image/png','image/tiff','image/bmp'].includes(file.type)) {
            addMsg('[!] Invalid file type.', 'ai error'); return;
        }
        addMsg('[SCAN] Analyzing scan...', 'user');
        const fd = new FormData();
        fd.append('file', file);
        try {
            const res  = await fetch('/api/predict', { method: 'POST', body: fd });
            const data = await res.json();
            if (!res.ok) { addMsg(data.detail || 'Error', 'ai error'); lastResult = null; return; }
            lastResult = data;
            const isNormal = data.prediction === 'Normal';
            let scores = '<div style="margin-top:8px">';
            for (const [n, s] of Object.entries(data.all_scores || {}))
                scores += `<div class="score-item"><span>${n}</span><span>${s}</span></div>`;
            scores += '</div>';
            document.getElementById('predictionResult').innerHTML = `
                <div class="prediction-card ${isNormal?'normal':''}">
                    <div class="pred-label">Diagnosis</div>
                    <div class="pred-value">${data.prediction}</div>
                    <div class="pred-label" style="margin-top:6px">Confidence</div>
                    <div class="pred-value">${data.confidence}</div>
                    <div class="pred-label" style="margin-top:6px">Time</div>
                    <div style="font-size:0.78rem;color:#ccc">${data.timestamp}</div>
                    ${scores}
                </div>`;
            addMsg(`${isNormal?'[OK]':'[SCAN]'} <b>${data.prediction}</b> -- ${data.confidence}<br>Ask questions below.`, 'ai');
        } catch (err) { addMsg('Network error: ' + err.message, 'ai error'); }
    }

    function downloadReport() {
        if (!lastResult) { alert('Analyze a scan first.'); return; }
        const lines = [
            'LUNG CANCER AI PORTAL - DIAGNOSIS REPORT',
            '==========================================',
            `Date/Time  : ${lastResult.timestamp}`,
            `File       : ${lastResult.filename||'Unknown'}`,
            '------------------------------------------',
            `DIAGNOSIS  : ${lastResult.prediction}`,
            `CONFIDENCE : ${lastResult.confidence}`,
            '------------------------------------------',
            'ALL CLASS SCORES:',
            ...Object.entries(lastResult.all_scores||{}).map(([k,v])=>`  ${k}: ${v}`),
            '------------------------------------------',
            'Generated by LungAI Portal',
            'WARNING: AI-assisted only. Consult a qualified doctor.'
        ];
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([lines.join(String.fromCharCode(10))], {type:'text/plain'}));
        a.download = `LungAI_${lastResult.timestamp.replace(/[: ]/g,'_')}.txt`;
        a.click();
    }

    // ===== HISTORY =====
    async function loadHistory() {
        try {
            const res  = await fetch('/api/history');
            const data = await res.json();
            const tbody = document.getElementById('historyBody');
            if (!data.history || data.history.length === 0) {
                tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:#999;padding:20px">No scan history yet</td></tr>';
                return;
            }
            tbody.innerHTML = data.history.map((h,i) => `
                <tr>
                    <td>${i+1}</td><td>${h.filename||'Unknown'}</td>
                    <td><span class="badge ${h.prediction==='Normal'?'badge-normal':'badge-cancer'}">${h.prediction}</span></td>
                    <td>${h.confidence}</td><td>${h.timestamp}</td>
                </tr>`).join('');
        } catch(e){ console.error(e); }
    }
    async function clearHistory() {
        if (!confirm('Clear all scan history?')) return;
        await fetch('/api/history/clear', { method: 'DELETE' });
        document.getElementById('historyBody').innerHTML =
            '<tr><td colspan="5" style="text-align:center;color:#999;padding:20px">History cleared</td></tr>';
    }

    // ===== ADMIN =====
    async function loadAdminData() {
        try {
            const res  = await fetch('/api/system-status');
            const data = await res.json();
            const s    = data.status;
            document.getElementById('statsRow').innerHTML = `
                <div class="stat-card"><div class="stat-number">${data.total_scans}</div><div class="stat-label">Total Scans</div></div>
                <div class="stat-card"><div class="stat-number">${data.users_count}</div><div class="stat-label">Total Users</div></div>
                <div class="stat-card"><div class="stat-number">${s.cnn_model?'[OK]':'[ERR]'}</div><div class="stat-label">CNN Model</div></div>
                <div class="stat-card"><div class="stat-number">${s.embedding_model?'[OK]':'[ERR]'}</div><div class="stat-label">RAG System</div></div>`;
            document.getElementById('systemStatusList').innerHTML = `
                <div class="status-item"><span>CNN Model</span><span class="${s.cnn_model?'status-ok':'status-err'}">${s.cnn_model?'[OK] Online':'[ERR] Offline'}</span></div>
                <div class="status-item"><span>Embedding Model</span><span class="${s.embedding_model?'status-ok':'status-err'}">${s.embedding_model?'[OK] Online':'[ERR] Offline'}</span></div>
                <div class="status-item"><span>Qdrant DB</span><span class="${s.qdrant?'status-ok':'status-err'}">${s.qdrant?'[OK] Online':'[ERR] Offline'}</span></div>
                <div class="status-item"><span>Local LLM</span><span class="${s.llm?'status-ok':'status-err'}">${s.llm?'[OK] Online (TinyLlama)':'[ERR] Offline'}</span></div>
                <div class="status-item"><span>Started</span><span>${s.start_time||'Unknown'}</span></div>`;
            loadUsers();
        } catch(e){ console.error(e); }
    }
    async function loadUsers() {
        try {
            const res  = await fetch('/api/users');
            const data = await res.json();
            document.getElementById('usersList').innerHTML = data.users.map(u => `
                <div class="user-row">
                    <span style="font-size:0.9rem"><i class="fas fa-user"></i> ${u.username}
                        <span class="badge badge-${u.role}" style="margin-left:4px">${u.role}</span>
                    </span>
                    ${u.username!=='admin'?`<button class="btn btn-danger" style="padding:4px 10px;font-size:0.8rem" onclick="deleteUser('${u.username}')"><i class="fas fa-trash"></i></button>`:''}
                </div>`).join('');
        } catch(e){ console.error(e); }
    }
    async function addUser() {
        const username = document.getElementById('newUsername').value.trim();
        const password = document.getElementById('newPassword').value.trim();
        const role     = document.getElementById('newRole').value;
        if (!username || !password) { alert('Please fill all fields.'); return; }
        const res  = await fetch('/api/users/add', {
            method: 'POST', headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ username, password, role })
        });
        const data = await res.json();
        if (res.ok) {
            document.getElementById('newUsername').value = '';
            document.getElementById('newPassword').value = '';
            loadUsers(); loadAdminData();
        } else { alert(data.detail || 'Error adding user.'); }
    }
    async function deleteUser(username) {
        if (!confirm(`Delete user '${username}'?`)) return;
        const res = await fetch('/api/users/delete', {
            method: 'POST', headers: {'Content-Type':'application/json'},
            body: JSON.stringify({ username })
        });
        if (res.ok) { loadUsers(); loadAdminData(); }
    }

    // ===== CHAT =====
    async function sendQuery() {
        const input   = document.getElementById('query');
        const message = input.value.trim();
        if (!message) return;
        addMsg(message, 'user');
        input.value = '';
        const loader = addMsg(' Thinking...', 'ai');
        try {
            const res  = await fetch('/api/chat', {
                method: 'POST', headers: {'Content-Type':'application/json'},
                body: JSON.stringify({ message })
            });
            const data = await res.json();
            loader.remove();
            addMsg(data.response || 'No response.', 'ai');
        } catch(err) { loader.remove(); addMsg('Network error: ' + err.message, 'ai error'); }
    }
    function addMsg(txt, cls) {
        const d   = document.createElement('div');
        d.className = 'msg ' + cls;
        d.innerHTML = txt;
        const box = document.getElementById('chat-box');
        box.appendChild(d);
        box.scrollTop = box.scrollHeight;
        return d;
    }

    // ===== WINDOW LOAD =====
    window.onload = function () {
        const token    = localStorage.getItem('token');
        const username = localStorage.getItem('username');
        const role     = localStorage.getItem('role');
        if (token && username && role) initApp(username, role);

        document.getElementById('loginUsername').addEventListener('keydown', e => { if (e.key==='Enter') doLogin(); });
        document.getElementById('loginPassword').addEventListener('keydown', e => { if (e.key==='Enter') doLogin(); });
        document.getElementById('signupConfirm').addEventListener('keydown', e => { if (e.key==='Enter') doSignup(); });
        document.getElementById('query').addEventListener('keydown',         e => { if (e.key==='Enter') sendQuery(); });
    };
</script>
</body>
</html>"""
    return Response(content=html, media_type="text/html; charset=utf-8")

# ==============================
# MAIN EXECUTION
# ==============================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
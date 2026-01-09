import shutil
import logging
import base64
import zipfile
import os
from pathlib import Path
from typing import List, Optional
from contextlib import asynccontextmanager

import uvicorn
import torch
from fastapi import FastAPI, APIRouter, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# ---------------------------------------------------------
# Import Your Custom Modules
# ---------------------------------------------------------
# Ensure the 'models' and 'utils' folders are in the same directory as this api.py
from types import SimpleNamespace
from models.doclayout_yolo_runner import DoclayoutYOLORunner
from models.detr_runner import DETRRunner
from utils.evaluator import Evaluator
from utils.saver import JSONSaver
from utils.visualizer import Visualizer
from utils.ocr import OCR
state = SimpleNamespace()
state.saver = JSONSaver()
state.visualizer = Visualizer()


# ---------------------------------------------------------
# Core Settings & Global State
# ---------------------------------------------------------
class Settings:
    PROJECT_NAME: str = "DocLayout AI Pipeline"
    API_V1_STR: str = "/api/v1"
    DOCLAYOUT_MODEL_PATH: str = "publaynet_best.pt"

settings = Settings()

class GlobalState:
    """Holds the heavy ML models in memory."""
    yolo_runner: Optional[DoclayoutYOLORunner] = None
    detr_runner: Optional[DETRRunner] = None
    evaluator: Optional[Evaluator] = None
    saver: Optional[JSONSaver] = None
    visualizer: Optional[Visualizer] = None
    ocr_engine: Optional[OCR] = None

state = GlobalState()

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("API")

# ---------------------------------------------------------
# Lifespan Manager (Model Loading)
# ---------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load heavy ML models on startup and clean them up on shutdown."""
    logger.info("Initializing models... This may take a moment.")
    try:
        # Load models into the global state object
        state.yolo_runner = DoclayoutYOLORunner(settings.DOCLAYOUT_MODEL_PATH)
        state.detr_runner = DETRRunner()
        state.evaluator = Evaluator()
        state.saver = JSONSaver()
        state.visualizer = Visualizer()
        logger.info("✅ Models loaded successfully.")
    except Exception as e:
        logger.error(f"❌ Failed to load models: {e}")
    
    yield
    
    # Cleanup on shutdown
    logger.info("Cleaning up resources...")
    torch.cuda.empty_cache()

# ---------------------------------------------------------
# Initialize FastAPI App
# ---------------------------------------------------------
app = FastAPI(
    title=settings.PROJECT_NAME,
    description="DocLayout YOLO + DETR Ensemble API Pipeline",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# ---------------------------------------------------------
# CORS Configuration
# ---------------------------------------------------------
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# API Routers / Logic
# ---------------------------------------------------------
inference_router = APIRouter()

# --- Helper Functions ---
def clean_directory(directory: Path):
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)

def create_zip_archive(source_dir: Path, output_filename: str) -> Path:
    """Zips the contents of source_dir and returns the path to the zip file."""
    zip_path = Path("static") / output_filename
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(source_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, source_dir)
                zipf.write(file_path, arcname)
    return zip_path

# --- Endpoints ---

@inference_router.post("/single")
async def predict_single(
    file: UploadFile = File(...),
    confidence_weight: float = Form(0.6),
    consensus_weight: float = Form(0.4),
    iou_threshold: float = Form(0.5),
    visualize: bool = Form(True),
    do_ocr: bool = Form(True),
    mistral_api_key: str | None = Form(None),
    background_tasks: BackgroundTasks = None
):
    if state.yolo_runner is None:
        raise HTTPException(status_code=503, detail="Models are not fully loaded")

    session_id = os.urandom(4).hex()
    temp_dir = Path(f"static/temp_single_{session_id}")
    output_dir = Path(f"static/output_single_{session_id}")

    clean_directory(temp_dir)
    clean_directory(output_dir)

    file_path = temp_dir / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # ---------- INFERENCE ----------
        yolo_out = state.yolo_runner.run_batch([file_path])[0]
        detr_out = state.detr_runner.run_batch([file_path])[0]

        results = [
            {"model": "DoclayoutYOLO", **yolo_out},
            {"model": "DETR", **detr_out}
        ]

        best, _ = state.evaluator.confidence_consensus(
            results,
            confidence_weight=confidence_weight,
            consensus_weight=consensus_weight,
            iou_threshold=iou_threshold
        )

        # ---------- SAVE JSON ----------
        state.saver.save(
            file_path,
            best["boxes"],
            best["labels"],
            output_dir
        )

        # ---------- VISUALIZATION ----------
        if visualize:
            from PIL import Image
            import numpy as np

            img = np.array(Image.open(file_path).convert("RGB"))

            state.visualizer.visualize(
                img=img,
                img_path=file_path,
                pred_boxes=best["boxes"],
                pred_scores=best["scores"],
                pred_labels=best["labels"],
                save_dir=output_dir
            )

        # ---------- OCR ----------
        if do_ocr:
            if not mistral_api_key or not mistral_api_key.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Mistral API key not provided"
                )

            os.environ["MISTRAL_API_KEY"] = mistral_api_key.strip()

            ocr_dir = output_dir / "ocr"
            ocr_dir.mkdir(parents=True, exist_ok=True)

            state.ocr_engine = OCR()
            ocr_image_path = best.get("preprocessed_path", file_path)

            state.ocr_engine.ocr_image_to_markdown(
                image_path=ocr_image_path,
                output_dir=ocr_dir
            )

        # ---------- ZIP ----------
        zip_filename = f"result_{file.filename}_{session_id}.zip"
        zip_path = create_zip_archive(output_dir, zip_filename)

        if background_tasks:
            background_tasks.add_task(shutil.rmtree, temp_dir)
            background_tasks.add_task(shutil.rmtree, output_dir)

        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=zip_filename
        )

    except Exception as e:
        logger.error(f"Error processing image: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))


@inference_router.post("/batch")
async def predict_batch(
    files: list[UploadFile] = File(...),
    confidence_weight: float = Form(0.6),
    consensus_weight: float = Form(0.4),
    iou_threshold: float = Form(0.5),
    visualize: bool = Form(True),
    do_ocr: bool = Form(True),
    mistral_api_key: str | None = Form(None),
    background_tasks: BackgroundTasks = None
):
    if state.yolo_runner is None:
        raise HTTPException(status_code=503, detail="Models are not fully loaded.")

    if do_ocr and (not mistral_api_key or not mistral_api_key.strip()):
        raise HTTPException(
            status_code=400,
            detail="Mistral API key not provided"
        )

    session_id = os.urandom(4).hex()
    temp_dir = Path(f"static/temp_batch_{session_id}")
    output_dir = Path(f"static/output_batch_{session_id}")

    clean_directory(temp_dir)
    clean_directory(output_dir)

    image_paths: list[Path] = []

    for file in files:
        file_path = temp_dir / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        image_paths.append(file_path)

    try:
        # ---------- INFERENCE ----------
        yolo_results = state.yolo_runner.run_batch(image_paths)
        detr_results = state.detr_runner.run_batch(image_paths)

        from PIL import Image
        import numpy as np

        if do_ocr:
            os.environ["MISTRAL_API_KEY"] = mistral_api_key.strip()
            ocr_dir = output_dir / "ocr"
            ocr_dir.mkdir(parents=True, exist_ok=True)
            state.ocr_engine = OCR()

        for img_path, yolo_out, detr_out in zip(image_paths, yolo_results, detr_results):
            results = [
                {"model": "DoclayoutYOLO", **yolo_out},
                {"model": "DETR", **detr_out}
            ]

            best, _ = state.evaluator.confidence_consensus(
                results,
                confidence_weight=confidence_weight,
                consensus_weight=consensus_weight,
                iou_threshold=iou_threshold
            )

            # ---------- SAVE JSON ----------
            state.saver.save(
                img_path,
                best["boxes"],
                best["labels"],
                output_dir
            )

            # ---------- VISUALIZATION ----------
            if visualize:
                img = np.array(Image.open(img_path).convert("RGB"))

                state.visualizer.visualize(
                    img=img,
                    img_path=img_path,
                    pred_boxes=best["boxes"],
                    pred_scores=best["scores"],
                    pred_labels=best["labels"],
                    save_dir=output_dir
                )

            # ---------- OCR ----------
            if do_ocr:
                state.ocr_engine.ocr_image_to_markdown(
                    image_path=img_path,
                    output_dir=ocr_dir
                )

        # ---------- ZIP ----------
        zip_filename = f"batch_results_{session_id}.zip"
        zip_path = create_zip_archive(output_dir, zip_filename)

        if background_tasks:
            background_tasks.add_task(shutil.rmtree, temp_dir)
            background_tasks.add_task(shutil.rmtree, output_dir)

        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=zip_filename
        )

    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------------------------------------
# Router Registration
# ---------------------------------------------------------
app.include_router(
    inference_router,
    prefix=f"{settings.API_V1_STR}/inference",
    tags=["Inference"]
)

# Static Files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# ---------------------------------------------------------
# Root / Health Check
# ---------------------------------------------------------
@app.get("/")
async def root():
    """Health check endpoint to verify API is running."""
    return {
        "message": f"Welcome to {settings.PROJECT_NAME} API",
        "status": "running",
        "models_loaded": state.yolo_runner is not None,
        "docs": "/docs"
    }

# ---------------------------------------------------------
# Application Runner
# ---------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
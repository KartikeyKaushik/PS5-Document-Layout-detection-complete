from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import zipfile
import shutil
import uuid
import os
from types import SimpleNamespace
from utils.ocr import OCR


# ---- IMPORT PIPELINE ----
from main import pipeline_single

# ---- APP INIT ----
app = FastAPI(title="Document Layout Detection API")

# ---- CORS (for React) ----
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- DIRECTORIES ----
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "api_uploads"
OUTPUT_DIR = BASE_DIR / "api_outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# -------------------------------------------------
# MAIN ANALYSIS ENDPOINT
# -------------------------------------------------
@app.post("/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    ocr: str = Form(...),
    mistral_api_key: str | None = Form(None),
):
    print("RAW FORM ocr =", ocr)
    ocr = str(ocr).lower() == "true"
    print("PARSED ocr =", ocr)

    # ---- JOB SETUP ----
    job_id = str(uuid.uuid4())

    input_path = UPLOAD_DIR / f"{job_id}_{file.filename}"
    with open(input_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    job_output_dir = OUTPUT_DIR / job_id
    job_output_dir.mkdir(parents=True, exist_ok=True)

    # ---- OCR KEY ----
    if ocr:
        if mistral_api_key is None:
            return JSONResponse(
            status_code=400,
            content={"error": "OCR enabled but Mistral API key missing"},
        )
    os.environ["MISTRAL_API_KEY"] = str(mistral_api_key)




    # ---- PIPELINE ARGS ----
    args = SimpleNamespace(
        image=Path(input_path),
        dataset=None,
        output_dir=Path(job_output_dir),
        doclayoutmodel=Path("publaynet_best.pt"),

        visualize=True,
        save_txt=True,
        save_json=True,
        save_img=True,

        use_yolo=True,
        use_detr=True,

        ocr=ocr,
        confidence_weight=0.5,
        consensus_weight=0.5,
        iou_weight=0.5,
        iou_threshold=0.5,
        score_threshold=0.3,
        batch_size=1,

        device="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu",
    )

    #  ACTUAL PIPELINE EXECUTION 
    pipeline_single(args)

    # ---- CREATE OCR ZIP (AFTER PIPELINE) ----
    if ocr:
        ocr_dir = job_output_dir / "ocr"
        if ocr_dir.exists():
            shutil.make_archive(
                base_name=str(ocr_dir),
                format="zip",
                root_dir=ocr_dir,
            )

    # ---- RETURN URLS (ALWAYS) ----
    return {
        "job_id": job_id,
        "json_url": f"/result/json/{job_id}",
        "bbox_image_url": f"/result/image/{job_id}",
        "ocr_url": f"/result/ocr/{job_id}" if ocr else None,
    }

# -------------------------------------------------
# DOWNLOAD JSON OUTPUT
# -------------------------------------------------
@app.get("/result/json/{job_id}")
def download_json(job_id: str):
    job_dir = OUTPUT_DIR / job_id
    files = list(job_dir.glob("*.json"))
    file_path = files[0] if files else None

    if not file_path or not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "JSON not found"})

    return FileResponse(
        file_path,
        media_type="application/json",
        filename=file_path.name,
    )


# -------------------------------------------------
# DOWNLOAD BBOX IMAGE
# -------------------------------------------------
@app.get("/result/image/{job_id}")
def download_bbox_image(job_id: str):
    job_dir = OUTPUT_DIR / job_id
    file_path = next(job_dir.glob("*_output.png"), None)

    if not file_path or not file_path.exists():
        return JSONResponse(status_code=404, content={"error": "Image not found"})

    return FileResponse(
        file_path,
        media_type="image/png",
        filename=file_path.name,
    )


# -------------------------------------------------
# DOWNLOAD OCR OUTPUT ZIP
# -------------------------------------------------
@app.get("/result/ocr/{job_id}")
def download_ocr(job_id: str):
    zip_path = OUTPUT_DIR / job_id / "ocr.zip"

    if not zip_path.exists():
        return JSONResponse(
            status_code=404,
            content={"error": "OCR output not available yet"},
        )

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="ocr.zip",
    )

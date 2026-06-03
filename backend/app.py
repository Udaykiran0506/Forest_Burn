from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from comparison import (
    calculate_dnbr,
    classify_burn_severity,
    save_dnbr_map
)
import shutil
import os
import time
import torch
import numpy as np

from inference import (
    preprocess_tif,
    save_visualizations
)

from model import BurnSegmentationModel

from geo_utils import (
    get_center_coordinates
)

from report_generator import (
    generate_report
)

app = FastAPI()

# =====================================================
# STATIC FILES
# =====================================================

os.makedirs("outputs", exist_ok=True)
os.makedirs("reports", exist_ok=True)

app.mount(
    "/outputs",
    StaticFiles(directory="outputs"),
    name="outputs"
)

app.mount(
    "/reports",
    StaticFiles(directory="reports"),
    name="reports"
)

# =====================================================
# CORS
# =====================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# MODEL LOADING
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading model...")

model = BurnSegmentationModel().to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/best_swin_dinov2_burn_model.pth",
        map_location=DEVICE
    )
)

model.eval()

print("Model loaded successfully.")

# =====================================================
# FOLDERS
# =====================================================

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

os.makedirs(
    "outputs/originals",
    exist_ok=True
)

os.makedirs(
    "outputs/masks",
    exist_ok=True
)

os.makedirs(
    "outputs/overlays",
    exist_ok=True
)

os.makedirs(
    "outputs/boundaries",
    exist_ok=True
)

# =====================================================
# HOME
# =====================================================

@app.get("/")
def home():

    return {
        "message": "Forest Burn Detection API Running"
    }

# =====================================================
# PREDICT
# =====================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    start_time = time.time()

    # -----------------------------------
    # SAVE FILE
    # -----------------------------------

    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    with open(file_path, "wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer
        )

    # -----------------------------------
    # PREPROCESS
    # -----------------------------------

    image, original_img, geo_info = preprocess_tif(
        file_path
    )

    image = image.to(DEVICE)

    # -----------------------------------
    # INFERENCE
    # -----------------------------------

    with torch.no_grad():

        prediction = model(image)

    prediction = prediction.cpu().numpy()

    print("MIN:", prediction.min())
    print("MAX:", prediction.max())
    print("MEAN:", prediction.mean())

    # -----------------------------------
    # THRESHOLD
    # -----------------------------------

    threshold = 0.55

    burn_pixels = np.sum(
        prediction > threshold
    )

    total_pixels = prediction.size

    burn_area_percent = (
        burn_pixels /
        total_pixels
    ) * 100

    # -----------------------------------
    # ORIGINAL IMAGE SIZE
    # -----------------------------------

    original_height = original_img.shape[1]
    original_width = original_img.shape[2]

    scene_pixels = (
        original_height *
        original_width
    )

    burn_ratio = (
        burn_pixels /
        total_pixels
    )

    estimated_burn_pixels = (
        burn_ratio *
        scene_pixels
    )

    # -----------------------------------
    # HECTARES
    # -----------------------------------

    affected_area_hectares = (
        estimated_burn_pixels * 900
    ) / 10000

    # -----------------------------------
    # CONFIDENCE
    # -----------------------------------

    confidence = (
        float(prediction.max()) * 100
    )

    # -----------------------------------
    # RISK LEVEL
    # -----------------------------------

    if burn_area_percent < 5:

        risk = "LOW 🟢"

    elif burn_area_percent < 15:

        risk = "MODERATE 🟡"

    elif burn_area_percent < 30:

        risk = "HIGH 🟠"

    else:

        risk = "CRITICAL 🔴"

    # -----------------------------------
    # STATUS
    # -----------------------------------

    if burn_area_percent > 1:

        status = "Burned Area Detected"

    else:

        status = "No Significant Burn Area"

    # -----------------------------------
    # SAVE VISUALIZATIONS
    # -----------------------------------

    base_name = os.path.splitext(
        file.filename
    )[0]

    (
        original_path,
        mask_path,
        overlay_path,
        boundary_path
    ) = save_visualizations(
        original_img,
        prediction[0, 0],
        base_name
    )

    # -----------------------------------
    # GEO LOCATION
    # -----------------------------------

    coords = get_center_coordinates(

        geo_info["xmin"],
        geo_info["ymin"],
        geo_info["xmax"],
        geo_info["ymax"],
        geo_info["crs"]

    )

    # -----------------------------------
    # PDF REPORT
    # -----------------------------------

    pdf_path = generate_report(

        filename=base_name,

        burn_area=round(
            burn_area_percent,
            2
        ),

        affected_area=round(
            affected_area_hectares,
            2
        ),

        confidence=round(
            confidence,
            2
        ),

        risk_level=risk,

        status=status,

        original_image=original_path,

        mask_image=mask_path,

        overlay_image=overlay_path,

        boundary_image=boundary_path
    )

    # -----------------------------------
    # PROCESSING TIME
    # -----------------------------------

    processing_time = round(
        time.time() - start_time,
        2
    )

    # -----------------------------------
    # RESPONSE
    # -----------------------------------

    return {

        "filename":
        file.filename,

        "burn_area":
        round(
            burn_area_percent,
            2
        ),

        "affected_area_hectares":
        round(
            affected_area_hectares,
            2
        ),

        "confidence":
        round(
            confidence,
            2
        ),

        "risk_level":
        risk,

        "status":
        status,

        "processing_time_seconds":
        processing_time,

        "satellite":
        "HLS",

        "resolution":
        "30m",

        "scene_width":
        int(original_width),

        "scene_height":
        int(original_height),

        "bands":
        6,

        "model":
        "Swin Transformer + DINOv2",

        # GEO INFO

        "crs":
        geo_info["crs"],

        "xmin":
        geo_info["xmin"],

        "xmax":
        geo_info["xmax"],

        "ymin":
        geo_info["ymin"],

        "ymax":
        geo_info["ymax"],

        "latitude":
        coords["latitude"],

        "longitude":
        coords["longitude"],

        # IMAGES

        "original_image":
        f"/outputs/originals/{base_name}_original.png",

        "mask_image":
        f"/outputs/masks/{base_name}_mask.png",

        "overlay_image":
        f"/outputs/overlays/{base_name}_overlay.png",

        "boundary_image":
        f"/outputs/boundaries/{base_name}_boundary.png",

        # PDF REPORT

        "report_url":
        f"/reports/{base_name}_report.pdf"
    }

@app.post("/compare")

async def compare(

    before_file: UploadFile = File(...),

    after_file: UploadFile = File(...)

):

    before_path = os.path.join(
        UPLOAD_FOLDER,
        before_file.filename
    )

    after_path = os.path.join(
        UPLOAD_FOLDER,
        after_file.filename
    )

    with open(
        before_path,
        "wb"
    ) as buffer:

        shutil.copyfileobj(
            before_file.file,
            buffer
        )

    with open(
        after_path,
        "wb"
    ) as buffer:

        shutil.copyfileobj(
            after_file.file,
            buffer
        )

    # =========================
    # dNBR
    # =========================

    dnbr = calculate_dnbr(

        before_path,

        after_path

    )

    severity = classify_burn_severity(
        dnbr
    )

    mean_dnbr = float(
        np.mean(dnbr)
    )

    severity_path = save_dnbr_map(

        dnbr,

        os.path.splitext(
            after_file.filename
        )[0]

    )

    # =========================
    # BURN SEVERITY LABEL
    # =========================

    if mean_dnbr < 0.1:

        severity_label = (
            "Unburned"
        )

    elif mean_dnbr < 0.27:

        severity_label = (
            "Low Severity"
        )

    elif mean_dnbr < 0.44:

        severity_label = (
            "Moderate Severity"
        )

    elif mean_dnbr < 0.66:

        severity_label = (
            "High Severity"
        )

    else:

        severity_label = (
            "Extreme Severity"
        )

    return {

        "mean_dnbr":
        round(
            mean_dnbr,
            3
        ),

        "severity":
        severity_label,

        "dnbr_map":
        severity_path.replace(
            "\\",
            "/"
        )

    }
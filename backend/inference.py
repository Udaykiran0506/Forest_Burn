import rasterio
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
import cv2

from PIL import Image


# =====================================================
# PERCENTILE STRETCH
# =====================================================

def percentile_stretch(img):

    out = img.copy()

    for c in range(out.shape[0]):

        band = out[c]

        p2 = np.percentile(band, 2)
        p98 = np.percentile(band, 98)

        band = np.clip(
            band,
            p2,
            p98
        )

        band = (
            band - p2
        ) / (
            p98 - p2 + 1e-8
        )

        out[c] = band

    return out


# =====================================================
# PREPROCESS TIFF
# =====================================================

def preprocess_tif(file_path):

    with rasterio.open(file_path) as src:

        img = src.read().astype(np.float32)

        bounds = src.bounds
        crs = str(src.crs)

        width = src.width
        height = src.height

    img = np.nan_to_num(img)

    img = percentile_stretch(img)

    # ----------------------------------
    # NDWI
    # ----------------------------------

    green = img[1]
    nir = img[3]

    ndwi = (
        green - nir
    ) / (
        green + nir + 1e-8
    )

    # ----------------------------------
    # NBR
    # ----------------------------------

    swir2 = img[5]

    nbr = (
        nir - swir2
    ) / (
        nir + swir2 + 1e-8
    )

    img = np.concatenate(
        [
            img,
            ndwi[np.newaxis, ...],
            nbr[np.newaxis, ...]
        ],
        axis=0
    )

    print("AFTER NDWI+NBR:", img.shape)

    original_image = img.copy()

    img_tensor = torch.tensor(
        img,
        dtype=torch.float32
    )

    img_tensor = F.interpolate(
        img_tensor.unsqueeze(0),
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    print("FINAL SHAPE:", img_tensor.shape)

    geo_info = {

        "crs": crs,

        "xmin": float(bounds.left),
        "ymin": float(bounds.bottom),

        "xmax": float(bounds.right),
        "ymax": float(bounds.top),

        "width": width,
        "height": height
    }

    return (
        img_tensor,
        original_image,
        geo_info
    )


# =====================================================
# CREATE BOUNDARY IMAGE
# =====================================================

def create_boundary_overlay(
    rgb,
    mask
):

    mask = (
        mask > 0.55
    ).astype(np.uint8)

    contours, _ = cv2.findContours(

        mask,

        cv2.RETR_EXTERNAL,

        cv2.CHAIN_APPROX_SIMPLE

    )

    rgb_uint8 = (
        rgb * 255
    ).astype(np.uint8)

    boundary = rgb_uint8.copy()

    cv2.drawContours(

        boundary,

        contours,

        -1,

        (255, 0, 0),

        3

    )

    return boundary


# =====================================================
# SAVE VISUALIZATIONS
# =====================================================

def save_visualizations(
    original_img,
    prediction,
    filename
):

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

    # ----------------------------------
    # RGB COMPOSITE
    # ----------------------------------

    rgb = np.stack([
        original_img[5],
        original_img[3],
        original_img[1]
    ], axis=-1)

    rgb = (
        rgb - rgb.min()
    ) / (
        rgb.max() - rgb.min() + 1e-8
    )

    pred_mask = prediction.squeeze()

    pred_mask = (
        pred_mask > 0.55
    ).astype(np.uint8)

    pred_mask = Image.fromarray(
        pred_mask * 255
    )

    pred_mask = pred_mask.resize(
        (
            rgb.shape[1],
            rgb.shape[0]
        )
    )

    pred_mask = np.array(
        pred_mask
    ) > 127

    # ----------------------------------
    # ORIGINAL
    # ----------------------------------

    original_path = (
        f"outputs/originals/{filename}_original.png"
    )

    plt.imsave(
        original_path,
        rgb
    )

    # ----------------------------------
    # MASK
    # ----------------------------------

    mask_path = (
        f"outputs/masks/{filename}_mask.png"
    )

    plt.imsave(
        mask_path,
        pred_mask,
        cmap="gray"
    )

    # ----------------------------------
    # OVERLAY
    # ----------------------------------

    overlay = rgb.copy()

    overlay[pred_mask] = [1, 0, 0]

    overlay_path = (
        f"outputs/overlays/{filename}_overlay.png"
    )

    plt.imsave(
        overlay_path,
        overlay
    )

    # ----------------------------------
    # BOUNDARY
    # ----------------------------------

    boundary = create_boundary_overlay(
        rgb,
        pred_mask
    )

    boundary_path = (
        f"outputs/boundaries/{filename}_boundary.png"
    )

    plt.imsave(
        boundary_path,
        boundary
    )

    return (

        original_path,

        mask_path,

        overlay_path,

        boundary_path

    )


# =====================================================
# dNBR CALCULATION
# FOR HISTORICAL COMPARISON
# =====================================================

def calculate_dnbr(

    before_nbr,

    after_nbr

):

    dnbr = (
        before_nbr -
        after_nbr
    )

    return dnbr
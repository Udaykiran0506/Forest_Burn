import rasterio
import numpy as np
import matplotlib.pyplot as plt
import os


# =====================================
# NBR
# =====================================

def calculate_nbr(image):

    nir = image[3]
    swir2 = image[5]

    nbr = (
        nir - swir2
    ) / (
        nir + swir2 + 1e-8
    )

    # Keep values realistic

    nbr = np.clip(
        nbr,
        -1,
        1
    )

    return nbr


# =====================================
# dNBR
# =====================================

def calculate_dnbr(
    before_path,
    after_path
):

    with rasterio.open(before_path) as src:

        before_img = src.read().astype(
            np.float32
        )

    with rasterio.open(after_path) as src:

        after_img = src.read().astype(
            np.float32
        )

    before_img = np.nan_to_num(
        before_img
    )

    after_img = np.nan_to_num(
        after_img
    )

    nbr_before = calculate_nbr(
        before_img
    )

    nbr_after = calculate_nbr(
        after_img
    )

    dnbr = (
        nbr_before -
        nbr_after
    )

    # Keep dNBR within accepted range

    dnbr = np.clip(
        dnbr,
        -1,
        1
    )

    return dnbr


# =====================================
# BURN SEVERITY
# =====================================

def classify_burn_severity(
    dnbr
):

    severity = np.zeros_like(
        dnbr
    )

    severity[
        dnbr < 0.10
    ] = 0

    severity[
        (dnbr >= 0.10)
        &
        (dnbr < 0.27)
    ] = 1

    severity[
        (dnbr >= 0.27)
        &
        (dnbr < 0.44)
    ] = 2

    severity[
        (dnbr >= 0.44)
        &
        (dnbr < 0.66)
    ] = 3

    severity[
        dnbr >= 0.66
    ] = 4

    return severity


# =====================================
# SEVERITY LABEL
# =====================================

def get_severity_label(
    mean_dnbr
):

    if mean_dnbr < 0.10:
        return "Unburned"

    elif mean_dnbr < 0.27:
        return "Low Severity"

    elif mean_dnbr < 0.44:
        return "Moderate Severity"

    elif mean_dnbr < 0.66:
        return "High Severity"

    else:
        return "Extreme Severity"


# =====================================
# SAVE MAP
# =====================================

def save_dnbr_map(
    dnbr,
    filename
):

    os.makedirs(
        "outputs/dnbr",
        exist_ok=True
    )

    output_path = (
        f"outputs/dnbr/{filename}_dnbr.png"
    )

    plt.figure(
        figsize=(8, 8)
    )

    plt.imshow(
        dnbr,
        cmap="RdYlGn_r",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(
        label="dNBR"
    )

    plt.title(
        "Burn Severity Map"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight"
    )

    plt.close()

    return output_path
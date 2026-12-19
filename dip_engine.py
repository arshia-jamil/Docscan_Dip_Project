import hashlib
import cv2
import numpy as np


# =====================================================================
# 1. MULTI-FRAME AVERAGING (Runs automatically if user uploads burst photos)
# =====================================================================
def average_burst_frames(bgr_images: list[np.ndarray]) -> np.ndarray:
    """
    Backend DIP: Multi-frame averaging for low-light sensor noise reduction.
    Averages multiple burst shots pixel-by-pixel to cut noise variance by 1/N.
    """
    if len(bgr_images) == 1:
        return bgr_images[0]

    base_h, base_w = bgr_images[0].shape[:2]
    acc = np.zeros((base_h, base_w, 3), dtype=np.float64)
    for img in bgr_images:
        if img.shape[:2] != (base_h, base_w):
            img = cv2.resize(img, (base_w, base_h), interpolation=cv2.INTER_AREA)
        acc += img.astype(np.float64)

    return np.clip(acc / len(bgr_images), 0, 255).astype(np.uint8)


# =====================================================================
# 2. GEOMETRIC TRANSFORMATIONS (Auto-Crop Homography + Affine Rotation)
# =====================================================================
def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as Top-Left, Top-Right, Bottom-Right, Bottom-Left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def auto_detect_document(bgr_img: np.ndarray) -> tuple[np.ndarray, bool]:
    """Automatically detect the 4 corners of a document page."""
    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    img_area = h * w
    for cnt in contours[:5]:
        if cv2.contourArea(cnt) < 0.12 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return order_points(approx.reshape(4, 2).astype("float32")), True

    mx, my = w * 0.05, h * 0.05
    fallback = np.array(
        [[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]], dtype="float32"
    )
    return fallback, False


def perspective_rectify(bgr_img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Backend DIP: 3x3 projective homography with bicubic interpolation for crisp text."""
    rect = order_points(corners.astype("float32"))
    (tl, tr, br, bl) = rect

    max_w = max(100, int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    max_h = max(100, int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(bgr_img, M, (max_w, max_h), flags=cv2.INTER_CUBIC)


def rotate_90_steps(img: np.ndarray, k_clockwise: int) -> np.ndarray:
    """Rotate image in 90-degree increments (clockwise)."""
    k = k_clockwise % 4
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    if k == 3:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def affine_straighten(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Backend DIP: 2x3 affine rotation matrix with bicubic interpolation."""
    if abs(angle_deg) < 1e-3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


# =====================================================================
# 3. SPATIAL FILTERING (EDGE-PRESERVING DENOISE + UNSHARP MASKING)
# =====================================================================
def denoise_edge_preserving(gray: np.ndarray) -> np.ndarray:
    """
    Backend DIP: Gentle edge-preserving spatial filtering.
    Smooths flat paper grain without blurring thin text strokes.
    """
    return cv2.bilateralFilter(gray, d=5, sigmaColor=16, sigmaSpace=16)


def sharpen_unsharp_mask(img: np.ndarray, amount: float = 1.15, sigma: float = 1.0) -> np.ndarray:
    """
    Backend DIP: Spatial sharpening via Unsharp Masking.
    g(x, y) = f(x, y) + amount * (f(x, y) - GaussianBlur(f(x, y)))
    Restores crisp letter edges after geometric warping.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def remove_shadows_arithmetic(gray: np.ndarray, kernel_size: int = 25) -> np.ndarray:
    """
    Backend DIP: Arithmetic image subtraction.
    Estimates slow illumination/shadow map and divides/subtracts it out cleanly.
    """
    k = max(7, int(kernel_size) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_illumination = cv2.medianBlur(cv2.dilate(gray, se), k)

    # Division-based illumination normalization preserves sharp ink contrast better than raw subtraction
    bg_safe = np.maximum(bg_illumination.astype(np.float32), 1.0)
    normalized = (gray.astype(np.float32) / bg_safe) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def clean_paper_levels(gray: np.ndarray, black_pct: float = 0.5, white_pct: float = 92.0) -> np.ndarray:
    """
    Backend DIP: Piece-wise linear contrast stretching.
    Maps background paper cleanly to 255 (pure white) and deepens dark ink.
    """
    lo = float(np.percentile(gray, black_pct))
    hi = float(np.percentile(gray, white_pct))
    if hi - lo < 10.0:
        return gray
    stretched = ((gray.astype(np.float32) - lo) / (hi - lo)) * 255.0
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization_scratch(gray: np.ndarray) -> np.ndarray:
    """Backend DIP: From-scratch Histogram Equalization (PDF -> CDF -> LUT)."""
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist / float(gray.size))
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_min = cdf_masked.min()
    if 1.0 - cdf_min < 1e-9:
        return gray.copy()
    lut = np.clip(np.round(((cdf - cdf_min) / (1.0 - cdf_min)) * 255.0), 0, 255).astype(np.uint8)
    return lut[gray]


def gamma_transform(gray: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Backend DIP: Power-law (gamma) contrast transformation."""
    lut = np.array([np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)], dtype=np.uint8)
    return lut[gray]


# =====================================================================
# 4. LOGICAL OPERATIONS & 8-CONNECTED COMPONENT DUST REMOVAL
# =====================================================================
def clean_binary_connected_components(gray: np.ndarray, min_ink_area: int = 6) -> np.ndarray:
    """
    Backend DIP: Adaptive thresholding + Logical NOT + 8-connected component labeling.
    Removes isolated dust specks while keeping thin letters crisp.
    """
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
    )
    fg_mask = cv2.bitwise_not(binary)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    clean_fg = np.zeros_like(fg_mask)

    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_ink_area:
            clean_fg[labels == lbl] = 255

    return cv2.bitwise_not(clean_fg)


# =====================================================================
# 5. QUANTIZATION / BIT-PLANE REDUCTION & LSB TAMPER SEAL
# =====================================================================
def compact_bit_planes(img: np.ndarray, keep_bits: int = 4) -> np.ndarray:
    """Backend DIP: Keeps top `keep_bits` MSB planes for compact entropy/storage."""
    shift = 8 - int(np.clip(keep_bits, 1, 8))
    mask = (0xFF << shift) & 0xFF
    return (img & mask).astype(np.uint8)


SEAL_HEADER_BITS = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.uint8)


def embed_lsb_tamper_seal(img: np.ndarray) -> np.ndarray:
    """Backend DIP: Embeds a 272-bit SHA-256 authenticity seal in Bit Plane 0 (LSB)."""
    if img.size < 272:
        return img.copy()

    upper7 = img & 0xFE
    digest_bytes = np.frombuffer(hashlib.sha256(upper7.tobytes()).digest(), dtype=np.uint8)
    payload = np.concatenate([SEAL_HEADER_BITS, np.unpackbits(digest_bytes)])

    sealed_flat = upper7.ravel().copy()
    sealed_flat[: payload.size] = (sealed_flat[: payload.size] & 0xFE) | payload
    return sealed_flat.reshape(img.shape)


def verify_lsb_tamper_seal(img: np.ndarray) -> tuple[bool, str]:
    """Backend DIP: Verifies Bit Plane 0 SHA-256 signature against upper 7 bit-planes."""
    if img.size < 272:
        return False, "This file is too small to contain an authenticity seal."

    flat = img.ravel()
    extracted = flat[:272] & 1
    if not np.array_equal(extracted[:16], SEAL_HEADER_BITS):
        return False, "No valid DocScan protection seal found (file is unsealed or was re-compressed)."

    upper7 = img & 0xFE
    expected_bytes = np.frombuffer(hashlib.sha256(upper7.tobytes()).digest(), dtype=np.uint8)
    if np.array_equal(extracted[16:272], np.unpackbits(expected_bytes)):
        return True, "Verified Authentic — this document has not been edited since it was scanned."

    return False, "Warning: Tampering Detected — this document was altered after it was saved."


# =====================================================================
# 6. UNIFIED ONE-CLICK SCAN PIPELINE (Called by Frontend)
# =====================================================================
def scan_document(
    bgr_img: np.ndarray,
    corners: np.ndarray,
    rot_90_clockwise: int = 0,
    straighten_deg: float = 0.0,
    scan_style: str = "Auto Clean",
    remove_shadows: bool = True,
    compact_size: bool = False,
    protect_seal: bool = True,
) -> np.ndarray:
    """Runs the full classical DIP pipeline behind the scenes for razor-sharp scans."""
    # Step 1: Bicubic geometric crop + rotation + fine straighten
    page = perspective_rectify(bgr_img, corners)
    page = rotate_90_steps(page, rot_90_clockwise)
    page = affine_straighten(page, straighten_deg)

    # Step 2: Apply selected everyday scan style
    if scan_style == "Original Color":
        rgb = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
        result = sharpen_unsharp_mask(rgb, amount=0.8, sigma=1.0)

    else:
        gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        gray = denoise_edge_preserving(gray)

        if remove_shadows:
            gray = remove_shadows_arithmetic(gray, kernel_size=25)

        if scan_style == "Auto Clean":
            leveled = clean_paper_levels(gray, black_pct=0.5, white_pct=92.0)
            darkened = gamma_transform(leveled, gamma=1.25)
            result = sharpen_unsharp_mask(darkened, amount=1.2, sigma=1.0)

        elif scan_style == "Crisp Black & White":
            sharp = sharpen_unsharp_mask(gray, amount=1.1, sigma=1.0)
            result = clean_binary_connected_components(sharp, min_ink_area=6)

        elif scan_style == "Restore Faded Text":
            eq = histogram_equalization_scratch(gray)
            leveled = clean_paper_levels(gray, black_pct=0.5, white_pct=90.0)
            darkened = gamma_transform(leveled, gamma=1.9)
            blended = cv2.addWeighted(darkened, 0.78, eq, 0.22, 0)
            result = sharpen_unsharp_mask(blended, amount=1.35, sigma=1.0)
        else:
            result = sharpen_unsharp_mask(gray, amount=1.0, sigma=1.0)

    # Step 3: Optional compact storage via bit-plane reduction
    if compact_size:
        result = compact_bit_planes(result, keep_bits=4)

    # Step 4: Embed invisible authenticity seal in LSB (must be last step)
    if protect_seal:
        result = embed_lsb_tamper_seal(result)

    return result
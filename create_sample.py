import cv2
import numpy as np


def generate_sample_photo(output_path: str = "sample_document.jpg") -> None:
    # 1. Create a clean synthetic document (600x800)
    doc = np.full((800, 600, 3), 245, dtype=np.uint8)

    # Header & Body Text
    cv2.rectangle(doc, (35, 35), (565, 765), (60, 60, 60), 2)
    cv2.putText(doc, "OFFICIAL GRADE TRANSCRIPT", (95, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.line(doc, (60, 120), (540, 120), (40, 40, 40), 2)

    lines = [
        "Course: CEN 444 - Digital Image Processing",
        "Project: Smart Document Scanner & Verifier",
        "Date: December 2026",
        "",
        "Modules Verified:",
        "1. Sampling, Quantization & Weber Contrast",
        "2. Perspective & Affine Geometry",
        "3. Multi-Frame Averaging & Spatial Filters",
        "4. Arithmetic Shadow Subtraction",
        "5. Scratch Histogram Equalization",
        "6. 4/8-Connected Component Dust Removal",
        "7. Bit-Plane Packing & LSB Tamper Seal",
    ]
    y = 175
    for line in lines:
        cv2.putText(doc, line, (65, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 35, 35), 1, cv2.LINE_AA)
        y += 38

    # Circular Stamp
    cv2.circle(doc, (455, 650), 58, (160, 40, 40), 3)
    cv2.circle(doc, (455, 650), 48, (160, 40, 40), 1)
    cv2.putText(doc, "VERIFIED", (410, 656), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 40, 40), 2)

    # Signature Squiggle
    sig_pts = np.array(
        [[85, 665], [115, 635], [135, 675], [170, 625], [195, 668], [240, 645], [275, 660]],
        dtype=np.int32,
    )
    cv2.polylines(doc, [sig_pts], False, (30, 30, 120), 3, cv2.LINE_AA)
    cv2.putText(doc, "Authorized Signature", (85, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)

    # 2. Apply harsh diagonal shadow gradient across the page
    yy, xx = np.mgrid[0:800, 0:600]
    shadow = 0.42 + 0.58 * np.clip((xx * 0.7 + yy * 0.4) / 700.0, 0.0, 1.0)
    doc_shadowed = np.clip(doc.astype(np.float32) * shadow[:, :, None], 0, 255).astype(np.uint8)

    # 3. Warp page onto a dark wooden desk canvas (900x1000)
    canvas = np.full((950, 850, 3), (42, 38, 35), dtype=np.uint8)
    src = np.array([[0, 0], [599, 0], [599, 799], [0, 799]], dtype=np.float32)
    dst = np.array([[155, 95], [715, 145], [665, 865], [90, 815]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(doc_shadowed, M, (850, 950))
    mask = cv2.warpPerspective(np.full((800, 600), 255, dtype=np.uint8), M, (850, 950))

    canvas[mask > 0] = warped[mask > 0]

    # 4. Add realistic low-light phone sensor noise
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 7.5, canvas.shape)
    final_photo = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(output_path, final_photo)
    print(f"Created realistic test photo: {output_path}")


if __name__ == "__main__":
    generate_sample_photo()
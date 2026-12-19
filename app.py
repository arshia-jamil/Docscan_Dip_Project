import io
import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image

import dip_engine as dip

st.set_page_config(
    page_title="DocScan — Smart Document Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------
# CUSTOM MODERN UI STYLING
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Clean page spacing & hide default anchor links / footer */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    footer { visibility: hidden; }
    [data-testid="stHeaderActionElements"] { display: none; }

    /* Branded Hero Header */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #DBEAFE;
        margin: 0.25rem 0 0 0;
    }
    .hero-badges {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #F8FAFC;
        padding: 0.32rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* Modern Pill-Style Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #E2E8F0;
        padding: 0.35rem;
        border-radius: 12px;
        width: fit-content;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.45rem 1.25rem;
        font-weight: 600;
        color: #334155;
        background-color: transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Card Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }

    /* Section labels inside cards */
    .card-heading {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.4rem;
    }
    .meta-bar {
        display: flex;
        gap: 0.55rem;
        flex-wrap: wrap;
        margin-bottom: 0.85rem;
    }
    .meta-chip {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #E2E8F0;
        padding: 0.22rem 0.65rem;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .meta-chip-green {
        background: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }

    /* Verification Result Cards */
    .verify-pass {
        background: #ECFDF5;
        border: 1px solid #10B981;
        border-left: 6px solid #059669;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        color: #065F46;
        margin: 0.75rem 0 1.25rem 0;
    }
    .verify-fail {
        background: #FEF2F2;
        border: 1px solid #EF4444;
        border-left: 6px solid #DC2626;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        color: #991B1B;
        margin: 0.75rem 0 1.25rem 0;
    }
    .verify-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    /* Subtle Footer Credit */
    .app-footer {
        text-align: center;
        color: #64748B;
        font-size: 0.82rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# BRANDED HERO HEADER
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div>
            <div class="hero-title">📄 DocScan</div>
            <div class="hero-sub">Straighten photos, erase shadows, save crisp PDFs, and verify document authenticity.</div>
        </div>
        <div class="hero-badges">
            <span class="hero-pill">⚡ Instant Cleanup</span>
            <span class="hero-pill">🔒 Tamper-Proof PNG</span>
            <span class="hero-pill">🛡️ Private Processing</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_scan, tab_verify = st.tabs(["📸  Scan Document", "🛡️  Verify Authenticity"])

# =====================================================================
# TAB 1: STUDIO DOCUMENT SCANNER
# =====================================================================
with tab_scan:
    col_controls, col_preview = st.columns([1.05, 2.15], gap="large")

    # ---------------- LEFT PANEL: UPLOAD & CONTROLS ------------------
    with col_controls:
        with st.container(border=True):
            st.markdown('<div class="card-heading">1. Upload Document</div>', unsafe_allow_html=True)
            uploaded_files = st.file_uploader(
                "Drop a photo or pick multiple shots of the same page",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )

            bgr_images = []
            current_file_id = "sample"

            if uploaded_files:
                current_file_id = "_".join(f"{f.name}_{f.size}" for f in uploaded_files)
                for uf in uploaded_files:
                    raw = np.asarray(bytearray(uf.read()), dtype=np.uint8)
                    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    if img is not None:
                        bgr_images.append(img)
                if len(bgr_images) > 1:
                    st.caption(f"✨ {len(bgr_images)} burst photos combined for cleaner low-light detail.")
            elif os.path.exists("sample_document.jpg"):
                bgr_images.append(cv2.imread("sample_document.jpg"))
                st.caption("Showing sample document — upload your own photo above anytime.")
            else:
                st.warning("Upload a JPG or PNG photo above to start scanning.")
                st.stop()

            if st.session_state.get("last_file_id") != current_file_id:
                st.session_state.last_file_id = current_file_id
                st.session_state.rot_k = 0

            # Merge burst frames & keep high sharpness for phone photos
            bgr_raw = dip.average_burst_frames(bgr_images)
            max_dim = 1800
            h0, w0 = bgr_raw.shape[:2]
            if max(h0, w0) > max_dim:
                scale = max_dim / float(max(h0, w0))
                bgr_raw = cv2.resize(bgr_raw, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)

            H, W = bgr_raw.shape[:2]
            rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
            auto_corners, detected = dip.auto_detect_document(bgr_raw)
            corners = auto_corners.copy()

        with st.container(border=True):
            st.markdown('<div class="card-heading">2. Enhance & Adjust</div>', unsafe_allow_html=True)

            scan_style = st.selectbox(
                "Scan Style",
                ["Auto Clean", "Crisp Black & White", "Restore Faded Text", "Original Color"],
                index=0,
            )

            st.caption("Rotate Page")
            r1, r2, r3 = st.columns(3)
            if r1.button("↺ Left", use_container_width=True):
                st.session_state.rot_k = (st.session_state.rot_k - 1) % 4
            if r2.button("↻ Right", use_container_width=True):
                st.session_state.rot_k = (st.session_state.rot_k + 1) % 4
            if r3.button("Reset", use_container_width=True):
                st.session_state.rot_k = 0

            straighten_deg = st.slider("Straighten Tilt (°)", -15.0, 15.0, 0.0, 0.5)

            st.divider()
            remove_shadows = st.toggle(
                "Remove Shadows", value=True, disabled=(scan_style == "Original Color")
            )
            compact_size = st.toggle("Smaller File Size", value=False)
            protect_seal = st.toggle("Add Tamper Protection", value=True)

        with st.expander("✂️ Adjust Crop Borders Manually", expanded=not detected):
            if not detected:
                st.caption("Page border wasn't clear — fine-tune the 4 corners below.")
            else:
                st.caption("Auto-crop snapped to your page. Enable below only to tweak manually.")

            use_manual = st.checkbox("Enable manual corner sliders", value=not detected)
            if use_manual:
                labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
                for idx, name in enumerate(labels):
                    s1, s2 = st.columns(2)
                    corners[idx, 0] = s1.slider(f"{name} X", 0, W - 1, int(corners[idx, 0]), key=f"mx{idx}")
                    corners[idx, 1] = s2.slider(f"{name} Y", 0, H - 1, int(corners[idx, 1]), key=f"my{idx}")

    # Run backend DIP pipeline
    scanned_output = dip.scan_document(
        bgr_img=bgr_raw,
        corners=corners,
        rot_90_clockwise=st.session_state.rot_k,
        straighten_deg=straighten_deg,
        scan_style=scan_style,
        remove_shadows=remove_shadows,
        compact_size=compact_size,
        protect_seal=protect_seal,
    )

    # Prepare downloads
    pil_img = Image.fromarray(scanned_output)
    png_buf = io.BytesIO()
    pil_img.save(png_buf, format="PNG", optimize=True)
    png_bytes = png_buf.getvalue()

    pdf_buf = io.BytesIO()
    pil_img.save(pdf_buf, format="PDF", resolution=150.0)
    pdf_bytes = pdf_buf.getvalue()

    # ---------------- RIGHT PANEL: PREVIEW & EXPORT ------------------
    with col_preview:
        with st.container(border=True):
            top_l, top_r = st.columns([1.4, 1.0])
            with top_l:
                st.markdown('<div class="card-heading">Live Scan Preview</div>', unsafe_allow_html=True)
            with top_r:
                view_mode = st.radio(
                    "View Mode",
                    ["Side-by-Side", "Scanned Only"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

            out_h, out_w = scanned_output.shape[:2]
            seal_badge = (
                '<span class="meta-chip meta-chip-green">🔒 Tamper-Protected PNG</span>'
                if protect_seal
                else '<span class="meta-chip">🔓 Standard PNG</span>'
            )
            crop_badge = (
                '<span class="meta-chip meta-chip-green">✓ Auto-Cropped</span>'
                if detected
                else '<span class="meta-chip">✂️ Manual Crop</span>'
            )
            st.markdown(
                f"""
                <div class="meta-bar">
                    {crop_badge}
                    <span class="meta-chip">📐 {out_w} × {out_h} px</span>
                    <span class="meta-chip">🎨 {scan_style}</span>
                    {seal_badge}
                </div>
                """,
                unsafe_allow_html=True,
            )

            preview_orig = rgb_raw.copy()
            pts = corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(preview_orig, [pts], True, (37, 99, 235), 4)

            if view_mode == "Side-by-Side":
                p1, p2 = st.columns(2, gap="medium")
                with p1:
                    st.caption("Original Photo")
                    st.image(preview_orig, width="stretch")
                with p2:
                    st.caption("Scanned Output")
                    st.image(scanned_output, width="stretch")
            else:
                st.image(scanned_output, width="stretch")

            st.divider()
            dl1, dl2 = st.columns(2, gap="medium")
            dl1.download_button(
                label=f"⬇️ Download Protected PNG ({len(png_bytes) / 1024:.0f} KB)",
                data=png_bytes,
                file_name="docscan_output.png",
                mime="image/png",
                type="primary",
                width="stretch",
            )
            dl2.download_button(
                label=f"📄 Download Print-Ready PDF ({len(pdf_bytes) / 1024:.0f} KB)",
                data=pdf_bytes,
                file_name="docscan_output.pdf",
                mime="application/pdf",
                width="stretch",
            )

# =====================================================================
# TAB 2: AUTHENTICITY CHECKER
# =====================================================================
with tab_verify:
    _, center_col, _ = st.columns([0.5, 2.2, 0.5])
    with center_col:
        with st.container(border=True):
            st.markdown('<div class="card-heading">Verify Document Authenticity</div>', unsafe_allow_html=True)
            st.caption(
                "Upload any PNG downloaded from DocScan to confirm that not a single pixel has been edited since scanning."
            )

            verify_file = st.file_uploader(
                "Upload protected PNG scan",
                type=["png"],
                key="verify_png",
                label_visibility="collapsed",
            )

            if verify_file is not None:
                arr_check = np.array(Image.open(verify_file))
                is_authentic, message = dip.verify_lsb_tamper_seal(arr_check)

                if is_authentic:
                    st.markdown(
                        f"""
                        <div class="verify-pass">
                            <div class="verify-title">✅ Document Verified Authentic</div>
                            <div>{message}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="verify-fail">
                            <div class="verify-title">⚠️ Verification Failed</div>
                            <div>{message}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.image(arr_check, caption=verify_file.name, width="stretch")
            else:
                st.info("Tip: Save a scan as PNG from the Scan tab, then upload it here—or edit 1 pixel in Paint to see tamper detection catch it.")

st.markdown(
    '<div class="app-footer">DocScan • Smart Document Scanner & Tamper-Evident Archiver • Built with Classical Digital Image Processing</div>',
    unsafe_allow_html=True,
)
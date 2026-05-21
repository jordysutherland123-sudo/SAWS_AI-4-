import pathlib
import sys
from datetime import date, datetime, timedelta
import json

import streamlit as st
from streamlit_drawable_canvas import st_canvas

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from config import (
    ALLOWED_EXTENSIONS,
    CLASS_LABELS,
    DAYS_TO_KEEP,
    RADAR_ARCHIVE_ROOT,
    TIMELAPSE_OUTPUT,
    RADAR_SITES,
    DEFAULT_RADAR_SITE,
    ANNOTATIONS_FILE,
    STAFF_AUTH_CODE,
    STAFF_MAX_ATTEMPTS,
    STAFF_LOCK_MINUTES,
)
from scripts import ai_classifier, download_radar, radar_timelapse, radar_analysis, motion_predict, archive_manager


def get_archive_dates():
    dates = sorted([p.name for p in RADAR_ARCHIVE_ROOT.iterdir() if p.is_dir()], reverse=True)
    return dates[:DAYS_TO_KEEP]


def show_image_preview(image_path):
    st.image(str(image_path), caption=image_path.name, use_column_width=True)


def load_annotations():
    try:
        ANNOTATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        if ANNOTATIONS_FILE.exists():
            return json.loads(ANNOTATIONS_FILE.read_text())
    except Exception:
        pass
    return {"annotations": []}


def save_annotations(data):
    try:
        ANNOTATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
        ANNOTATIONS_FILE.write_text(json.dumps(data, indent=2))
        return True
    except Exception:
        return False


def setup_staff_session():
    if "staff_authenticated" not in st.session_state:
        st.session_state.staff_authenticated = False
    if "staff_attempts" not in st.session_state:
        st.session_state.staff_attempts = 0
    if "staff_locked_until" not in st.session_state:
        st.session_state.staff_locked_until = None
    if "staff_prompt_skipped" not in st.session_state:
        st.session_state.staff_prompt_skipped = False


def is_staff_locked_out():
    locked_until = st.session_state.get("staff_locked_until")
    if locked_until is None:
        return False
    return datetime.utcnow() < locked_until


def staff_lockout_message():
    locked_until = st.session_state.get("staff_locked_until")
    if not locked_until:
        return ""
    remaining = locked_until - datetime.utcnow()
    seconds = int(remaining.total_seconds())
    if seconds < 0:
        return ""
    minutes = seconds // 60
    seconds = seconds % 60
    return f"Too many failed attempts. Retry in {minutes}m {seconds}s."


def check_staff_code(code: str):
    if code.strip() == STAFF_AUTH_CODE:
        st.session_state.staff_authenticated = True
        st.session_state.staff_attempts = 0
        st.session_state.staff_locked_until = None
        st.session_state.staff_prompt_skipped = False
        return True
    st.session_state.staff_attempts += 1
    if st.session_state.staff_attempts >= STAFF_MAX_ATTEMPTS:
        st.session_state.staff_locked_until = datetime.utcnow() + timedelta(minutes=STAFF_LOCK_MINUTES)
        st.session_state.staff_attempts = 0
    return False


def show_staff_code_popup():
    with st.container():
        st.markdown("<div style='border: 3px solid red; padding: 16px; background:#fff5f5;'>", unsafe_allow_html=True)
        st.markdown("<h2 style='color:red; margin:0;'>Provide STAFF CODE! (IF APPLICABLE)</h2>", unsafe_allow_html=True)
        st.write("Enter the code to unlock weather warning and radar archive sections.")
        if is_staff_locked_out():
            st.error(staff_lockout_message())
        else:
            code_input = st.text_input("Staff code", value="", key="staff_code_input", type="default")
            if st.button("Submit staff code"):
                if check_staff_code(code_input):
                    st.success("Staff code accepted. Access granted.")
                else:
                    if is_staff_locked_out():
                        st.error(staff_lockout_message())
                    else:
                        remaining_attempts = STAFF_MAX_ATTEMPTS - st.session_state.staff_attempts
                        st.error(f"Incorrect staff code. {remaining_attempts} attempt(s) remaining.")
        if st.button("Continue without staff code"):
            st.session_state.staff_prompt_skipped = True
        st.markdown("</div>", unsafe_allow_html=True)


def main():
    setup_staff_session()

    st.set_page_config(page_title="Sydney Weather AI", layout="wide")
    st.title("Sydney Weather AI Dashboard")
    st.markdown("View radar archive, run heuristic AI analysis, predict motion, and add manual warnings/annotations.")

    if not st.session_state.staff_authenticated and not st.session_state.staff_prompt_skipped:
        show_staff_code_popup()
    elif is_staff_locked_out():
        show_staff_code_popup()

    authorized = st.session_state.staff_authenticated
    if authorized:
        st.success("Staff access granted. Weather warning and radar archive sections are enabled.")
    elif is_staff_locked_out():
        st.warning(staff_lockout_message())
    else:
        st.info("Normal radar mode. Staff-only warning and archive controls remain locked until correct code is entered.")

    with st.sidebar:
        st.header("Controls")
        site_idx = st.selectbox("Radar site", list(range(len(RADAR_SITES))), format_func=lambda i: RADAR_SITES[i]["label"], index=DEFAULT_RADAR_SITE)
        site = RADAR_SITES[site_idx]
        st.markdown(f"Live radar page: [{site['page_url']}]({site['page_url']})")

        if st.button("Download latest radar image"):
            try:
                download_radar.fetch_live_radar_from_page(site["page_url"], site["site_code"], RADAR_ARCHIVE_ROOT)
                st.success("Downloaded latest radar image to archive.")
                archive_manager.prune_old_archives(RADAR_ARCHIVE_ROOT, DAYS_TO_KEEP)
            except Exception as e:
                st.error(f"Failed to download radar: {e}")

        if authorized:
            if st.button("Build 7-day timelapse"):
                try:
                    radar_timelapse.build_timelapse(RADAR_ARCHIVE_ROOT, TIMELAPSE_OUTPUT)
                    st.success(f"Timelapse saved to {TIMELAPSE_OUTPUT}")
                except Exception as e:
                    st.error(str(e))

            if st.button("Prune old archive folders"):
                removed = archive_manager.prune_old_archives(RADAR_ARCHIVE_ROOT, DAYS_TO_KEEP)
                st.write("Removed:", removed)
        else:
            if st.button("Enter staff code"):
                st.session_state.staff_prompt_skipped = False
            st.info("Archive replay, timelapse, prune, and manual warning sections are staff-only.")

        st.markdown("---")
        st.markdown("### AI analysis & prediction")
        st.write("Run heuristic analysis or motion prediction on recent archive images.")

    col1, col2 = st.columns([2, 1])

    with col1:
        if authorized:
            st.subheader("Radar archive replay & analysis")
            dates = get_archive_dates()
            if dates:
                selected_date = st.selectbox("Choose archive day", dates)
                day_folder = RADAR_ARCHIVE_ROOT / selected_date
                image_files = sorted([p for p in day_folder.iterdir() if p.suffix.lower() in ALLOWED_EXTENSIONS])
                if image_files:
                    latest_path = image_files[-1]
                    show_image_preview(latest_path)

                    if st.button("Analyze latest image heuristically"):
                        with st.spinner("Analyzing image..."):
                            res = radar_analysis.analyze_image_file(latest_path)
                            st.write("Detections:", res["detections"])
                            st.image(res["overlay_image"], caption="Analysis overlay", use_column_width=True)

                    if st.button("Run motion prediction on last 8 images"):
                        with st.spinner("Computing motion predictions..."):
                            last_paths = image_files[-8:]
                            detections_per_frame = []
                            for p in last_paths:
                                a = radar_analysis.analyze_image_file(p)
                                detections_per_frame.append(a["detections"])
                            preds = motion_predict.predict_from_detections(last_paths, detections_per_frame, horizons_seconds=[300,600])
                            st.write(preds)
                else:
                    st.warning("No radar images found for this day yet.")
            else:
                st.info("No archive folders present. Use 'Download latest radar image' to seed archive.")

            st.markdown("---")
            st.subheader("Manual Annotations / Warnings")
            st.write("Draw boxes on the radar image and save warnings or notes. Use color for priority: red/yellow/blue.")

            annotations_store = load_annotations()
            uploaded = st.file_uploader("Upload radar image to annotate", type=[ext.strip('.') for ext in ALLOWED_EXTENSIONS])
            if uploaded is not None:
                img = None
                try:
                    from PIL import Image
                    img = Image.open(uploaded).convert("RGBA")
                except Exception:
                    img = None

                canvas_result = st_canvas(
                    fill_color="rgba(0,0,0,0)",
                    stroke_width=3,
                    stroke_color="#FF0000",
                    background_image=img,
                    update_streamlit=True,
                    height=600,
                    drawing_mode="rect",
                    key="canvas",
                )

                if canvas_result.json_data is not None:
                    objects = canvas_result.json_data.get("objects", [])
                    st.write("Drawn objects:", objects)
                    if st.button("Save drawn annotations"):
                        for obj in objects:
                            anno = {
                                "type": obj.get("type"),
                                "left": obj.get("left"),
                                "top": obj.get("top"),
                                "width": obj.get("width"),
                                "height": obj.get("height"),
                                "stroke": obj.get("stroke"),
                                "text": st.text_input("Annotation text", key=f"anno_text_{len(annotations_store['annotations'])}")
                            }
                            annotations_store["annotations"].append(anno)
                        save_annotations(annotations_store)
                        st.success("Annotations saved.")

            if annotations_store.get("annotations"):
                st.write("Existing annotations:")
                for i, a in enumerate(annotations_store["annotations"]):
                    st.write(i + 1, a)
        else:
            st.subheader("Restricted archive access")
            st.warning("Staff code is required to access radar archives, warning reports, and annotations.")
            if st.button("Try staff code again"):
                st.session_state.staff_prompt_skipped = False

    with col2:
        st.subheader("AI classification & upload")
        uploaded2 = st.file_uploader("Upload radar image for classification", type=[ext.strip('.') for ext in ALLOWED_EXTENSIONS], key="classify_upload")
        if uploaded2:
            with st.spinner("Running classifier..."):
                preds = ai_classifier.classify_uploaded_image(uploaded2, CLASS_LABELS)
                st.write(preds)
                st.image(uploaded2, use_column_width=True)

        st.markdown("---")
        st.write("Maintenance")
        if st.button("Show archive summary"):
            dates = get_archive_dates()
            st.write("Archive days:", dates)

    st.markdown("---")
    st.write("To extend heuristics, edit `scripts/radar_analysis.py` and `scripts/motion_predict.py`.")


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
if ROOT.name == "FINAL_SUBMISSION" and (ROOT.parent / "results" / "isic").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from lesion_crc import app_backend
from lesion_crc.utils.paths import DATA_ROOT

st.set_page_config(
    page_title="Lesion CRC | Research demonstration",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASETS = ("ISIC 2018", "BraTS 2020", "PH²")
RISK_TARGETS = {"2.5%": 0.025, "5%": 0.05, "10%": 0.10}
METHODS = (
    ("Fixed threshold", "Fixed 0.5"),
    ("Global CRC", "Global CRC"),
    ("Size-wise CRC", "Size-wise CRC"),
)


@st.cache_data(show_spinner=False, max_entries=12)
def get_samples(dataset: str, region: str) -> list[str]:
    return app_backend.available_samples(dataset, region)


@st.cache_data(show_spinner="Loading the cached case...", max_entries=8)
def get_sample(dataset: str, case_id: str, region: str) -> dict:
    return app_backend.load_sample(dataset, case_id, region)


@st.cache_data(show_spinner="Reading existing calibration records...", max_entries=18)
def get_thresholds(dataset: str, region: str, alpha: float) -> dict:
    return app_backend.calibration_thresholds(dataset, region, alpha)


@st.cache_resource(show_spinner="Loading and verifying the frozen SegFormer checkpoint...")
def get_skin_model():
    return app_backend.load_skin_model()


@st.cache_resource(show_spinner="Loading and verifying the frozen BraTS checkpoint...")
def get_brats_model():
    return app_backend.load_brats_model()


def _view_data(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    probability = np.asarray(data["probability"], dtype=np.float32)
    if probability.ndim == 3:
        index = int(data["slice_index"])
        probability_view = probability[:, :, index]
        image = np.asarray(data["image"])
        truth = data.get("truth")
        if truth is not None and np.asarray(truth).ndim == 3:
            truth = np.asarray(truth, dtype=bool)[:, :, index]
        elif truth is None:
            truth = data.get("truth_slice")
    else:
        probability_view = probability
        image = np.asarray(data["image"])
        truth = data.get("truth")
        if image.shape[:2] != probability_view.shape:
            image = cv2.resize(
                image,
                (probability_view.shape[1], probability_view.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.dtype != np.uint8:
        image = np.nan_to_num(image.astype(np.float32))
        low, high = np.percentile(image, [1, 99])
        image = np.round(
            np.clip((image - low) / max(float(high - low), 1e-8), 0, 1) * 255
        ).astype(np.uint8)
    if truth is not None:
        truth = np.asarray(truth, dtype=bool)
    return image, probability_view, truth


def _overlay(
    image: np.ndarray, prediction: np.ndarray, truth: np.ndarray | None
) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=bool)
    colors = np.zeros_like(image)
    if truth is None:
        colors[prediction] = (34, 197, 155)
        active = prediction
    else:
        truth = np.asarray(truth, dtype=bool)
        colors[prediction & truth] = (34, 197, 94)
        colors[prediction & ~truth] = (34, 211, 238)
        colors[~prediction & truth] = (248, 113, 113)
        active = prediction | truth
    result = image.copy()
    result[active] = (
        0.48 * result[active].astype(np.float32)
        + 0.52 * colors[active].astype(np.float32)
    ).astype(np.uint8)
    return result


def _metric_rows(
    truth: np.ndarray, predictions: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for key, label in METHODS:
        try:
            metrics = app_backend.segmentation_metrics(truth, predictions[key])
        except ValueError as error:
            st.info(f"Metrics unavailable for this mask: {error}")
            return pd.DataFrame()
        rows.append({"Method": label, **metrics})
    return pd.DataFrame(rows).rename(
        columns={
            "missed_area_pct": "Missed lesion (%)",
            "extra_background_pct": "Extra background (%)",
            "dice": "Dice",
            "iou": "IoU",
            "recall": "Recall",
            "area_ratio": "Predicted / true area",
        }
    )


def _visual_downloads(data, image, heatmap, truth, predictions, thresholds_by_method):
    """Export the displayed image plane with method labels and readable metrics."""
    panels = [("Input image", image), ("Model probability", heatmap)]
    if truth is not None:
        panels.append(("Expert reference mask", truth.astype(np.uint8) * 255))
    for key, label in METHODS:
        mask = predictions[key]
        if mask.ndim == 3:
            mask = mask[:, :, int(data["slice_index"])]
        panels.append((f"{label} | threshold {thresholds_by_method[key]:.3f}",
                       _overlay(image, mask, truth)))
    width, height = 420, 470
    sheet = Image.new("RGB", (width * 3, 100 + height * 2), "#F5F8FC")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 19)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 15), f"Lesion CRC | {data['case_id']}", fill="#172B4D", font=font)
    scope = "Displayed axial slice" if np.asarray(data["probability"]).ndim == 3 else data["scope"]
    draw.text((20, 45), f"{scope} | Research demonstration", fill="#172B4D", font=font)
    files = {}
    for i, (title, pixels) in enumerate(panels):
        full = Image.fromarray(pixels).convert("RGB")
        buffer = io.BytesIO()
        full.save(buffer, format="PNG")
        files[f"{i+1:02d}_{title.split(' |')[0].lower().replace(' ', '_')}.png"] = buffer.getvalue()
        full.thumbnail((400, 400))
        x, y = (i % 3) * width, 100 + (i // 3) * height
        draw.text((x + 12, y), title, fill="#172B4D", font=font)
        sheet.paste(full, (x + (width - full.width)//2, y + 36))
    preview = io.BytesIO()
    sheet.save(preview, format="PNG")
    files["comparison.png"] = preview.getvalue()
    files["README.txt"] = (
        "Lesion CRC research demonstration.\n" + scope + "\n"
        "Green: captured lesion. Cyan: extra background. Red: missed lesion.\n"
        "Without an expert mask, teal shows the prediction and accuracy is unavailable.\n"
        "Probability heatmap: blue = low score, red = high score.\n"
    ).encode("utf-8")
    visible_predictions = {key: value[:, :, int(data["slice_index"])] if value.ndim == 3 else value
                           for key, value in predictions.items()}
    for key, mask in visible_predictions.items():
        buffer = io.BytesIO()
        Image.fromarray(mask.astype(np.uint8)*255).save(buffer, format="PNG")
        files[key.lower().replace(" ", "_") + "_mask.png"] = buffer.getvalue()
    if truth is not None:
        files["displayed_image_metrics.csv"] = _metric_rows(truth, visible_predictions).to_csv(index=False).encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    return preview.getvalue(), archive.getvalue()


def _render_case(data: dict, thresholds: dict) -> None:
    probability = np.asarray(data["probability"], dtype=np.float32)
    predictions = app_backend.apply_thresholds(data, thresholds)
    image, probability_view, truth = _view_data(data)
    if truth is not None and truth.shape != probability_view.shape:
        st.warning("Ground-truth mask dimensions differ from the displayed prediction; metrics are hidden.")
        truth = None

    group = app_backend.size_group(float(data["proxy_fraction"]))
    st.caption(
        f"{data['scope']} · {data['dataset']} · {data.get('device', 'cached prediction')} "
        f"· selected risk target α={thresholds['alpha']:.1%}"
    )
    metric_columns = st.columns(3, border=True)
    metric_columns[0].metric("Estimated foreground", f"{data['proxy_fraction']:.2%}")
    metric_columns[1].metric("Predicted-size group", group.title())
    metric_columns[2].metric("Group calibration cases", str(thresholds["size_wise"][group]["n_cal"]))

    st.subheader("Image & reference" if truth is not None else "Image & model output")
    columns = st.columns(3 if truth is not None else 2, border=True)
    columns[0].image(image, caption="Input / FLAIR slice", alt="Input medical image")
    heatmap = cv2.applyColorMap(
        np.round(np.clip(probability_view, 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    columns[1].image(
        heatmap,
        caption="Pretrained-model probability map",
        alt="Pixel or voxel probability heatmap",
    )
    if truth is not None:
        columns[2].image(
            truth.astype(np.uint8) * 255,
            caption="Ground-truth mask",
            alt="Ground-truth lesion mask",
        )

    st.subheader("Compare masks")
    st.caption(":green[Green · captured lesion]　:blue[Cyan · extra background]　:red[Red · missed lesion]" if truth is not None else "Teal marks the predicted lesion.")
    display_columns = st.columns(3, border=True)
    thresholds_by_method = {
        "Fixed threshold": 0.5,
        "Global CRC": thresholds["global"]["threshold"],
        "Size-wise CRC": thresholds["size_wise"][group]["threshold"],
    }
    for column, (key, label) in zip(display_columns, METHODS):
        prediction = predictions[key]
        prediction_view = (
            prediction[:, :, int(data["slice_index"])]
            if prediction.ndim == 3
            else prediction
        )
        column.image(
            _overlay(image, prediction_view, truth),
            caption=f"{label} · t={thresholds_by_method[key]:.3f}",
            alt=f"Segmentation overlay using {label}",
        )

    rows = []
    for label, item in (
        ("Global CRC", thresholds["global"]),
        (f"Size-wise CRC · {group}", thresholds["size_wise"][group]),
    ):
        rows.append(
            {
                "Method": label,
                "Threshold": item["threshold"],
                "Calibration cases": item["n_cal"],
                "Corrected calibration risk": item["corrected_risk"],
                "Full-mask fallback": "Yes" if item["full_mask_fallback"] else "No",
            }
        )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        alt="Global and size-wise CRC thresholds from the existing calibration set",
    )
    if thresholds["size_wise"][group]["full_mask_fallback"]:
        st.warning(
            "This size group is too small to support a nontrivial threshold at the selected "
            "risk target; CRC applies its full-mask fallback."
        )

    truth_full = data.get("truth")
    if truth_full is not None:
        try:
            table = _metric_rows(np.asarray(truth_full, dtype=bool), predictions)
        except ValueError as error:
            st.info(f"Metrics unavailable: {error}")
        else:
            if not table.empty:
                st.subheader("Ground-truth evaluation")
                st.dataframe(table.round(4), hide_index=True, alt="Per-image or per-volume segmentation metrics")
                if data["scope"].startswith("cached mid-tumour"):
                    st.caption("BraTS cached-example metrics refer only to this displayed axial slice.")
                elif probability.ndim == 3:
                    st.caption("BraTS upload metrics are calculated over the full 3D volume.")
                else:
                    st.caption("Metrics compare the output with the supplied or dataset reference mask.")

    preview, images_zip = _visual_downloads(data, image, heatmap, truth, predictions, thresholds_by_method)
    with st.container(horizontal=True):
        st.download_button("Download comparison image", preview,
                           file_name=f"{data['case_id']}_comparison.png", mime="image/png",
                           icon=":material/image:", type="primary")
        st.download_button("Download images & metrics", images_zip,
                           file_name=f"{data['case_id']}_results.zip", mime="application/zip",
                           icon=":material/download:")
    if probability.ndim == 3:
        st.caption("PNG downloads show the displayed axial slice. Full-volume arrays are available under Research data.")
    with st.expander("Research data · raw numerical arrays"):
        st.caption("NPZ is a NumPy data file for analysis in Python.")
        try:
            archive = app_backend.download_archive(data, thresholds)
            st.download_button("Download raw arrays (NPZ)", archive,
                               file_name=f"{data['case_id']}_crc_results.npz",
                               mime="application/octet-stream")
        except (ValueError, KeyError) as error:
            st.error(f"Could not package the research data: {error}")


def _segmentation_page() -> None:
    st.title("Lesion segmentation")
    st.caption("Inspect a lesion, compare calibrated masks, and measure the tissue each method misses.")
    with st.sidebar:
        dataset = st.selectbox("Dataset", DATASETS, key="selected_dataset")
        region = "Whole Tumour"
        if dataset == "BraTS 2020":
            region = st.selectbox("BraTS region", ["Whole Tumour", "Tumour Core"])
        alpha_label = st.selectbox("Risk tolerance", tuple(RISK_TARGETS), index=1)
        alpha = RISK_TARGETS[alpha_label]
        source = st.radio("Input source", ["Existing sample", "Upload medical data"])
        st.caption("Risk tolerance controls the expected missed fraction under the paper’s assumptions.")

    try:
        thresholds = get_thresholds(dataset, region, alpha)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Existing calibration data could not be loaded: {error}")
        return

    data = None
    if source == "Existing sample":
        try:
            sample_ids = get_samples(dataset, region)
        except (FileNotFoundError, ValueError) as error:
            st.error(f"Existing sample index could not be loaded: {error}")
            return
        if not sample_ids:
            st.warning("No held-out examples are indexed for this dataset.")
            return
        case_id = st.selectbox("Held-out sample", sample_ids, help="Choose an existing case to explore its saved pretrained prediction.")
        try:
            data = get_sample(dataset, case_id, region)
        except (FileNotFoundError, ValueError) as error:
            st.error(f"Cached sample is unavailable: {error}")
            return
        data["device"] = "D: cached pretrained prediction"
    else:
        st.info(
            "Inference runs locally with the existing verified checkpoint. CUDA is used when "
            "available; CPU is the fallback. No prediction or metric is fabricated."
        )
        with st.form("upload_inference", border=True):
            image_file = None
            mri_files = []
            if dataset == "BraTS 2020":
                mri_files = st.file_uploader(
                    "BraTS modalities (four NIfTI files or a ZIP)",
                    type=["nii", "gz", "zip"],
                    accept_multiple_files=True,
                    help="Use filenames ending in _t1ce, _t1, _t2, and _flair.",
                )
            else:
                image_file = st.file_uploader(
                    "Upload one skin-lesion photo",
                    type=["jpg", "jpeg", "png", "bmp"],
                    key="dermoscopy_upload",
                    help="One photo is enough to generate the probability map and segmentation masks.",
                )
                st.caption("Upload your photo, then select Generate segmentation.")
            submitted = st.form_submit_button(
                "Generate segmentation",
                type="primary",
                icon=":material/neurology:",
            )

        if submitted:
            try:
                with st.spinner("Running the frozen pretrained model..."):
                    if dataset == "BraTS 2020":
                        if not mri_files:
                            raise ValueError("Select the four required BraTS modalities.")
                        payload = [(file.name, file.getvalue()) for file in mri_files]
                        data = app_backend.infer_brats(
                            payload, region=region, model=get_brats_model()
                        )
                    else:
                        if image_file is None:
                            raise ValueError("Select a dermoscopy image.")
                        data = app_backend.infer_dermoscopy(
                            image_file.getvalue(),
                            model=get_skin_model(),
                        )
                st.session_state["last_inference"] = {
                    "dataset": dataset,
                    "region": region,
                    "data": data,
                }
                st.success(f"Inference completed on {data['device']}.")
            except (
                FileNotFoundError,
                ValueError,
                RuntimeError,
                OSError,
                zipfile.BadZipFile,
            ) as error:
                st.error(f"Inference failed: {error}")

        previous = st.session_state.get("last_inference")
        if (
            data is None
            and previous is not None
            and previous["dataset"] == dataset
            and previous["region"] == region
        ):
            data = previous["data"]

    if data is not None:
        _render_case(data, thresholds)


@st.cache_data(show_spinner=False, max_entries=16)
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _research_page() -> None:
    st.title("Research results")
    st.caption("Results below are read from completed experiments; this page does not rerun them.")
    panels = st.tabs(['Held-out comparison', 'Calibration trade-off', 'Hospital shift', 'Figures', 'Paper'])
    with panels[0]:
        cohort_paths = (
            ("ISIC 2018", "isic"),
            ("PH²", "ph2"),
            ("BraTS 2020 · Whole Tumour", "brats_unseen"),
            ("BraTS 2020 · Tumour Core", "brats_tc"),
        )
        tables = []
        for cohort, folder in cohort_paths:
            path = ROOT / "results" / folder / "summary.csv"
            if path.is_file():
                frame = read_csv(str(path))
                overall = frame.loc[frame["grouping"] == "overall"].copy()
                if not overall.empty:
                    overall.insert(0, "Cohort", cohort)
                    tables.append(overall)
        if tables:
            frame = pd.concat(tables, ignore_index=True)
            columns = [
                "Cohort",
                "method",
                "n",
                "miss_pct",
                "extra_background_pct",
                "area_ratio",
                "dice",
                "iou",
            ]
            frame = frame[[name for name in columns if name in frame]]
            frame = frame.rename(
                columns={
                    "method": "Method",
                    "n": "Cases",
                    "miss_pct": "Missed lesion (%)",
                    "extra_background_pct": "Extra background (%)",
                    "area_ratio": "Predicted / true area",
                    "dice": "Dice",
                    "iou": "IoU",
                }
            )
            selected = st.selectbox("Evaluation cohort", frame["Cohort"].unique())
            frame = frame[frame["Cohort"] == selected]
            cards = st.columns(3, border=True)
            cards[0].metric("Held-out cases", int(frame["Cases"].iloc[0]))
            cards[1].metric("Compared methods", len(frame))
            cards[2].metric("Risk target", "5%")
            charts = st.columns(2, border=True)
            with charts[0]:
                st.markdown("**Missed lesion**")
                st.bar_chart(frame.set_index("Method")[["Missed lesion (%)"]], color="#14B8A6", horizontal=True)
            with charts[1]:
                st.markdown("**Extra background**")
                st.bar_chart(frame.set_index("Method")[["Extra background (%)"]], color="#F59E0B", horizontal=True)
            st.subheader("Method metrics")
            st.dataframe(
                frame.round(3),
                hide_index=True,
                alt="Completed held-out evaluation results across independent datasets",
            )
            st.download_button(
                "Download displayed results as CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="lesion_crc_held_out_results.csv",
                mime="text/csv",
            )
        else:
            st.warning("Aggregate result tables are not present in the project results folders.")


    with panels[1]:
        cost_dir = ROOT / "results" / "size_cost"
        if (cost_dir / "summary.csv").exists():
            st.subheader("The cost of a tighter guarantee")
            st.caption("Explore how risk tolerance and calibration count change extra predicted area.")
            cost = read_csv(str(cost_dir / "summary.csv"))
            left, right = st.columns(2)
            dataset = left.selectbox("Dataset / region", cost.dataset.unique())
            group = right.selectbox("Predicted-size group", ["small", "medium", "large"])
            selected = cost[(cost.dataset == dataset) & (cost.group == group)]
            plot = selected.pivot(index="n_k", columns="alpha", values="extra_background_pct")
            plot.columns = [f"α = {value:.1%}" for value in plot.columns]
            with st.container(border=True):
                st.line_chart(plot, x_label="Calibration cases in group", y_label="Extra background (%)")
            st.caption("100 overlapping subsamples with a fixed test cohort. These curves describe sensitivity; they are not confidence intervals.")
            st.dataframe(selected, hide_index=True)
            st.download_button("Download all cost results", (cost_dir / "summary.csv").read_bytes(), "size_cost.csv", icon=":material/download:")
            with st.expander("Weighted CRC assumptions"):
                st.write("Expected target risk is bounded by alpha plus the expected absolute error of the clipped likelihood ratio, under independent weight fitting and unchanged conditional labels. The hospital experiment has no certified estimate of this error.")
        else:
            st.info("Calibration-size analysis is unavailable.")

    with panels[2]:
        shift_path = ROOT / "results" / "hospital_shift" / "hospital_shift_summary.csv"
        if shift_path.is_file():
            shift = read_csv(str(shift_path))
            st.subheader("Named-institution shift analysis")
            columns = [
                "source_site",
                "target_site",
                "method",
                "n_source_cal",
                "n_target_test",
                "mean_miss_pct",
                "mean_extra_background_pct",
                "mean_ess_ratio",
                "mean_weight_clip_fraction",
            ]
            st.dataframe(
                shift[[column for column in columns if column in shift]].round(3),
                hide_index=True,
                alt="Completed cross-institution comparison with sample counts",
            )
            st.caption(
                "The named-site analysis is observational and confounded with dataset/acquisition. "
                "Estimated weighted CRC uses estimated and clipped ratios and does not have an exact guarantee."
            )


    with panels[3]:
        figure_paths = (
            ("1,000-split cross-dataset comparison", "results/figures/cross_dataset_resplit_comparison.png"),
            ("Finite-sample CRC correction", "results/figures/finite_sample_correction.png"),
            ("ISIC calibration and shift", "results/isic/figures/isic_ece_and_shift.png"),
            ("ISIC risk by tolerance", "results/isic/figures/isic_risk_vs_alpha.png"),
            ("ISIC size-stratified results", "results/isic/figures/isic_size_stratified_bars.png"),
            ("PH² reliability", "results/ph2/figures/ph2_reliability.png"),
            ("PH² size-stratified resplits", "results/ph2/figures/ph2_resplit_size_comparison.png"),
            ("Named-institution comparison", "results/hospital_shift/figures/hospital_shift_comparison.png"),
        )
        available_figures = [
            (caption, ROOT / relative)
            for caption, relative in figure_paths
            if (ROOT / relative).is_file()
        ]
        if available_figures:
            st.subheader("Existing experiment figures")
            for start in range(0, len(available_figures), 2):
                columns = st.columns(2)
                for column, (caption, path) in zip(columns, available_figures[start : start + 2]):
                    column.image(str(path), caption=caption, alt=caption)


    with panels[4]:
        paper_path = ROOT / "paper" / "build" / "main.pdf"
        if not paper_path.is_file():
            paper_path = ROOT / "Final_Research_Paper.pdf"
        if not paper_path.is_file():
            paper_path = ROOT / "FINAL_SUBMISSION" / "Final_Research_Paper.pdf"
        st.subheader("Eight-page IEEE research paper")
        if paper_path.is_file():
            pdf = paper_path.read_bytes()
            st.pdf(pdf, height=800, key="research_paper")
            st.download_button(
                "Download paper PDF",
                pdf,
                file_name="Final_Research_Paper.pdf",
                mime="application/pdf",
                icon=":material/download:",
            )
        else:
            st.info("The compiled paper PDF is not available in this checkout.")
        source_path = ROOT / "paper" / "main.tex"
        if source_path.is_file():
            st.download_button(
                "Download editable LaTeX source",
                source_path.read_bytes(),
                file_name="main.tex",
                mime="text/plain",
            )



def _about_page() -> None:
    st.title("About this demonstration")
    st.markdown(
        """
        This research interface applies **Conformal Risk Control (CRC)** thresholds to
        probabilities from frozen pretrained segmentation models. The segmentation
        networks are not retrained here. Calibration thresholds come from the project’s
        existing calibration records; uploaded files are processed locally.

        - **Global CRC** uses one calibrated threshold for the cohort.
        - **Size-wise CRC** selects a threshold from a predicted-size group determined
          without ground-truth labels.
        - **Fixed 0.5** is a baseline threshold, not a calibrated guarantee.

        The displayed risk target refers to expected missed-lesion fraction under the
        assumptions in the research paper. It is not a per-patient guarantee. A
        full-mask fallback may be selected when a calibration group is too small.
        """
    )
    provenance = ROOT / "docs" / "DATASET_PROVENANCE.md"
    if provenance.is_file():
        with st.expander("Dataset and model provenance"):
            st.markdown(provenance.read_text(encoding="utf-8"))
    st.info("Research demonstration only. Not a clinical diagnostic or treatment tool.")


with st.sidebar:
    st.markdown("## :material/biotech: Lesion CRC")
    st.caption("SEGMENTATION RESEARCH")
    st.divider()
    page = st.radio(
        "Navigation",
        ("Segmentation demo", "Research results", "Methods and provenance"),
        label_visibility="collapsed",
    )
    st.caption("Research demonstration · not for clinical use")
    st.divider()

if page == "Segmentation demo":
    _segmentation_page()
elif page == "Research results":
    _research_page()
else:
    _about_page()

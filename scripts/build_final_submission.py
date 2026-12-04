"""Assemble the deliverables without bundling datasets, weights, or prediction caches."""
from __future__ import annotations

import shutil
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "FINAL_SUBMISSION"
RESULT_DIRECTORIES = (
    "isic",
    "brats_unseen",
    "brats_tc",
    "ph2",
    "hospital_shift",
)
CASE_LEVEL_FILES = {
    "archive_collection_62.csv",
    "archive_collection_63.csv",
    "archive_collection_64.csv",
    "case_metrics.csv",
    "cases.csv",
    "excluded.csv",
    "independence_audit_cases.csv",
    "roles.csv",
}
ALLOWED_JSON = {
    "hospital_shift_audit.json",
    "independence_audit.json",
    "inference_audit.json",
    "protocol.json",
}
AGGREGATE_FIGURES = {
    "isic": {
        "isic_ece_and_shift.png",
        "isic_risk_vs_alpha.png",
        "isic_size_stratified_bars.png",
    },
    "brats_unseen": set(),
    "brats_tc": set(),
    "ph2": {
        "ph2_reliability.png",
        "ph2_resplit_size_comparison.png",
    },
    "hospital_shift": {"hospital_shift_comparison.png"},
}


def _copy_file(source: Path, relative_destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Required submission input is missing: {source}")
    target = DESTINATION / relative_destination
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _copy_tree(source: Path, relative_destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"Required submission directory is missing: {source}")
    shutil.copytree(
        source,
        DESTINATION / relative_destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", ".ipynb_checkpoints", "build_final_submission.py"
        ),
    )


def _copy_notebooks() -> None:
    for source in sorted((ROOT / "notebooks").rglob("*.ipynb")):
        relative = source.relative_to(ROOT)
        notebook = nbformat.read(source, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            case_visualization = (
                "ph2_qualitative_overlays.png" in cell.source
                or "isic_qualitative_grid.png" in cell.source
                or ('example["flair"]' in cell.source and "imshow" in cell.source)
            )
            if case_visualization:
                cell.outputs = []
                cell.execution_count = None
        target = DESTINATION / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, target)


def _copy_results() -> None:
    for directory in RESULT_DIRECTORIES:
        source_root = ROOT / "results" / directory
        if not source_root.is_dir():
            raise FileNotFoundError(f"Missing completed result directory: {source_root}")
        for source in source_root.rglob("*"):
            if not source.is_file():
                continue
            if source.name in CASE_LEVEL_FILES:
                continue
            if source.suffix.lower() == ".csv":
                pass
            elif source.suffix.lower() == ".json" and source.name in ALLOWED_JSON:
                pass
            elif source.suffix.lower() == ".png":
                if source.name not in AGGREGATE_FIGURES[directory]:
                    continue
            else:
                continue
            _copy_file(source, source.relative_to(ROOT))

    for source in (ROOT / "results" / "figures").glob("*.png"):
        _copy_file(source, source.relative_to(ROOT))


def _write_readme() -> None:
    readme = """# Final Submission

This folder contains the Streamlit research demonstration and launch guide, the IEEEtran conference paper PDF and editable LaTeX source, dataset notebooks, source package, scripts, model configurations, aggregate experimental CSVs and plots, provenance, requirements, final status, and viva notes.

Launch the local dashboard with `run_app.bat` on Windows or `python -m streamlit run app.py`. See `HOW_TO_RUN.md` for the external data/model requirements and supported inputs. The app is for research demonstration only, not clinical use.

## Reproducibility and data terms

Large datasets, pretrained weights, and prediction caches are intentionally not included. They are stored outside the project on D: during the experiments. Dataset terms may restrict redistribution of case-level imagery, so case-level segmentation figures and their notebook outputs are omitted; the notebooks retain code to generate them from locally accessed data. Aggregate risk, resplit, reliability, and calibration plots are retained.

The ISIC "Anonymous" attribution category is not a verified hospital; any attribution-proxy tables are labelled as exploratory and are not the named-institution result.

Install the project dependencies with `python -m pip install -e .`. Follow the root README and `docs/DATASET_PROVENANCE.md` for dataset access, external paths, exact model revisions, hashes, and reproducibility commands. The author block is marked as unavailable because no author names or affiliations were supplied.
"""
    target = DESTINATION / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(readme, encoding="utf-8")


def _sanitize_final_status() -> None:
    target = DESTINATION / "FINAL_STATUS.md"
    text = target.read_text(encoding="utf-8")
    text = text.replace(
        "[Project 1 (About this project).pdf](<docs/Project 1 (About this project).pdf>)",
        "the original project statement PDF supplied in the workspace",
    )
    target.write_text(text, encoding="utf-8")


def build() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for path in (
        "README.md",
        ".gitignore",
        "requirements.txt",
        "pyproject.toml",
        "app.py",
        "run_app.bat",
        "HOW_TO_RUN.md",
        ".streamlit/config.toml",
        "FINAL_STATUS.md",
        "VIVA_PREPARATION.md",
        "docs/DATASET_PROVENANCE.md",
        "paper/main.tex",
        "paper/references.bib",
        "paper/README.md",
        "scripts/build_paper_assets.py",
        "scripts/build_ph2_notebook.py",
    ):
        _copy_file(ROOT / path, Path(path))

    _copy_tree(ROOT / "src" / "lesion_crc", Path("src") / "lesion_crc")
    _copy_tree(ROOT / "configs", Path("configs"))
    _copy_tree(ROOT / "scripts", Path("scripts"))
    _copy_tree(ROOT / "tests", Path("tests"))
    _copy_notebooks()
    _copy_results()
    _copy_tree(ROOT / "results" / "size_cost", Path("results") / "size_cost")

    final_pdf = ROOT / "paper" / "build" / "main.pdf"
    if final_pdf.is_file():
        _copy_file(final_pdf, Path("Final_Research_Paper.pdf"))
    elif not (DESTINATION / "Final_Research_Paper.pdf").is_file():
        raise FileNotFoundError(f"Compiled research paper PDF is missing: {final_pdf}")
    _sanitize_final_status()
    _write_readme()
    print(f"Assembled submission at {DESTINATION}")


if __name__ == "__main__":
    build()

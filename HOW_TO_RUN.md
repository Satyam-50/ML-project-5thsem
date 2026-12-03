# Running the Lesion CRC demonstration

This is a local research demonstration, not a clinical diagnostic tool.

## 1. Prepare data and model files

The app reuses the project’s existing calibration records, cached predictions, and
verified pretrained checkpoints. Those large files are not included in the repository.
On the original workstation, they are under `D:\cs1503-data`. If your files are
elsewhere, set `LESION_CRC_DATA_ROOT` to that directory before launching.

## 2. Install dependencies

From the project directory, run:

```powershell
python -m pip install -r requirements.txt
```

For GPU inference, use a PyTorch installation compatible with your NVIDIA driver.
The app selects CUDA when available and falls back to CPU. `run_app.bat` prefers the
existing environment at `%LESION_CRC_DATA_ROOT%\crc-cuda-venv`; otherwise, it uses
`python` from `PATH`.

## 3. Launch

Double-click `run_app.bat`, or run:

```powershell
python -m streamlit run app.py
```

Open the local address printed by Streamlit (normally `http://localhost:8501`).
Use the settings menu to switch between the supplied light and dark themes.

## App features

- **Existing sample:** select a held-out ISIC 2018, PH², or BraTS 2020 case. BraTS
  samples are displayed as cached axial slices; their displayed metrics are slice-level.
- **Upload dermoscopy:** upload one JPG, PNG, or BMP image. An optional binary mask
  must have the same dimensions.
- **Upload BraTS:** provide four aligned NIfTI files named with `_t1ce`, `_t1`, `_t2`,
  and `_flair` suffixes, or one ZIP containing them. An optional `_seg` file enables
  full-volume metrics. All volumes must share a registered voxel grid and affine.
- Compare fixed threshold 0.5, Global CRC, and Size-wise CRC at supported risk targets
  2.5%, 5%, and 10%. Calibration uses the pre-existing calibration cohort.
- Inspect completed experiment tables, figures, hospital-shift results, and the paper.
- Download probability maps, masks, and metadata as a compressed NPZ file.

Uploaded images are not written into the project’s dataset or prediction-cache folders.
Do not use the interface or its outputs to diagnose or treat patients.

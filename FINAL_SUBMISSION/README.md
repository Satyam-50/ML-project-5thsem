# Final Submission

This folder contains the Streamlit research demonstration and launch guide, the IEEEtran conference paper PDF and editable LaTeX source, dataset notebooks, source package, scripts, model configurations, aggregate experimental CSVs and plots, provenance, requirements, final status, and viva notes.

Launch the local dashboard with `run_app.bat` on Windows or `python -m streamlit run app.py`. See `HOW_TO_RUN.md` for the external data/model requirements and supported inputs. The app is for research demonstration only, not clinical use.

## Reproducibility and data terms

Large datasets, pretrained weights, and prediction caches are intentionally not included. They are stored outside the project on D: during the experiments. Dataset terms may restrict redistribution of case-level imagery, so case-level segmentation figures and their notebook outputs are omitted; the notebooks retain code to generate them from locally accessed data. Aggregate risk, resplit, reliability, and calibration plots are retained.

The ISIC "Anonymous" attribution category is not a verified hospital; any attribution-proxy tables are labelled as exploratory and are not the named-institution result.

Install the project dependencies with `python -m pip install -e .`. Follow the root README and `docs/DATASET_PROVENANCE.md` for dataset access, external paths, exact model revisions, hashes, and reproducibility commands. The author block is marked as unavailable because no author names or affiliations were supplied.

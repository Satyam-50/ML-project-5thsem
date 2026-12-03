# Manuscript

`main.tex` is authored with the official IEEEtran conference document class; `references.bib` contains the cited sources. Compile from this directory with Tectonic:

```powershell
$env:TECTONIC_CACHE_DIR = "D:\cs1503-data\tex-cache"
tectonic -X compile --keep-logs --keep-intermediates --outdir .\build .\main.tex
```

The manuscript uses figures generated from the repository's result CSVs. The author block is intentionally explicit because no author names or affiliations were supplied. The PH² image-overlap screening found zero exact matches and zero pHash candidates within Hamming distance 4; this reduces, but does not eliminate, duplicate risk.

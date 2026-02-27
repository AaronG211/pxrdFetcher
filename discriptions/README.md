# PXRD graph detection + graph crop

This project currently has three executable steps:

1. `detect_pxrd.py`
   - Detect which pages contain PXRD graphs.
   - Save page indices to `pagesWithGraphs.csv`.
   - Export those pages to `graphs/*.pdf`.

2. `crop_pxrd_graphs.py`
   - For each page in `graphs/*.pdf`, use OpenAI Vision to locate one or more PXRD graph regions.
   - Merge multi-pass AI detections by consensus for higher localization stability.
   - Apply CV refinement (anti-clipping, anchor guardrails, edge-touch QA retries).
   - Auto-split tall multi-panel boxes into separate graph crops.
   - Crop each graph to standalone PNGs in `graph_crops/`.
   - Save per-crop and per-PDF metadata JSON files.

3. `web_app.py` (Streamlit)
   - Upload one or more academic PDFs.
   - Visualize 4-stage workflow: detect pages -> crop graphs -> redigitalize -> replot.
   - Export CSV/plots/intermediate artifacts and one-click ZIP.
   - Support manual axis calibration (x/y min/max) when auto axis detection fails.

## Setup

1. **Environment**

   Copy the example env and add your OpenAI API key:

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set:

   - `OPENAI_API_KEY` – your OpenAI API key (required)
   - `OPENAI_MODEL` – optional; used by both scripts (any vision-capable model)

2. **Dependencies**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

   Note: `crop_pxrd_graphs.py` uses `numpy` + `opencv-python` for CV boundary refinement.

## Usage

### Step 1: detect pages with PXRD

Put PDFs in the `pdfs/` folder, then run:

```bash
python detect_pxrd.py
```

The script will:

1. Ensure `pagesWithGraphs.csv` has one row per PDF in `pdfs/` with a `pages` column (initially `-1`).
2. For each PDF, render each page to an image and ask the vision model whether it contains a PXRD pattern.
3. Update the CSV: `pages` is either a comma-separated list of 1-based page numbers where PXRD was detected, or `-1` if none.

### Step 2: crop individual PXRD graphs from graph pages

After `graphs/*.pdf` are generated, run:

```bash
python crop_pxrd_graphs.py
```

This creates:

- `graph_crops/<graph_pdf_stem>/page_<n>_graph_<k>.png`
- `graph_crops/<graph_pdf_stem>/page_<n>_graph_<k>.json`
- `graph_crops/<graph_pdf_stem>/manifest.json`

Optional debug mode (no API calls, crop full page per page):

```bash
python crop_pxrd_graphs.py --skip-vision
```

Recommended quick quality test on a small sample:

```bash
python crop_pxrd_graphs.py --max-pdfs 1 --max-pages 1 --save-debug-boxes --consensus-passes 3 --panel-split
```

This will also save `page_<n>_debug_boxes.png` overlay files (AI boxes in red, final refined boxes in green).

Disable panel split if needed:

```bash
python crop_pxrd_graphs.py --no-panel-split
```

### Web app: end-to-end workflow

Run:

```bash
./start_web_app.sh
```

The launcher script guarantees dependencies are present in `.venv` before Streamlit starts.
If dependencies are still missing, `web_app.py` now shows a clear install command instead of crashing with `ModuleNotFoundError`.

Web flow:

1. Upload 1~10 PDFs.
2. Stage-1 detects pages containing PXRD graphs.
3. Stage-2 crops each graph from detected pages.
4. Stage-3 redigitalizes curves into CSV with columns:
   - `curve_id,two_theta,intensity_raw,intensity_smooth,intensity_baseline_corrected,x_pixel,y_pixel`
5. Stage-4 replots PXRD from digitized data.

For each run, outputs are written to:

```text
.runs/<run_id>/
  inputs/
  detected_pages/
  detected_pages/graph_pages/
  graph_crops/
  digitized_data/
  replots/
  qa/
  manifest.json
  artifacts.zip
```

If a graph fails axis detection, use manual calibration in UI by entering:

- `x_min`, `x_max`
- `y_min`, `y_max`

Then rerun only that graph's digitization from the UI.

## CSV format

| Column | Description |
|--------|-------------|
| `pdf`  | Path to the PDF under the project (e.g. `pdfs/10.1002_adfm.201002517.pdf`) |
| `pages`| Comma-separated page numbers with PXRD, or `-1` if none |

Example:

```text
pdf,pages
pdfs/10.1002_adfm.201002517.pdf,-1
pdfs/10.1002_adfm.201002529.pdf,"3,5"
```

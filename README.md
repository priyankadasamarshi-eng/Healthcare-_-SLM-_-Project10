# Healthcare SLM Assignment — Reproducible starter project

This repository implements a research prototype for:
1. Contextual clinical abbreviation expansion (Task 1).
2. Simplification of clinician-written discharge instructions (Task 2).

**Safety boundary:** documentation transformation only. It must not diagnose,
recommend treatment, calculate doses, check interactions, or change medication
instructions. A clinician must review every output. Never use real patient data.

## Recommended environment
Use Google Colab or Kaggle with a GPU. In Colab choose Runtime → Change runtime
type → T4 GPU (if available). Check `nvidia-smi`. The 0.5B model is the starting
model. The 7B baseline may not fit on a free 8 GB GPU; run it separately on a
larger machine or report that limitation honestly.

## Step-by-step

1. Upload/unzip this project in Colab, then `cd` into the project folder.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download a manageable MeDAL subset: `python prepare_medal.py --max_rows 20000`.
   The script attempts to load `McGill-NLP/medal`; check its dataset card and
   licence/terms before using it. Record the actual download date and terms.
4. Create `data/indian_abbrev_100.csv` with 100 manually labelled, synthetic or
   public-reference-derived examples. Fill every row and have labels reviewed.
   Do not invent uncertain meanings. Use a separate held-out test split.
5. For Task 2, obtain MTSamples from its legitimate public source, inspect its
   terms, and place a permitted, de-identified sample CSV at
   `data/mtsamples.csv`. The script expects columns `source_text` and
   `simple_english`; optionally `simple_hindi`. Do not use any real patient
   records. If the source file does not have these columns, create a reviewed
   annotation CSV from permitted samples.
6. Run `python prepare_task2.py` to make training/validation JSONL files.
7. Run `python train.py --task abbreviation` and then
   `python train.py --task simplify`. Training requires a CUDA GPU.
8. Run `python evaluate_abbrev.py`, `python evaluate_indian.py`, and `python evaluate_simplify.py`.
9. Run `python inference.py` for a local demo.
10. Review failures, manually label error categories, and write measured results
    into your report. Do not claim results until scripts have actually run.

## Files
- `prepare_medal.py`: MeDAL download and conversion.
- `make_custom_template.py`: creates a 100-row annotation template.
- `prepare_task2.py`: prepares instruction simplification pairs.
- `train.py`: LoRA/QLoRA supervised fine-tuning.
- `evaluate_abbrev.py`: exact-match accuracy and rule baseline.
- `evaluate_indian.py`: exact-match evaluation on your reviewed 100-item Indian set.\n- `evaluate_simplify.py`: readability, numeric preservation, omission proxy.
- `inference.py`: offline local inference with safety checks.
- `benchmark.py`: records memory, latency and CPU token throughput.
- `data/`: generated data and your licensed datasets.

## Important limitations
MeDAL has a complex dataset schema and its Hugging Face loader may require
dataset-specific loading support. Inspect the downloaded example rows and adapt
the column mapping if necessary. The project intentionally does not fabricate
the 100 Indian test labels or clinical paraphrases. Those require sourced,
reviewed annotation. A high readability score does not establish clinical safety.
The numeric-preservation and omission checks are screening metrics, not clinical
validation.

## Dataset log
Record for each source: exact name/version, download date, URL, licence/terms,
split, number of rows, preprocessing, and any access conditions. The MeDAL
Hugging Face card currently lists its licence as unknown; resolve this before
redistribution or training. MTSamples terms must also be checked independently.

# SauDial Game Localization CAT

Prototype CAT (Computer-Assisted Translation) system for game localization into Arabic, using the **SauDial** dataset as translation memory (TM), semantic + metadata-aware retrieval, a pretrained EN→AR NMT model (OPUS‑MT or similar), and an optional GPT‑style LLM post‑editing layer.

The project supports three experimental modes:

- `baseline` — NMT only, with semantic retrieval for analysis but no metadata contribution.
- `proposed_nmt` — TM + NMT + metadata-aware retrieval (dialect/scenario/game type/tone/age rating).
- `proposed_llm` — TM + NMT + metadata with prompt-based LLM post‑editing (hybrid CAT/RAG mode).

---

## 1. Project Structure

Layout:

```text
project/
├── config.py
├── models.py
├── database.py
├── etl_saudial.py
├── retrieval.py
├── nmt_llm.py
├── main.py                  # FastAPI backend
├── streamlit_app.py         # original demo app
├── streamlit_app_corrected.py  # updated demo with editable translations
├── experiments/
│   ├── run_experiments_split.py  # concept-based split, Recall@k/MRR experiment
│   └── run_experiments.py        # fixed DB split, realistic experiment
├── SauDial-Dataset.xlsx
└── saudial.db
```

Core files:

- `etl_saudial.py` — imports SauDial from `SauDial-Dataset.xlsx` into `saudial.db` and applies a **concept-based train/val/test split** (all rows with the same `ConceptID` stay in one split).
- `database.py` — provides `load_segments_by_split("train"|"val"|"test")` for the backend and experiments.
- `retrieval.py` — semantic + metadata-aware TM retrieval and scoring.
- `nmt_llm.py` — translation logic for `baseline`, `proposed_nmt`, `proposed_llm`.
- `main.py` — FastAPI backend exposing the translation API and TM export.
- `streamlit_app_corrected.py` — Streamlit CAT frontend with mode selection, file import, editable suggested translation, approval and CSV logging.
- `experiments/run_experiments_split.py` — offline experiment #1 with concept-based split and metrics Recall@5, MRR, BLEU/chrF/BERTScore.
- `experiments/run_experiments.py` — offline experiment #2 on fixed DB split (70/15/15, no concept overlap) with alternative retrieval metrics and MT metrics.

---

## 2. Dataset

The system uses **SauDial-Dataset.xlsx**, which contains English game dialogue, Modern Standard Arabic (MSA) translations, Saudi dialect translations, and rich metadata:

- `ConceptID`, `SegmentID`
- `Dialect` (Hijazi, Najdi, Eastern, Southern)
- `Scenario` (game narrative context)
- `Game Type` (e.g., Puzzle, Action)
- `Tone` (e.g., Mysterious, Excited)
- `Age Rating` (e.g., 12, 16)
- `English Text`
- `MSA Translation`
- `Dialect Translation`
- `Context and Rating`
- `Dialect Notes`
- `Localization Difficulty`
- `In-Game Context`

The ETL pipeline performs a concept-based split and then stores the split in the database as:

- `train` — 70% of segments
- `val` — 15%
- `test` — 15%

All segments with the same `ConceptID` are kept in the same split to reduce train/test leakage and provide more realistic evaluation of TM‑based and LLM‑based modes.

---

## 3. Backend Overview (`main.py`)

The FastAPI backend exposes the following endpoints:

### `POST /suggest_translation`

Returns a translation suggestion and the top retrieved SauDial segments.

Runtime mode selection via `mode` query parameter:

```text
/suggest_translation?mode=baseline
/suggest_translation?mode=proposed_nmt
/suggest_translation?mode=proposed_llm
```

Request body:

```json
{
  "source_text": "Rev up your engines!",
  "target_language": "msa",
  "dialect": "Najdi",
  "scenario": "Holographic Desert Racing",
  "game_type": "Action",
  "tone": "Excited",
  "age_rating": 12
}
```

Response (simplified):

```json
{
  "proposed_translation": "...",
  "retrieved_segments": [
    {
      "score": 0.89,
      "dialect": "Najdi",
      "scenario": "Desert Racing Tutorial",
      "game_type": "Action",
      "tone": "Excited",
      "age_rating": 12,
      "english_text": "...",
      "msa_translation": "...",
      "dialect_translation": "..."
    }
  ],
      "model_used": "proposed_llm (max_cosine=0.742)"
}
```

### `GET /available_modes`

Returns available experimental modes and labels used by the Streamlit UI.

### `GET /export_tm_csv?split=train`

Exports the SauDial translation memory (for the specified split `train`/`val`/`test`) as CSV.

### `GET /health`

Returns a basic status response (`{"status": "ok"}`) used for health checks.

---

## 4. Experimental Modes

### 4.1 `baseline`

- EN→AR NMT (OPUS‑MT or similar), used as a strong general baseline.
- Retrieval is used only for analysis and UI display; metadata contribution is disabled in the ranking.
- Suggested translation is based on NMT output without TM injection or LLM post‑editing.

### 4.2 `proposed_nmt`

- TM + NMT + **metadata-aware retrieval**.
- Retrieval score combines:
  - semantic similarity (embedding cosine),
  - fuzzy similarity (near‑exact text matches),
  - metadata alignment (dialect, scenario, game type, tone, age rating).
- When the retrieved segment is an exact or near‑exact match, the system can return the TM translation or strongly bias towards it (memory‑first behaviour).
- Designed to support future incremental adaptation on approved translations (e.g., adjusting weights or fine‑tuning a specialized NMT).

### 4.3 `proposed_llm`

- TM + NMT + metadata with **LLM post‑editing**.
- NMT first produces an EN→MSA or EN→dialect draft.
- The LLM receives:
  - the English source,
  - the raw NMT output,
  - top‑k SauDial examples (English + MSA/dialect translations + metadata),
  - requested metadata (dialect, scenario, tone, age rating).
- It returns a refined translation that aims to preserve meaning while adapting style, terminology and dialect according to the game context.
- Currently used in prompt‑based inference mode; parameter‑efficient fine‑tuning (LoRA/PEFT) is left for future work.

---

## 5. Retrieval Logic (`retrieval.py`)

Each English SauDial segment is encoded into a sentence embedding using a multilingual Transformer model. For a query segment `q` and TM segment `d_i`, we compute:

- **Cosine similarity**:

> cosine(q, d_i) = (e_q · e_i) / ( ||e_q|| * ||e_i|| )

- **Fuzzy similarity** (normalized edit distance):

> fuzzy(q, d_i) = 1 - edit_distance(q, d_i) / max( |q|, |d_i| )

- **Metadata match** (normalized count of matching fields):

> meta_match(q, d_i) = (1 / N_fields) * sum over k of I( m_{q,k} ≈ m_{i,k} )

The combined retrieval score is:

> score(q, d_i) = w_cos * cosine(q, d_i)
>                 + w_meta * meta_match(q, d_i)
>                 + w_fuzzy * fuzzy(q, d_i)

where the weights depend on the mode (baseline, proposed_nmt, proposed_llm).

In `baseline`, metadata and fuzzy contributions are effectively disabled (pure cosine). In `proposed_nmt` and `proposed_llm`, metadata and fuzzy scores steer the retriever towards segments that match the requested dialect, scenario, game type, tone and age rating, even when exact concept matches do not exist.

---

## 6. Streamlit Demo (`streamlit_app_corrected.py`)

The updated Streamlit frontend provides an interactive CAT demo with editable suggestions and approval logging.

### Key Features

#### Mode selection

- Sidebar allows choosing `baseline`, `proposed_nmt`, or `proposed_llm`.
- The selected mode is sent to FastAPI as `?mode=...`, so a single UI demonstrates all three regimes.

#### File import

Supported formats:

- `.txt` — file content is loaded into the **Source text (English)** field.
- `.csv` / `.xlsx` — table preview of the first rows, with a number input to select a row index.

When the uploaded table contains SauDial‑style columns (English Text, Dialect, Scenario, Game Type, Tone, Age Rating), clicking **Load selected row** auto‑fills:

- source text,
- dialect,
- scenario,
- game type,
- tone,
- age rating in the input form.

#### Translation suggestion

1. The user types or imports an English dialogue line and sets target language (`msa`, `dialect`) and metadata fields.
2. Clicking **Suggest translation** calls `/suggest_translation` with the selected mode.
3. The app:
   - stores the last payload and response in `st.session_state`,
   - displays the proposed translation,
   - fills an editable text area with the suggested translation,
   - shows top‑k retrieved SauDial segments in a table (Score, Dialect, Scenario, Game Type, Tone, Age, English, MSA, Dialect Translation).

#### Editing and download

- The suggested translation is fully editable.
- A **Reset to suggested translation** button restores the last model output to the editor.
- A **Download edited translation** button saves the current edited text as `edited_translation.txt`.

#### Approval and logging

- The **Approval** section lets the user approve the current edited translation.
- On approval, the app writes a row to `approved_translations.csv` with:
  - source_text,
  - target_language,
  - dialect,
  - scenario,
  - game_type,
  - tone,
  - age_rating,
  - mode,
  - suggested_translation,
  - approved_translation.
- This file acts as a simple feedback log, suitable for future incremental adaptation or manual analysis of post‑edits.

#### TM export

The sidebar includes a TM export section that calls the backend `/export_tm_csv`. The exported CSV (e.g. `SauDial_TM_all.csv`) can be downloaded for inspection or external analysis.

---

## 7. How to Run

### Step 1 — Install dependencies

Core:

```bash
pip install fastapi uvicorn sqlalchemy pandas scikit-learn             sentence-transformers transformers streamlit requests openpyxl
```

Experiments:

```bash
pip install sacrebleu bert-score
```

### Step 2 — Import SauDial into the database

```bash
python etl_saudial.py
```

This reads `SauDial-Dataset.xlsx`, applies the 70/15/15 concept-based split, and populates `saudial.db` with train/val/test segments.

### Step 3 — Start the FastAPI backend

```bash
uvicorn main:app --reload --port 8000
```

Backend base URL: `http://localhost:8000`.

### Step 4 — Start the Streamlit CAT demo

```bash
streamlit run streamlit_app_corrected.py
```

Default UI URL: `http://localhost:8501`.

---

## 8. Experimental Scripts

### 8.1 `experiments/run_experiments_split.py` — Concept-based experiment

This script runs **Experiment 1** directly on `SauDial-Dataset.xlsx`:

- Performs a concept-based train/test split (70%/30%) at `ConceptID` level.
- Builds `SauDialSegment` objects from the DataFrame.
- Constructs a local `SauDialRetriever` over train segments.
- Computes classical retrieval metrics:
  - `recall@5` — share of test segments whose matching concept/segment is in top‑5.
  - `mrr` — mean reciprocal rank.
- Calls the backend for each test segment and computes MT metrics:
  - BLEU, chrF, BERTScore for MSA and dialect translations.
- Saves results per mode (baseline, proposed_nmt, proposed_llm) to `experiment_results.csv` and `experiment_results.json`.

This experiment demonstrates the upper bound behaviour when train and test share concept IDs (ideal TM match).

### 8.2 `experiments/run_experiments.py` — Realistic split experiment

This script runs **Experiment 2** on the fixed DB split:

- Loads train and test segments from `saudial.db` via `load_segments_by_split("train")` and `"test"`.
- Checks concept overlap with `debug_split_overlap`; in the realistic setting there is no overlap, so exact-match metrics (Recall@k, MRR) are not applicable.
- Uses `SauDialRetriever(train_segments)` and computes alternative retrieval metrics:
  - `avg_score_top1`, `avg_score_top5`,
  - `avg_max_cosine`,
  - `metadata_match@5`, `dialect_match@5`, `scenario_match@5`.
- Evaluates MT for MSA and dialect via `/suggest_translation`, with BLEU, chrF, BERTScore.
- Limits the number of segments for LLM mode if needed (`max_segments_llm`).
- Writes per‑mode metrics into `experiment_results.csv` and `experiment_results.json`.

This experiment reflects a more realistic scenario, where test concepts are unseen and TM provides only approximate matches.

---

## 9. Demo Workflow

1. Start the backend (`uvicorn main:app`) and the Streamlit demo (`streamlit_app_corrected.py`).
2. In the browser, choose a mode (`baseline`, `proposed_nmt`, `proposed_llm`).
3. Either:
   - type an English game line, or
   - upload `SauDial-Dataset.xlsx` and load a row via the row selector.
4. Click **Suggest translation** and show:
   - the proposed translation in the editable text area,
   - the retrieved SauDial segments table.
5. Manually edit the suggested translation, then:
   - download the edited version,
   - approve it and show that it is logged into `approved_translations.csv`.
6. Use TM export to download the full SauDial TM as CSV.
7. Optionally, run `experiments/run_experiments.py` to produce `experiment_results.csv` and mention the quantitative results in your report.

---

## 10. Notes for Further Work

Potential extensions:

- Replace the dummy GPT‑style LLM with a real API client (e.g. Gemma, GPT‑4o, Mistral) and add parameter‑efficient fine‑tuning on `approved_translations.csv` feedback.
- Add TMX export alongside CSV for interoperability with other CAT tools.
- Implement a more advanced active learning/adaptation loop that updates retrieval weights or trains a small ranker model.
- Extend target languages beyond Arabic and Bulgarian/Portuguese prototypes.
- Introduce authentication, per‑project configuration, and history of post‑edits in the UI.
- Improve dialect support with specialized NMT/LLM heads per dialect.

---

## 11. Summary

This project implements a SauDial-based CAT prototype for game localization into Arabic with:

- concept-based data splitting and a 70/15/15 train/val/test split,
- semantic + metadata-aware TM retrieval,
- three experimental translation modes (baseline, NMT+metadata, LLM hybrid),
- FastAPI backend and Streamlit frontend,
- file import, TM export, editable suggestions and approval logging,
- two offline experiment scripts (ideal concept-overlap and realistic no‑overlap scenarios).

It is suitable both as a research prototype and as a live demo for presenting hybrid TM+NMT+LLM CAT workflows for Arabic game localization.

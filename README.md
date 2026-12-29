# Topic-Aware Multi-Agent LLM Framework for Multi-Level Chemistry Question Generation with Knowledge Graphs and Bayesian Network-Based Evaluation

**Authors:** G. Nishanth Chowdary, K. V. Sree Rama Kumar, K. Yogananda Reddy, Sairi Manvik

A topic-aware Chemistry multiple-choice question (MCQ) generation and probabilistic evaluation framework targeting JEE Main / NEET-level examinations. The system grounds a multi-agent LLM pipeline in a structured Chemistry Knowledge Graph (`3,090` nodes, `3,833` edges) built from the `eQOURSE/jee-main-questions` dataset, pairs LLM-generated text questions with deterministically rendered molecular-structure and kinetics-graph questions, processes Chemistry images with a residual U-Net and Swin Transformer Tiny + MLP pipeline, and evaluates student-response probabilities and adaptive difficulty recommendations using Bayesian Networks and an Expected-Utility Decision Network.

---

## Architecture Overview

The framework runs as a four-stage pipeline across three notebooks, moving from Knowledge Graph construction and multi-agent MCQ generation to visual processing and probabilistic student-performance evaluation:

```mermaid
flowchart TD
    subgraph S1["Stage 1: Data Ingestion and Knowledge Graph (agents.ipynb)"]
        DS["eQOURSE Chemistry Dataset (627 train, 111 test)"]
        PREP["Text Preprocessing (484 unique text Qs)"]
        KG["Chemistry Knowledge Graph (3,090 nodes, 3,833 edges)"]
        DS --> PREP
        DS --> KG
    end

    subgraph S2["Stage 2: Multi-Agent Question Generation (agents.ipynb)"]
        REQ["User Request"]
        A1["Agent 1: Requirement Analysis"]
        A2["Agent 2: KG Retrieval (200 refs)"]
        A3["Agent 3: Prompt Construction"]
        A4["Agent 4: Multimodal Generator"]
        TXT["160 Text MCQs (Qwen3-8B 4-bit + Self-Check)"]
        IMG["40 Image MCQs (RDKit + Matplotlib)"]
        BANK["Generated Question Bank (200 Validated MCQs)"]
        REQ --> A1 --> A2
        A2 --> A3
        A2 --> A4
        A4 --> TXT --> BANK
        A4 --> IMG --> BANK
    end

    subgraph S3["Stage 3: Vision Processing (Unet+Swin.ipynb)"]
        UNET["Residual U-Net Denoiser (128x128 grayscale)"]
        SWIN["Swin Transformer Tiny + FeatureMLP (128-D vectors)"]
    end

    subgraph S4["Stage 4: Probabilistic Evaluation (PR_FL.ipynb)"]
        SIM["Simulated Responses (2,500 students x 40 Qs, 90-Q pool)"]
        BN["Bayesian Network (Hill Climbing + BIC, BDeu / MLE)"]
        INF["Variable Elimination Inference"]
        DN["Decision Network (Expected Utility Adaptation)"]
        SIM --> BN --> INF --> DN
    end

    KG --> A2
    KG --> A4
    DS --> UNET
    IMG --> SWIN
    BANK --> SIM
```

### Pipeline Stages at a Glance

| Stage | Notebook | Inputs | Core Processing | Outputs |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data & KG** | [`agents.ipynb`](agents.ipynb) | `eQOURSE/jee-main-questions` (`627` train, `111` test) | Text filtering (`484` unique items) & NetworkX hierarchy (`Subject -> Topic -> Subtopic -> Question -> Option/Difficulty/Image`) | `chemistry_knowledge_graph.html` (`3,090` nodes, `3,833` edges) |
| **2. Generation** | [`agents.ipynb`](agents.ipynb) | User request + Knowledge Graph | Agents 1–3 parse, retrieve & prompt; Agent 4 runs `Qwen/Qwen3-8B` (4-bit) + self-check for text and RDKit/Matplotlib for images | `200` MCQs (`160` text, `40` image) in JSON, HTML & DOCX |
| **3. Vision** | [`Unet+Swin.ipynb`](Unet+Swin.ipynb) | `102` dataset images & `2,005` generated PNGs | Residual U-Net (`128x128`) denoising demo + frozen `swin_tiny_patch4_window7_224` & `FeatureMLP` (`768 -> 512 -> 256 -> 128`) | `chemistry_swin_mlp_features.csv` / `.pt` |
| **4. Evaluation** | [`PR_FL.ipynb`](PR_FL.ipynb) | `100,000` simulated responses (`2,500` students x `40` Qs) | `HillClimbSearch` (`bic-d`), `BDeu`/`DiscreteMLE`, `VariableElimination`, and Expected-Utility Decision Network | Accuracy (`0.6643`), Brier (`0.2164`), & difficulty actions (`Keep`/`Increase`/`Decrease`) |

---

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| [`agents.ipynb`](agents.ipynb) | Loads `eQOURSE/jee-main-questions` (`chemistry`), preprocesses text questions, constructs the NetworkX/PyVis Knowledge Graph, and runs Agents 1–4 to generate 200 multimodal MCQs (JSON, Pickle, HTML, DOCX, PNGs). |
| [`Unet+Swin.ipynb`](Unet+Swin.ipynb) | Trains a residual U-Net denoiser on `102` dataset Chemistry images (`128×128` grayscale) and extracts `128`-D embeddings from `2,005` generated images using frozen `swin_tiny_patch4_window7_224` + `FeatureMLP`. |
| [`PR_FL.ipynb`](PR_FL.ipynb) | Performs exploratory analysis, Bayesian Network structure/parameter learning (`pgmpy`), Variable Elimination inference, held-out student evaluation, and Expected-Utility difficulty recommendations on `100,000` simulated student responses. |
| [`outputs.zip`](outputs.zip) | Exported run outputs: `chemistry_knowledge_graph.html`, `kg_retrieved_context.json`, `question_generation_prompt.json`, `generated_chemistry_questions.{json,html,docx}`, `generated_question_images/` (`2,005` PNGs), and `chemistry_swin_mlp_features.csv`. |
| [`Report.pdf`](Report.pdf) | Full 9-page IEEE-formatted project paper documenting methodology, architecture, and experimental findings. |
| [`references/`](references/) | Reference literature (`edgepal.pdf`, `gharpure.pdf`, `hitzler.pdf`, `lewis_et_l.pdf`, `wang-paper-.pdf`, `zhu at al.pdf`, and `IEEE.pdf`). |

---

## Core Components

### 1. Data Preprocessing & Chemistry Knowledge Graph (`agents.ipynb`)
* **Source Dataset:** [`eQOURSE/jee-main-questions`](https://huggingface.co/datasets/eQOURSE/jee-main-questions) (`data_dir="chemistry"`), comprising `627` training rows and `111` test rows (`738` total items across `31` Chemistry topics).
* **Text Preprocessing:** Filters the `627` training rows down to `492` text-only questions (`135` image rows removed), then deduplicates by question text (`6` removed) and ID (`2` removed) to produce `484` clean items (`chemistry_text_questions_preprocessed.csv`).
* **Knowledge Graph:** Constructed with `networkx.DiGraph` across both splits (`738` items), yielding **`3,090` nodes** and **`3,833` edges** with `299` locally resolved question images.
  * **Hierarchy:** `Subject` → (`HAS_TOPIC`) → `Topic` → (`HAS_SUBTOPIC`) → `Subtopic` → (`HAS_QUESTION`) → `Question` → `Option` (`HAS_OPTION` / `HAS_CORRECT_OPTION`), `Difficulty` (`HAS_DIFFICULTY`), and `QuestionImage` (`HAS_IMAGE`).
  * Exported interactively via `pyvis` to `chemistry_knowledge_graph.html`.

### 2. Multi-Agent Question Generation (`agents.ipynb`)
* **Agent 1 (`RequirementAnalysisAgent`):** Regex/keyword parser extracting `Topic`, `Question Type`, `Number`, and `Difficulty` from natural-language prompts (e.g., *"I want 200 MCQ questions from all topics with medium difficulty."* → `ALL`, `MCQ`, `200`, `Moderate`).
* **Agent 2 (`kg_retrieval_agent`):** Traverses the KG using fuzzy matching (`rapidfuzz.fuzz.token_set_ratio`) and filters by difficulty and question type (`325` matching Moderate MCQs found; `200` retrieved into `kg_retrieved_context.json`).
* **Agent 3 (`PromptConstructionAgent`):** Assembles requirements, retrieved KG reference questions, format instructions, and JSON schema into `question_generation_prompt.txt` and `question_generation_prompt.json` (`95,834` characters).
* **Agent 4 (Multimodal Question Generator):** Runs in `mixed` mode across `40` batches of size `5` on a Tesla T4 GPU (`330.32` minutes total) to produce `200` validated MCQs:
  * **Text MCQs (`160` questions via `Qwen/Qwen3-8B` 4-bit NF4):** Loads `344` text-only KG source questions (`load_text_kg_sources`), prioritizes higher-complexity stems (`source_hardness_score`), and generates Moderate-to-Hard JEE Main MCQs in batches (`build_text_prompt`). Every candidate passes:
    * Structural & heuristic difficulty filtering (`precheck_text_question` and `assess_text_difficulty`, rejecting direct-recall questions)
    * Duplicate screening (`is_duplicate` using `difflib.SequenceMatcher` and word Jaccard overlap)
    * Independent LLM self-check (`verify_questions` solving without the key; strict rejection on the first 5 attempts, flagged as `disputed` / `inconclusive` afterwards)
    * Answer-position balancing (`shuffle_options`)
  * **Image MCQs (`40` questions via deterministic code builders):** Diagrams and answer keys are computed from the same ground-truth data so they always agree:
    * **Organic Chemistry (`ORGANIC_BANK` — 51 SMILES drawn with RDKit):** `12` families (`org_sp2`, `org_sp3`, `org_chiral`, `org_sigma`, `org_pi`, `org_diff`, `org_rings`, `org_formula`, `org_groups`, `org_dbe`, `org_combustion`, `org_molar_mass`).
    * **Inorganic VSEPR (`INORGANIC_BANK` — 10 SMILES drawn with RDKit):** `4` families (`inorg_hyb`, `inorg_shape`, `inorg_lp`, `inorg_combined`).
    * **Chemical Kinetics & Arrhenius Plots (Matplotlib):** `6` families (`g_first_order`, `g_arrhenius`, `g_zero_order`, `g_exp_decay`, `g_first_order_two_step`, `g_zero_order_two_step`).

### 3. Image Denoising & Visual Feature Extraction (`Unet+Swin.ipynb`)
* **Residual U-Net Denoiser:**
  * Architecture: `DoubleConv` encoder–bottleneck–decoder (`1 → 64 → 128 → 256 → 512 → 256 → 128 → 64 → 1`) with `MaxPool2d`, `ConvTranspose2d`, skip concatenations, and residual clamping (`clamp(x + correction, 0, 1)`).
  * Training: Trained on `102` unique `eQOURSE` images preprocessed to `128×128` grayscale with synthetic Gaussian noise (`NOISE_LEVEL = 0.08`), using Adam (`lr=0.0001`, `batch_size=16`, `35` epochs on CPU / `45` on CUDA) and `chemistry_loss` (dark-pixel-weighted MSE + `0.1 × L1` spatial gradient edge loss; final epoch loss: `0.002003`).
* **Swin Transformer + MLP Feature Extractor:**
  * Uses frozen pretrained `swin_tiny_patch4_window7_224` (`timm`, `features_only=True`, stage channels `[96, 192, 384, 768]`), global average pooling on stage 4, and `FeatureMLP` (`768 → 512 → 256 → 128` with ReLU) to export `128`-D vectors for `2,005` PNGs into `chemistry_swin_mlp_features.csv` and `.pt`.

### 4. Bayesian Network & Adaptive Difficulty Evaluation (`PR_FL.ipynb`)
* **Evaluation Dataset:** `100,000` simulated student responses (`2,500` students × `40` questions each, sampled from a `90`-question subset across `10` Chemistry topics and `3` difficulty levels; overall observed accuracy `64.30%`). Note: the Excel workbook (`chemistry_2500_students_40_questions_90_questions.xlsx`) is uploaded in Colab and is not bundled in this repository.
* **Model 1 — Manual DAG + Discrete MLE + Decision Network (Sections 8–10, 15):**
  * Fixed DAG over `{Question_Type, Topic, Difficulty, Result}` fitted with `DiscreteMLE` on all `100,000` rows, queried with `VariableElimination`.
  * Expected-Utility Decision Network assigns utilities (`Decrease`: `+1/-1`, `Keep`: `+2/-2`, `Increase`: `+3/-3`) combined with educational adaptation rules (`Keep` if `<100` responses; `Increase` if `Easy` and observed rate `> 75%`; `Decrease` if `Hard` and both observed and BN predicted rates `< 50%`).
* **Model 2 — Held-Out Student Evaluation + Structure Learning (Sections 11–14):**
  * Student-grouped 80/20 split via `GroupShuffleSplit` (`2,000` training students / `80,000` rows; `500` test students / `20,000` rows).
  * `HillClimbSearch` (`bic-d`) learns predictor dependencies (`Difficulty → Topic, Question_Type`; `Topic → Question_Type`) with `Result` enforced as the sink node, followed by `BayesianEstimator` (`BDeu`, `equivalent_sample_size=10`) and `VariableElimination`.

---

## Key Results

### Question Generation (`generated_chemistry_questions.json`)
| Metric | Value |
| :--- | :--- |
| Total generated MCQs | `200` (`160` text, `40` image) |
| Structural check (4 distinct options, 1 valid key) | `200 / 200` |
| Verification breakdown | `143` agreed, `40` computed, `12` disputed, `5` inconclusive |
| Text style classification | `76` `quantitative_multi_step`, `84` `application_reasoning` |
| Answer key distribution (`A / B / C / D`) | `58 / 53 / 53 / 36` |
| End-to-end generation time (Tesla T4) | `330.32` minutes |

### Bayesian Network Held-Out Performance (`PR_FL.ipynb`, `20,000` test responses)
| Metric | Bayesian Network | Baseline |
| :--- | :--- | :--- |
| Accuracy | **`0.6643`** | `0.6428` (majority class) |
| Balanced Accuracy | **`0.5584`** | `0.5000` (majority class) |
| Brier Score (lower is better) | **`0.2164`** | `0.2296` (constant training rate) |

* **Adaptive Difficulty Recommendations (`90` questions):**
  * Section 14 (threshold rules over learned BN): `67` Keep, `14` Increase, `9` Decrease.
  * Section 15 (Expected-Utility Decision Network): `57` Keep, `15` Increase, `18` Decrease. *(Note: `Report.pdf` Table V lists `59` Keep, `15` Increase, `16` Decrease.)*

---

## How to Run

The notebooks were written for **Kaggle** (`/kaggle/working/...`) and **Google Colab** (`/content/...`, `google.colab.files` upload/download). Running `Qwen/Qwen3-8B` in 4-bit mode requires a CUDA GPU (e.g., 16 GB Tesla T4).

### Key Dependencies
* **KG & Agent Pipeline (`agents.ipynb`):** `datasets`, `huggingface_hub`, `networkx`, `pyvis`, `rapidfuzz`, `transformers>=4.51.0`, `accelerate`, `bitsandbytes`, `torch`, `rdkit`, `matplotlib`, `python-docx>=1.1.2`, `pillow`
* **Vision Pipeline (`Unet+Swin.ipynb`):** `torch`, `torchvision`, `timm`, `huggingface_hub`, `datasets`, `pillow`, `matplotlib`, `pandas`, `tqdm`
* **Evaluation Pipeline (`PR_FL.ipynb`):** `pgmpy>=1.0,<2.0`, `pandas`, `numpy`, `openpyxl`, `scikit-learn`, `networkx`, `matplotlib`, `seaborn`

### Execution Order
1. **Generate Knowledge Graph & Questions (`agents.ipynb`):**
   * Run dataset loading, preprocessing, and KG creation cells (requires network access to Hugging Face Hub for `eQOURSE/jee-main-questions` and `Qwen/Qwen3-8B`).
   * Run Agents 1 → 2 → 3 → 4 sequentially (Agent 1 and Agent 4 prompt interactively for the user request and `text` / `image` / `mixed` counts).
2. **Train U-Net & Extract Swin Features (`Unet+Swin.ipynb`):**
   * Run Cells 0–8 to train the U-Net denoiser on `eQOURSE` images.
   * Upload `generated_question_images.zip` in Cell 11 and run Cells 13–21 to compute and export `chemistry_swin_mlp_features.csv`.
3. **Evaluate with Bayesian & Decision Networks (`PR_FL.ipynb`):**
   * Run Cells 0–1, upload the simulated student-response Excel workbook (containing a `Student_Responses` sheet) in Cell 2, and execute the remaining cells.

---

## Implementation Notes & Known Limitations

* **Synthetic Student Evaluation:** `PR_FL.ipynb` evaluates simulated student responses (`2,500` synthetic students) to verify the probabilistic evaluation workflow rather than measuring real classroom outcomes.
* **Open-Loop Feedback:** Adaptive difficulty recommendations produced by `PR_FL.ipynb` are decision-support outputs and are not automatically fed back into `agents.ipynb` to steer subsequent LLM generations.
* **Notebook Integration Details:**
  * Agent 3 exports `question_generation_prompt.json`, whereas Agent 4 bypasses that single monolithic prompt and constructs batch-sized prompts directly from `chemistry_knowledge_graph.pkl` to stay within context limits.
  * In `Unet+Swin.ipynb`, U-Net denoising is demonstrated visually on dataset samples without saving `/content/unet_enhanced_images`, and Swin feature extraction runs on the raw generated PNGs using an untrained `FeatureMLP` (`768 → 512 → 256 → 128`) without an explicit cosine-similarity filtering step in the notebook.
  * In `agents.ipynb`, the `g_first_order_two_step` image builder formats `87.5%` as `"88%"`, colliding with a hardcoded `"88%"` distractor and raising `"options not distinct"` after writing the PNG to disk—causing repeated retries that account for the `2,005` PNG files in `outputs.zip` (`40` of which are referenced by the `200`-question JSON).
  * Cell 21 of `agents.ipynb` uses `.pkp` instead of `.pkl` in `target_extensions`, so `.pkl` files were omitted when building `outputs.zip`.

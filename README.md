# Sequence-level knowledge distillation for Vietnamese query planning

This repository accompanies a study on query decomposition and tool selection in a Vietnamese educational assistant. It compares a prompt-only small language model, a larger teacher, supervised fine-tuning on the original annotations, and sequence-level knowledge distillation using teacher-generated annotations. The goal is to study the accuracy–resource trade-off and reduce the need to annotate complete target plans for additional training questions.

## Experimental configurations

| ID | Model | Training supervision | Notebook | Results |
| --- | --- | --- | --- | --- |
| M1 | Qwen3.5-4B | None (prompt only) | [Evaluation](notebooks/qwen3-5-4b-baseline.ipynb) | [Artifacts](results/M1_baseline/) |
| M2 | Qwen3.5-27B | None (direct teacher evaluation) | [Evaluation](notebooks/qwen3-5-27b-teacher.ipynb) | [Artifacts](results/M2_teacher/) |
| M3 | Qwen3.5-4B SFT | Original, human-reviewed targets | [Training and evaluation](notebooks/qwen3-5-4b-supervised-fine-tuning.ipynb) | [Artifacts](results/M3_SFT/) |
| M4 | Qwen3.5-4B KD | Teacher-generated targets | [Training and evaluation](notebooks/qwen3-5-4b-knowledge-distillation.ipynb) | [Artifacts](results/M4_KD/) |

M3 and M4 learn serialized target plans using supervised next-token training; M4 implements sequence-level distillation rather than matching teacher logits. The teacher receives the training inputs without their original target answers. At inference time, all four arms receive the same evaluation system prompt and the same held-out queries.

## Repository organization

```text
.
├── datasets/
│   ├── train_dataset.jsonl
│   ├── teacher_inputs_dataset.jsonl
│   ├── teacher_sft_dataset.jsonl
│   ├── test_dataset.jsonl
│   └── README.md
├── teacher-label-generation.ipynb
├── notebooks/
│   ├── qwen3-5-4b-baseline.ipynb
│   ├── qwen3-5-27b-teacher.ipynb
│   ├── qwen3-5-4b-supervised-fine-tuning.ipynb
│   └── qwen3-5-4b-knowledge-distillation.ipynb
├── results/
│   ├── M1_baseline/
│   ├── M2_teacher/
│   ├── M3_SFT/
│   └── M4_KD/
├── scripts/
│   └── verify_results.py
└── README.md
```

## Data and task

Each query consists of the current Vietnamese question and its optional conversation history. The target is a JSON plan with a list of tasks, each specifying an integer ID, a tool and a question for that tool.

| Tool | Intended function |
| --- | --- |
| `base` | Answer using general or subject-domain knowledge |
| `retrieval` | Retrieve educational materials |
| `database` | Query structured learning-platform data |

The development collection has 3,810 examples. The SFT and KD notebooks require 3,810 label sequences, split into 3,429 training and 381 validation examples per arm. The independent test collection has 350 queries and 474 reference tasks (247 single-task, 82 two-task, and 21 three-task queries; 61 contain conversation history). The validation split indices are released for both trained arms; they are stratified independently using the respective labels, so the validation membership is not identical.

See [dataset documentation](datasets/README.md) for file roles, format, provenance and expected checksums.

## Reproduce the experiments on Kaggle

1. Clone or download the repository.
   ```bash
   git clone https://github.com/huyd55nq/Knowledge-Distillation.git
   cd Knowledge-Distillation
   ```
2. Import the appropriate notebook into Kaggle. Enable Internet access and select the GPU accelerator. Attach the specified JSONL files as Kaggle Dataset inputs, retaining their exact filenames. Use a fresh session for each experiment; if multiple copies of a file exist under `/kaggle/input`, remove duplicates or specify the path as supported by the notebook.
3. Run the cells in order.

| Stage | Input files | Accelerator |
| --- | --- | --- |
| Optional teacher-label generation | `teacher_inputs_dataset.jsonl` | 2 × Tesla T4 |
| M1 baseline | `test_dataset.jsonl` | 1 × Tesla T4 |
| M2 teacher evaluation | `test_dataset.jsonl` | 2 × Tesla T4 |
| M3 SFT | `train_dataset.jsonl`, `test_dataset.jsonl` | 2 × T4 for training; 1 × T4 for evaluation |
| M4 KD | `teacher_sft_dataset.jsonl`, `test_dataset.jsonl` | 2 × T4 for training; 1 × T4 for evaluation |

For optional label regeneration, use [teacher-label-generation.ipynb](teacher-label-generation.ipynb). It builds llama.cpp (tag `v1.1.1`) and loads `unsloth/Qwen3.5-27B-GGUF` with `Qwen3.5-27B-Q4_K_M.gguf`. The notebook initially runs a pilot; inspect the outputs, change `MODE` to `"full"`, and follow its resume/export instructions. It uses zero temperature, disabled thinking, JSON-schema-constrained decoding, and token limits of 512 with a 1,024-token retry. When complete, rename the exported `teacher_sft.jsonl` to `teacher_sft_dataset.jsonl` before attaching it to the KD notebook. The archived teacher-label dataset is already provided and is the input for reproducing M4.

The SFT and KD notebooks train adapters and then evaluate the corresponding student. Save the result directory below `/kaggle/working` before stopping the session (Download or Save Version). For an exact reproduction of the archived split, compare the generated split with the corresponding `results/<arm>/split.json`. The recorded settings, notebook installation commands, and training logs are the authoritative configuration for these runs.

### Training and evaluation configuration

| Setting | M3 / M4 training |
| --- | --- |
| Base checkpoint | Qwen/Qwen3.5-4B |
| Model revision | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Method | QLoRA with Unsloth |
| Quantization | NF4, 4-bit |
| Epochs | 2 |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Learning rate | 1e-4 |
| Per-device batch size | 2 |
| Gradient accumulation | 4 |
| Training GPUs / effective batch size | 2 / 16 |
| Maximum sequence length | 4,096 |
| Optimizer / scheduler | AdamW 8-bit / cosine |
| Weight decay / warmup | 0.01 / approximately 5% of training steps |
| Adapter selection | Lowest validation loss |

Direct evaluations use Transformers, NF4 4-bit weights, greedy decoding, a 1,024-token output limit, and disabled thinking. M2 uses model sharding across two T4 GPUs; M1, M3 and M4 evaluate on one T4. The recorded Transformers versions are 5.20.2 for M1/M2 and 5.18.0 for M3/M4. The M1/M2 checkpoint revisions and the embedding checkpoint revision are not pinned in the archived evaluation settings. The teacher's label-generation engine and quantization are distinct from M2's direct evaluation setup.

## Evaluation protocol

- A generated plan is first parsed and validated against the JSON schema. Invalid plans are scored as empty predictions; there is no corrective retry in the four direct evaluation arms.
- A predicted task and reference task are eligible to match when their tool names agree and the cosine similarity between normalized `intfloat/multilingual-e5-base` query embeddings is at least **0.85**. Each task can participate in at most one match. The notebooks define the exact assignment and scoring procedure.
- Task-level precision = TP / (TP + FP), recall = TP / (TP + FN), and F1 = 2TP / (2TP + FP + FN), computed by micro-aggregating task counts over test queries. Tool macro-F1 averages the three per-tool F1 scores for query-level tool presence.
- Schema compliance is the fraction of valid JSON plans. Tool-set exact match checks the entire selected tool set; plan exact match requires all tasks to match under the semantic criterion, and ordered plan exact match also checks order. These are not a test of downstream tool execution.
- Grouped results include reference task count and presence of conversational history.
- Latency is per-query end-to-end generation time measured in the notebooks; output tokens/s includes generation overhead. Peak memory refers to PyTorch allocated GPU memory; for M2 the reported aggregate sums per-device peaks, which need not occur simultaneously.
- The archived confidence intervals use 2,000 query-level bootstrap resamples. They quantify variability across the fixed test sample, not variation across training runs.

## Results

These values are taken from the newly archived evaluation artifacts in this repository. All four arms were evaluated on the same 350 queries. Percentages are rounded to two decimal places.

| Model | Task precision (%) | Task recall (%) | Task F1 (%) | Tool macro-F1 (%) | Valid plans | Mean latency (s) | P95 latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 90.46 | 62.03 | 73.59 | 76.64 | 249/350 | 4.91 | 8.14 |
| M2 | 93.62 | 95.99 | 94.79 | 96.75 | 350/350 | 15.57 | 34.22 |
| M3 | 97.17 | 94.30 | **95.72** | **97.55** | 350/350 | 6.62 | 11.25 |
| M4 | 95.34 | 90.72 | 92.97 | 95.05 | 350/350 | 6.68 | 11.06 |

| Model | TP | FP | FN | Task F1 95% bootstrap CI (%) | Tool-set exact (%) | Plan exact (%) | Ordered plan exact (%) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| M1 | 294 | 31 | 180 | 69.66–77.14 | 54.57 | 51.43 | 50.86 |
| M2 | 455 | 31 | 19 | 92.80–96.42 | 94.57 | 90.57 | 90.00 |
| M3 | 447 | 13 | 27 | 94.12–97.17 | 96.00 | 90.86 | 90.57 |
| M4 | 430 | 21 | 44 | 90.73–94.84 | 92.29 | 86.57 | 86.57 |

| Model | End-to-end output tokens/s | Peak allocated GPU memory (GiB) |
| --- | ---: | ---: |
| M1 | 10.73 | 3.38 |
| M2 | 4.08 | 17.53 (sum of per-device peaks) |
| M3 | 8.13 | 3.45 |
| M4 | 8.23 | 3.45 |

M4 improves task F1 over M1 by 19.38 percentage points, with 100% schema compliance, and is 1.82 percentage points below M2. Its mean observed latency is approximately 57% lower than M2's under the recorded hardware setups. M3 performs best on task F1; M4's principal motivation relative to M3 is reducing complete manual target annotation, not improving accuracy or inference speed over M3.

As a supplementary calculation from the saved task matches, restricting **all four** arms to the same 249 queries with valid M1 plans yields task F1 values of 84.85% (M1), 93.99% (M2), 95.03% (M3) and 92.18% (M4). This conditional comparison helps separate formatting failures from other errors but does not replace the full-test results or a new constrained-decoding baseline.

### Saved artifacts

Every evaluation folder contains:

| File | Contents |
| --- | --- |
| `predictions.jsonl` | Raw generated outputs, query indices, timing and available token/memory measurements |
| `details.jsonl` | Per-query predictions, references, schema status, counts and evaluation matches |
| `metrics.json`, `metrics.csv` | Aggregate evaluation metrics |
| `metrics_by_group.csv` | Performance and latency by query characteristics |
| `metrics_per_tool.csv` | Tool presence and task matching statistics per tool |
| `schema_errors.csv` | Invalid-plan categories and counts |
| `bootstrap_ci.csv` | Bootstrap confidence intervals for task precision, recall and F1 |
| `settings.json` | Run metadata, input checksum, prompt, model configuration and hardware |
| `valid_sample_ids.json` | IDs of schema-valid queries |
| `state.sqlite` | Run state for checkpointing/resume |

The trained-arm folders additionally contain `split.json` and `training_log.csv`. The adapter checksums are recorded in settings; adapter weights themselves are not archived.

## Verify saved scores without GPUs

From the repository root, using Python 3 (standard library only):

```bash
python scripts/verify_results.py
```

This verifies the test-file checksum against recorded settings, shared evaluation prompt, query indices, reference/input alignment, raw predictions, run IDs and per-query task counts. It recomputes micro precision, recall and F1 from stored task matches, checks the corresponding aggregate metrics, and reports the common schema-valid subset. This is an arithmetic and artifact-consistency audit, not an independent rerun of inference or semantic matching. For that, run the evaluation notebooks.

## Scope and reproducibility limitations

- Results describe one archived run per model on this particular Vietnamese educational-domain test set; they do not establish generalization to unseen domains or training-run variability.
- The two trained arms use distinct validation memberships, despite the same 90/10 split ratio. A strictly matched validation partition and further controlled runs would make a causal label-source comparison stronger.
- The baseline is not schema-constrained. The common-valid subset analysis does not measure a newly constrained baseline. The 0.85 threshold is a fixed evaluation choice; no threshold sensitivity or independent human semantic-match audit is reported here.
- Teacher-generated labels are not asserted to be equivalent to independently human-verified gold targets. Label-annotation time and cost savings have not been measured directly.
- The observed latency and memory results reflect the recorded hardware and inference configurations, not an isolated architecture-only benchmark.
- Re-running training is possible from the notebooks and input files, but exact reproduction of all outputs is not guaranteed because some dependency/model revisions are unpinned and the adapter binaries are not released.

Dataset provenance and reuse considerations are described in [datasets/README.md](datasets/README.md). Please verify applicable upstream model and dataset terms before redistribution.

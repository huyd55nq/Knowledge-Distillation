# Data documentation

The data support Vietnamese educational query decomposition and tool selection. They are stored as UTF-8 JSON Lines; each line represents one example.

## Files

| File | Intended role | Expected examples |
| --- | --- | ---: |
| [train_dataset.jsonl](train_dataset.jsonl) | Original development data, with reviewed reference targets; used for M3 SFT | 3,810 |
| [teacher_inputs_dataset.jsonl](teacher_inputs_dataset.jsonl) | Development inputs without reference target plans; used for teacher label generation | 3,810 |
| [teacher_sft_dataset.jsonl](teacher_sft_dataset.jsonl) | Teacher-generated development target plans; used for M4 KD | 3,810 |
| [test_dataset.jsonl](test_dataset.jsonl) | Held-out reference-labeled evaluation queries for all four arms | 350 |

The development datasets support supervised next-token training; the teacher-input collection is used to regenerate teacher annotations, not to evaluate on the test set. Each trained arm uses 3,429 training and 381 validation records; see its archived split file for the exact indices. The test set contains 474 reference tasks, including 247 one-task, 82 two-task and 21 three-task queries; 61 queries contain conversation history.

## Format

For labeled data, each row contains a `messages` list with a user message and an assistant message. Each message's `content` is a JSON-encoded string. The user content holds `history` and `question`; the assistant content holds `tasks`. Each task has `id`, `tool` and `question`. A tool is one of `base`, `retrieval` or `database`.

For the teacher input, only the query and history are supplied to the label-generation procedure. The notebook reads that file and constructs the assistant target; it does not require the original assistant reference target.

## Provenance and intended use

StudyChat and MMLU were consulted as references for educational questions and knowledge coverage when constructing the original Vietnamese dataset. The authors also designed additional queries. The original targets are reviewed annotations for this project's query-planning schema; the teacher-generated targets are a distinct source of supervision. These files are project-specific datasets, not a claim that entire upstream datasets are reproduced or that all annotations are independently human-authored.

This repository does not specify an explicit dataset redistribution license. Before reusing or redistributing the data, confirm permissions with the authors and check applicable terms for the source material and models. The files should not be treated as a general-purpose evaluation of language-model accuracy across domains.

## Expected SHA-256 values

The training notebooks specify the first two labeled development hashes; the evaluation settings record the test-file hash. Use the exact files when reproducing the archived runs.

| File | Expected SHA-256 |
| --- | --- |
| `train_dataset.jsonl` | `698bf1279a42f1949144ccbe8f69b4ee9b77faa2a601aaade62e748107f61428` |
| `teacher_sft_dataset.jsonl` | `4cd35351cbd1183b70b1570920af2ced40fb1b5d835d43ee6e97d668d3c2ba29` |
| `test_dataset.jsonl` | `534d71301246cc086c412aad3c14c8ce2d09be9d46c8e30a8507775e96c176db` |

The label-generation notebook records its own input and configuration state during execution. See the [main README](../README.md) for evaluation and reproduction instructions.

# Release and trainer contracts

Each declaration in `robotics-teacher/release-v1` has an id, source URI, relative file path, SHA-256, kind, license, explicit consent, group and permitted methods. See the [complete manifest example](../README.es.md#fuentes-propias) or generate the 11-recipe fixture with `python3 -m robotics_teacher demo private/example`. Edit the manifest and rerun `inspect` before using `build`. A failed review reports which inputs could be processed independently. A release-wide failure such as cross-split duplication blocks the entire build.

## Choose a recipe

The first phase listed is the default. Override with a declaration such as `"phases":{"causal":"midtraining"}`. One projection uses one phase per source and method. Rebuild separately to compare different choices. All current recipes carry version `v1` in the bundle ledger.

| Method | Phases | Required evidence and transformation | Trainer choice or rejection |
|---|---|---|---|
| causal | pretraining, midtraining | A nonempty document, event or rendered record, in UTF-8 chunks up to 4096 bytes | Tokenize and choose document boundaries. Empty documents fail. |
| media | pretraining, midtraining | Pinned file or attachment preserved by content digest | Supply a modality decoder. A valid header alone cannot certify training readiness. |
| continuation | midtraining, posttraining | A document chunk of at least 16 characters, split into two consecutive nonempty spans | Mask the prompt as appropriate. Reject a release with no eligible span. |
| alignment | midtraining, pretraining | Asset plus supplied caption, transcript or co-occurring event note | Retain target type. Review event notes before using them as supervision. |
| temporal_alignment | midtraining | Audio or video and reviewed half-open intervals in seconds with text | Validate timing against the decoder. Invalid ranges and intervals beyond a PCM WAV fail. |
| forecast | midtraining, posttraining | Increasing numeric series, positive context and horizon, disjoint complete windows | Exclude target rows from input. Missing, unordered or nonfinite signals fail. Trailing incomplete windows are dropped. |
| sft | posttraining, midtraining | Final assistant answer, ordered user/assistant turns and matched tool names | Choose a chat template and supervised turns. Missing tool results fail. |
| visual_sft | posttraining | An image, a supplied question and its answer | Define image preprocessing and label masks. Other modalities or missing answers fail. |
| dpo | posttraining | A prompt and two distinct explicitly ranked responses | Offline preference data. Choose a reference policy and loss. Equal candidates fail. |
| behavior_cloning | posttraining | Ordered continuous episode with observed state, action, next state and final flag | Learn the supplied action. Numeric LIBSVM projection accepts flat vectors and a single action coordinate. |
| offline_rl | posttraining | The same transitions plus a finite reward for every step | Keep terminal masks and episode boundaries. Partial rewards and early terminal flags fail. |

## Source and adapter versions

`origin` accepts `observed`, `synthetic`, `inferred` or `unspecified` for older inputs. Inspect each category directly with `samples(bundle, "causal", phase="midtraining", origin="observed")` when that phase is available. Model-data and LIBSVM exports reject mixed origins within the selected projection. A source containing mixed provenance needs to be separated before admission.

Use a stable `group` for each unit of independence. Optional `episode_id` and `parent_sha256` keep separately declared derivatives together. The hash of the group assigns 80/10/10 buckets unless an explicit split is supplied. Every role must remain consistent across groups, source URIs, original bytes, examples, frames and projections such as matching observation/action pairs. Collisions across partitions block release. Multiple views within one partition can overweight the same source.

UTF-8 text, code, DOCX paragraphs, CSV/TSV, JSON, JSONL and TOML become documents. TOML supports values representable in JSON. The PDF extra decodes page text. Audio, video, image and opaque binary bytes retain their references and hashes. The local inspection report distinguishes accepted sources, decoded records, assets requiring a decoder and the rows available to each training phase. The demo CLI creates deterministic examples of conversations, preferences, events and episodes.

Trusted Python code may pass `text_adapters={"local-log": TextAdapter("v2", decoder)}` to `build`. A decoder takes bytes and yields nonempty strings. A plain callable remains supported as `legacy`. Built-in kinds cannot be shadowed. The manifest selects an approved local decoder by kind and contains no executable module name.

## Timeline example

Declare `kind` as `timeline`, `context` as 2, `horizon` as 1 and `methods` as `["forecast","causal"]` for this file.

```json
{
  "schema": "robotics-teacher/timeline-v1",
  "sample_unit": "ms",
  "channels": [{"name": "angle", "unit": "deg"}],
  "samples": [[0, 0], [100, 1], [200, 3]],
  "event_unit": "s",
  "event_offset_s": 0.1,
  "events": [{"id": "a", "t": 0, "text": "Hinge moved at the left mark."}]
}
```

Convert the event time to seconds, then add the signed offset. Here the event coincides exactly with the second sample. Accepted clocks are seconds and milliseconds. Require an explicit offset, even when zero. Missing channels, unordered or unmatched events and duplicate identifiers fail. There is no interpolation or clock-drift model. The context includes only events within its own samples. The separately authorized causal text may contain all events. Avoid giving that text to a forecaster when it reveals a target.

## Consumption and integrity

The bundle contains `index.json`, `assets/<sha256>` and `<split>/<phase>/<method>.jsonl`. A row's ordinal is zero based within that table. Inspect it using the exact path shown in `index.json`.

```sh
python3 -m robotics_teacher showcase --output private/experiment
python3 -m robotics_teacher inspect private/experiment/bundle \
  --table train/posttraining/behavior_cloning.jsonl --row 4 \
  --manifest private/experiment/sources/release.json
python3 -m robotics_teacher export-svm private/experiment/bundle private/fit.svm
```

The example points to `run-00.json#/steps/4`. For UI data the ledger also carries the original export fingerprint and JSON Pointer. The CLI checks the source on disk if a manifest is supplied. Store the reported index and projection digests independently. Pass `--expected-sha256` to verify, inspect or export-svm to require the stored bundle digest.

`export-svm` writes the ordered numeric behavior-cloning projection. Every line contains a scalar target and one-based feature indices. Its ordinal corresponds directly to the original BC table. It defaults to train. Request validation or test explicitly for evaluation only. The output is read back and checked against the pinned source rows. It retains no terminal flags. Use the original offline RL table for sequential control. The local Python trainer and [NumPy example](../examples/fit_numpy.py) demonstrate CPU consumption.

## Bounds

A single source or attachment is limited to 64 MiB. A manifest is limited to 8 MiB and 4096 entries. JSONL output is limited to 16 MiB per row and 128 MiB combined. Decoded objects and duplicate detection consume additional memory. A TOML file is limited to 2 MiB. A timeline is limited to 8 MiB, 32 channels and 65536 samples and events. A PDF is limited to 8 MiB input, 100 pages and 2 MiB of extracted UTF-8. The reader runs with a 10-second CPU limit, a 15-second timeout and an additional address-space limit on Linux. Only process documents from trusted sources. The subprocess provides resource controls and does not sandbox file access.

## Project existing records

Run `python3 -m examples.project_records` to build two synthetic question/answer examples from a CSV, exclude an internal field, trace the second answer and verify an exported chat file. The same projection works for named TSV columns or a JSON object per line. Select the input format explicitly. Use `"kind":"records"`, declare the appropriate `methods` and include the following projection in a source declaration.

```json
{
  "schema": "robotics-teacher/projection-v1",
  "format": "csv",
  "fields": {
    "sft": {"question": "question", "answer": "answer"}
  }
}
```

A projection maps semantic field names to literal column names. No templates, expressions, executable imports or inferred labels are supported. Each declared method must have exactly the selected fields. Every row must be eligible. Missing columns, empty targets and repeated column assignments block the release. The zero-based `source_row` points to the original data record, excluding a CSV or TSV header. One record can yield multiple authorized views.

| Method | Fields to select |
|---|---|
| `causal`, `continuation` | `text` |
| `sft` | `question` and `answer`, or a JSONL `messages` list |
| `dpo` | `prompt`, `chosen`, `rejected` |

`export-chat BUNDLE OUTPUT --expected-sha256 PIN` emits one JSON object with a `messages` array per line. Its shape supports conversational SFT consumers that accept plain user, system and assistant turns. The command checks a complete readback against the ordered source rows. Tool traces require a tool-aware trainer and are rejected here. It defaults to train/posttraining. Use `--phase` and `--split` to select an alternative table deliberately. Review the target model’s chat template, assistant-only loss masks and token limits before training. The JSONL round trip is tested locally. No external chat model or third-party training runner was invoked.

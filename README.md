# Robotics Teacher

[Guía en español](README.es.md) · [Recipe reference](docs/recipes.md) · [Contributing](CONTRIBUTING.md)

Turn reviewed local files into traceable examples for pretraining, midtraining and posttraining. Start with a document, a measured series or a tool conversation. The default CLI runs offline with Python 3.11+ and its standard library. No device, account, model or API key is required.

## Explore in one command

```sh
python3 -m robotics_teacher tour
```

Choose a table and trace an example to its original file, revoke consent in a disposable copy, inspect a timed audio annotation, or change the held-out seed to compare forecasts from the terminal. Press **q** to quit. The tour reads no personal files and opens no network ports.

```text
Unseen sites · test MAE in kW · smaller is better
train_mean            1.969  ################################
persistence           0.871  ##############
same_hour_yesterday   0.347  ######
ridge                 0.204  ###
```

This [forecast evaluation](docs/evaluation.md) uses 44 synthetic facilities. Eight sites are held back for testing. Run `python3 -m robotics_teacher evaluate` to reproduce the measurements without the interactive menu.

## Five ways to use the compiler

| Task | Inputs and trainer output |
|---|---|
| Prepare a language corpus | Review local manuals, code or PDF pages and export causal chunks or consecutive spans. |
| Reuse a support knowledge base | Map selected CSV, TSV or JSONL fields into supervised conversations. Try `python3 -m examples.project_records`. |
| Study an hourly demand series | Keep time order, forecast future values and compare independent facility groups. |
| Curate audio or video annotations | Check reviewed time intervals and match them to the exact media digest. |
| Audit a preference dataset | Validate explicitly ranked pairs, then check for reused prompts across train and held-out releases. |

## Run the CPU showcase

Run from the root of a clean checkout.

```sh
python3 -m robotics_teacher showcase
```

This repeatable exercise writes to temporary storage. It compiles the same 21 synthetic sources twice, compares the index digests, projects numeric actions into LIBSVM format, reads them back and trains a small CPU regressor. It uses 12 episodes for fitting, three for epoch selection and three for testing.

![Measured and predicted simulated actions across three unseen episodes](docs/holdout.svg)

On Python 3.12.16 the held-out mean squared error was 0.000295, compared with 0.119908 for the training mean. These are unitless actions from a simple simulated feedback law. Adjacent steps are dependent. The score demonstrates this controlled exercise only. Reproduce the figure with `python3 -m examples.plot > private-plot.svg`.

## Inspect the data

Use a fresh destination each time you keep outputs. A source folder includes the approved manifest, files and deterministic digests. The bundle contains the emitted tables, referenced assets and an index.

```sh
python3 -m robotics_teacher showcase --output private/run
python3 -m robotics_teacher inspect private/run/sources/release.json
python3 -m robotics_teacher inspect private/run/bundle \
  --table train/midtraining/forecast.jsonl --row 0 \
  --manifest private/run/sources/release.json
python3 -m robotics_teacher verify private/run/bundle
```

The first forecast links back to `axis.json#/samples/0`. It sees the two preceding rows of time, angle and travel. Its target is `[0.2, 3, 5]` in seconds, degrees and millimetres. The event clock was shifted by an explicitly declared 0.1 seconds. Future event text stays out of the context.

| Input | Result | Consumer |
|---|---|---|
| TOML guide or selectable PDF | Chunks and consecutive spans | Causal or continuation training |
| Synchronized events and sensor readings | Context and future windows with units | Forecasting |
| Reviewed tool exchange | Ordered messages with matched calls | Supervised fine-tuning |
| Numeric simulation episodes | One action per observation, grouped by source | Behavior cloning via JSONL or LIBSVM |
| A selected Memory card or Workbench observation | Notes and optionally aligned media | Human review followed by an explicit build |

To exercise all eleven built-in recipes, including preference and offline RL examples, use the smaller compatibility fixture.

```sh
python3 -m robotics_teacher demo private/fixture
python3 -m robotics_teacher build private/fixture/release.json private/all
python3 -m robotics_teacher verify private/all
python3 -m robotics_teacher export-model-data private/all private/train.jsonl
```

## From a UI export

Use one reviewed `memory/v1` card or `workbench.v1` notebook. Keep the original in private storage. This command assumes an authored synthetic fixture and a single independent session. Replace those declarations only after reviewing the actual source and rights.

```sh
python3 -m robotics_teacher adapt private/card.json private/review \
  --license authored --group demo-01 --origin synthetic --consent
python3 -m robotics_teacher inspect private/review/release.json
python3 -m robotics_teacher build private/review/release.json private/selected
```

Media are excluded by default. To authorize them, repeat adaptation in a new directory with `--include-media`. Whole Memory backups are rejected. The adapter excludes location, tags, vectors and drafts. Text, audio and image metadata may still be sensitive. A corrected part stays a revision history. The adapter never derives actions, preferences, rewards or transcripts from observations.

A local exercise using the apps’ actual export handlers with simulated capture and synthetic inputs produced one Memory text row and two Workbench text rows. Adding media produced three and four rows respectively, including one alignment per image. The test ran against a simulated DOM and storage. Both images matched the fixture byte for byte.

## Installation and verification

For the optional command-line installation, use a fresh environment. The build tool and optional extras require an available package cache or a package index. The default source commands above are self-contained.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/robotics-teacher showcase
python3 -m unittest discover -s tests -v
```

The optional PDF reader uses pypdf 6.14.2 in a subprocess on macOS and Linux. It requires selectable text on every page. OCR, encrypted files and empty pages are unsupported. For a second numeric consumer, use NumPy on a compatible Python such as 3.12.

```sh
.venv/bin/python -m pip install '.[pdf]' 'numpy==2.6.0'
.venv/bin/robotics-teacher showcase --pdf --output private/with-pdf
.venv/bin/python -m examples.fit_numpy private/with-pdf
```

## Architecture and limits

```mermaid
flowchart LR
  A[Local files] --> B[Consent and digest checks]
  B --> C[Decode approved fields]
  C --> D[Versioned recipe candidates]
  D --> E[Partition and check overlap]
  E --> F[Local review]
  F --> G[Verified bundle]
  G --> H[Trainer projection]
  G --> I[Compare with prior releases]
```

```mermaid
flowchart RL
  A[Trainer row] --> B[Table and ordinal]
  B --> C[Source ID and group]
  C --> D[Declaration digest]
  D --> E[Original file and record]
  C --> F[Permission and origin]
```


1. `exports` turns a single selected UI export into local review files. The manifest declares checksums, license, purpose, consent and group.
2. `adapters`, `pdf` and `timeline` decode sources. Local callers can register trusted versioned text adapters. A manifest cannot import code.
3. `contracts` validates candidate records and compatible phases. `splits` tracks duplicate and episode boundaries. `review` can preview everything in temporary storage and report independent rejection reasons.
4. `compiler` stages and verifies the whole bundle before publication to a new local directory. `training` checks the numeric projection against the original rows. The [recipe guide](docs/recipes.md) specifies how to choose a target and interpret its provenance.

Partition checks treat `3` and `3.0` as the same number in demonstrations and forecast windows. Rows retain the original decoded values. Verification also checks forecast events against their context, episode continuity, terminal flags and agreement between imitation and offline RL views. When tracing an episode with `inspect --manifest`, the inspector reads and checks each original frame referenced by the selected row.

Use trusted local files and one writer. Never commit generated releases. SHA-256 confirms consistency with the pin you supply. Keep the index digest separately and verify it before training. There is no signature, encryption or automatic rights verification. Opaque binaries preserve their original bytes and require a decoder. Duplicate checks cover exact and normalized cases within a release. Paraphrases, transformed images and overlap across independent releases require separate review.

## Integration and distribution

- `compare OLD NEW` checks two verified versions for moved evaluation data. `export-chat` produces role/content JSONL. `export-svm` produces numeric LIBSVM regression data. See the [recipe contracts](docs/recipes.md).
- `export-model-data` bridges a bounded training corpus into the independent [model-data ingestion API](https://github.com/alvarovillalbaa/model-data/blob/7bea491b3c633af7388913fb29f4bfa31640077d/docs/specs/ingestion-v1.md). See the [round-trip example](examples/model_data_smoke.py).
- Read the [security policy](SECURITY.md), [development roadmap](docs/roadmap.md), [dependency notices](docs/notices.md) and [attribution](NOTICE).

Version 0.3.0 remains a private review candidate. The [Apache-2.0 text](LICENSE) is a proposal for owner review. Distribution awaits confirmation of ownership, licensing and visibility.

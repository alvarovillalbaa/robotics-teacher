# Development roadmap

These items are pending. Keep the fixture commands and release-v1 compatibility in every change.

| Priority | Outcome | Acceptance |
|---|---|---|
| P0 | Clear the private distribution review | Confirm provenance, author permissions, proposed project license, packaged notices and repository visibility before publishing anything. |
| P0 | Harden admission of third-party documents | Run isolated parsers on a bounded public fixture suite. Record peak memory, rejections and failure cleanup before enabling any new default decoder. |
| P1 | Make review practical on larger archives | Benchmark peak memory and disk usage at fixed input sizes. Replace the in-memory duplicate map when it dominates. Require byte-identical small releases and bounded failure. |
| P1 | Validate one external chat trainer | Use a pinned local framework and toy tokenizer to compare turn masks, target lengths and batch boundaries against the fixture, with no network in the test. |
| P1 | Broaden release history checks | Compare a proposed training snapshot with every historical holdout. Test moved, renamed, translated and cropped derivatives with explicit review decisions. |
| P2 | Establish independent evaluations beyond synthetic signals | Review rights for an external benchmark, define groups before training, lock metrics and document failures on distribution shifts. |

Each item should land independently with a tested path back to the prior CLI and original manifests. Preserve earlier release digests outside generated output.

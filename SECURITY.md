# Security and privacy

This project compiles local datasets. A source may carry private text, faces, voices, metadata or proprietary code. Review all records, attachments, licenses and purposes before selecting a method. A consent flag records a decision supplied by the operator.

## Reporting

Send a minimal synthetic reproduction to the repository owner through a private channel. Use GitHub private vulnerability reporting if the repository has it enabled. Include the affected commit or wheel version, operating system, Python version, expected behavior and observed result. Do not send private inputs, keys, model weights, raw user identifiers or live training exports. Keep reports out of public issues until coordinated disclosure.

## Running safely

- Keep source snapshots, generated tables, logs, pins and all evaluation partitions private. Use fresh output locations and a single writer. Stop if files can change under the compiler.
- Manifests use relative regular files, approved methods and pinned bytes. An input URI is attribution only. Never load a third-party Python decoder without reviewing it. Python extensions run with your process permissions.
- Use small, trusted local documents. PDF extraction adds a subprocess, optional dependency and resource limits. A subprocess can access local files. Untrusted parsers require additional isolation outside this application.
- Preserve the index fingerprint independently. Supply it to `verify` and trainer exports. A digest next to a modified file cannot establish who approved the material. Releases are unsigned and unencrypted.
- Keep one group per dependent family, including versions and translations. Compare every prior evaluation set before reusing data. Digest and normalized-text checks cannot detect all related samples.
- Review tool transcripts as data. Never replay actions automatically. Keep generated and inferred examples separate from observed data. Limit outputs to the fields needed for each trainer.
- If permission changes, stop use, locate affected rows via the source ledger, rebuild authorized batches and handle external copies and models separately. Changing a manifest leaves prior artifacts untouched.

## Maintenance

The private review branch is the active test target. Run the synthetic tests in [CONTRIBUTING.md](CONTRIBUTING.md) after changing an adapter, size limit, partition policy or trainer interface. Verify licenses, implementation and dependency provenance before distribution. No release support schedule has been announced.

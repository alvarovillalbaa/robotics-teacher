# Contributing to a private review

Use a feature branch, keep the CLI and release-v1 inputs compatible, and include a minimal synthetic fixture with each change. Keep originals, credentials, training exports and model weights outside Git.

1. For a decoder, document the byte limit, evidence retained, normalization and reason for rejection. Reject unexpected data instead of filling in supervision.
2. For a recipe, list required evidence, supported phases, trainer choices and validation. Update the version when compatibility changes.
3. Exercise tampering, malformed input, cross-split derivatives, missing consent and deterministic replay. Run `python3 -m unittest discover -s tests -v`, `python3 -m robotics_teacher showcase`, `python3 -m robotics_teacher evaluate`, `python3 -m examples.project_records` and `git diff --check`. Install the PDF extra to run its integration test.
4. Review the complete diff, generated wheel contents and provenance. Update both the English entry point and Spanish guidance where affected.

The proposed Apache-2.0 terms are under review. Coordinate contributions and distribution with the owner before sharing any source or artifact publicly.

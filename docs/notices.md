# Distribution review

The original delivery tag has no project license. [Apache-2.0](../LICENSE) is included in this branch as a private proposal. Keep distribution private while the owner confirms rights to the code, demo material and history and chooses a project license. No third-party module, user export, media fixture from another app or external dataset is vendored in this repository.

The default runtime uses the Python standard library. The following separately installed tools were checked against their local distribution metadata and license files during the review.

| Package | Use | Declared licenses |
|---|---|---|
| setuptools 84.2.1 | build backend | MIT |
| pypdf 6.14.2 | optional PDF reader | BSD-3-Clause |
| NumPy 2.6.0 | optional least-squares example | BSD-3-Clause, 0BSD, MIT and CC0-1.0, with platform-specific component notices in the wheel |

Retain the upstream license and notice files if redistributing those packages. The model-data bridge passes a bounded file to an independent consumer. It requires a separate checkout for the optional test. Data licenses and consent must be reviewed independently of any software license.

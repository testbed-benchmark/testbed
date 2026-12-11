# Changelog

All notable changes to TestBED are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `testbed.core.legacy`, which downloads the policies trained for the TestBED
  paper from the Hugging Face Hub (`download_legacy_run`) and loads them
  (`legacy_run_config`, `designer_from_legacy_run`). The paper's runs were
  trained on the `ICLR_submission` branch, so they are translated explicitly as
  they load; see the Pretrained Checkpoints guide.
- `testbed.core.load.designer_from_checkpoint`, which rebuilds a designer from
  a run's config and checkpoint already in memory.

### Changed

- The `full` extra now includes `huggingface_hub`.

## [0.1.0] - 2026-11-02

Initial release.

[Unreleased]: https://github.com/testbed-benchmark/testbed/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/testbed-benchmark/testbed/releases/tag/v0.1.0

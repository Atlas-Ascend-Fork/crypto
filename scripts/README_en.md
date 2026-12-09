# Utility Scripts

English | [简体中文](README.md)

Repository-wide CI scripts live in [.gitcode/scripts](../.gitcode/scripts/). Each component keeps its own scripts in its `scripts/` directory.

Planned scripts:

- **Test-vector retrieval**: download NIST ACVP, Wycheproof, and GM/T standard vectors and verify their hashes. Vector files are not checked into the repository.
- **Layer dependency checks**: ensure that `algorithms/` and `primitives/` do not bypass `math/` by implementing mathematical operations themselves.
- **Build artifact dependency checks**: ensure that the core library does not link against third-party dependencies of the adapter layer.

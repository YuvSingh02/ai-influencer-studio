# How changes are made

1. **Branch** from `main`: `feat/…`, `fix/…`, `docs/…`, `chore/…`.
2. **Commits** follow [Conventional Commits](https://www.conventionalcommits.org/): `feat(engine): add whoosh sfx`, `fix(qc): …`, `docs: …`.
3. **Test** before opening a PR: syntax check, and for model or prompt changes a sample sheet (same seeds, before vs after).
4. **Pull request** into `main` with what changed, how it was tested, and anything not yet tested (e.g. needs a GPU). Squash-merge.
5. **Changelog**: add the change under `[Unreleased]` in `CHANGELOG.md`.
6. **Release**: move `[Unreleased]` to a version, tag `vX.Y.Z` on `main` (MAJOR = breaking, MINOR = new features, PATCH = fixes).

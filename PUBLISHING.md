# Publishing Syringe

This guide is for maintainers.

> **Status:** Syringe is not on PyPI yet. The package name and automated publishing are tracked in [#20](https://github.com/ajayanilkumar/Syringe/issues/20). Until then, a release is a git tag and a GitHub release.

## Version numbers

Syringe uses [Semantic Versioning](https://semver.org/):

- **Patch** (`0.1.0` to `0.1.1`): bug fixes and documentation
- **Minor** (`0.1.0` to `0.2.0`): new features. Before `1.0.0`, this can include breaking changes, which must be called out in the changelog
- **Major** (`1.0.0` and later): breaking changes

The version is set in two places, and they must match:

- `version` in `pyproject.toml`
- `__version__` in `syringe/__init__.py`

## Release steps

The examples use `0.1.0`. Replace it with your version.

### 1. Prepare the release

On a branch such as `chore/release-0.1.0`:

1. Update both version numbers.
2. In [CHANGELOG.md](CHANGELOG.md), move the `Unreleased` entries under a new heading with the version and date.
3. Run `python -m pytest -q`.
4. Open a PR and merge it.

### 2. Check the build

From an up-to-date `main` with no local changes:

```bash
python -m pip install build twine
python -m build --outdir /tmp/syringe-0.1.0
python -m twine check /tmp/syringe-0.1.0/*
```

Install the wheel in a new environment, from outside the repository so Python can't import the local source:

```bash
python -m venv /tmp/syringe-check
cd /tmp
/tmp/syringe-check/bin/pip install /tmp/syringe-0.1.0/*.whl
/tmp/syringe-check/bin/python -c "import syringe; print(syringe.__version__)"
```

### 3. Tag and release

Back in the repository:

```bash
git tag -a v0.1.0 -m "Release v0.1.0"
git push origin v0.1.0
gh release create v0.1.0 --title "v0.1.0" --notes "Paste the changelog entry here"
```

### 4. Publish to PyPI

Not available yet. Once [#20](https://github.com/ajayanilkumar/Syringe/issues/20) is done, document the workflow, approval step and install check here.

## Fixing a bad release

Don't move or reuse a published tag. Fix the problem, release a new patch version, and add a note to the bad GitHub release that points to the fixed one.

After PyPI publishing starts, also yank the bad version there. A version uploaded to PyPI can't be replaced.

## Checklist

- [ ] Both version numbers match
- [ ] Changelog has the version, date and any breaking changes
- [ ] No test failures beyond those listed in [CONTRIBUTING.md](CONTRIBUTING.md#running-tests)
- [ ] The wheel installs and imports in a clean environment
- [ ] The release PR is merged
- [ ] The tag is pushed and the GitHub release is published

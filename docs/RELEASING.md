# Releasing LocalDeploy

GitHub releases publish the Python package to PyPI, the container image to GHCR, and `server.json` to the [MCP registry](https://registry.modelcontextprotocol.io), where agents and their apps look for servers. The wheel and source archive are also attached to the GitHub release. PyPI and the registry use OpenID Connect, so the repository does not store a token for them.

## Prepare a release

1. Update `localdeploy/__init__.py::__version__` and both versions in `server.json`, and add the matching section to `CHANGELOG.md`.
2. Run the local checks from a clean checkout.
3. Merge the release change to `main` and wait for CI.
4. Create a GitHub release whose tag is exactly `v<package-version>`, for example `v0.8.0`.

Local checks:

```powershell
python -m ruff check .
pytest -q
cd ui
npm ci
npm run build
cd ..
python scripts\egress_selftest.py
python -m build
python -m twine check dist/*
```

The publishing workflows check that the tag and package version match. PyPI uses OpenID Connect to request a short-lived token. GHCR uses the release workflow's repository-scoped token.

After the workflow completes, verify the package from a clean environment outside the repository:

```powershell
python -m venv release-check
.\release-check\Scripts\python.exe -m pip install localdeploy==0.8.0
.\release-check\Scripts\localdeploy.exe --version
```

Use the released version in place of `0.8.0`. The registry's entry (its two versions are the released one):

```bash
curl "https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.oney-erge/localdeploy"
```

Verify the container separately:

```bash
docker pull ghcr.io/oney-erge/localdeploy:0.8.0
```

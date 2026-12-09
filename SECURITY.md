# Security

Report a vulnerability through GitHub's private vulnerability reporting on this repository (Security tab, "Report a vulnerability"). Do not open a public issue for one.

Areas that matter most:

- `expansion_signals/urlguard.py`: the private-address check that stops the fetcher reaching internal hosts.
- `expansion_signals/serve_try.py` and `api/try.py`: the hosted try page spends the deployer's `ANTHROPIC_API_KEY`. Run it only on a key in a workspace with a hard monthly limit.
- `expansion_signals/people_store.py`: people data from a vendor must stay in a git-ignored folder.

# backbook

Reads your customers' public press pages and careers feeds, keeps only signals whose whole quote appears in the text it read, cross-references them against your company's public coverage pages, and drafts expansion leads for an account manager to accept, reject or edit.

This repository ships code and configuration only. It contains no scraped pages, model runs, labels or customer data; every run writes its own data under the folder you point it at.

## Setup

Python 3.12, [uv](https://docs.astral.sh/uv/), and your own `ANTHROPIC_API_KEY` for the stages that call a model.

```
uv sync
cp config/merchants.example.md config/merchants.md   # then list your own customers
uv run backbook probe          # fetchability only; never stores page text
uv run backbook fetch          # saves pages under data/cache (git-ignored)
uv run backbook items          # picks the dated paragraphs that mention a signal keyword
uv run backbook extract --dry-run   # the prompt and the number of calls, no call
uv run pytest
```

`BACKBOOK_HOME=/path/to/folder` points every command at another folder holding `config/`, `data/`, `exhibit/` and `evals/`. `BACKBOOK_DATA` overrides the data folder alone.

## Settings to review before use

- `config/vendor.json` is your company: name, site, what it is, the customer team a first touch goes to, and each product's first-touch template. The example is a fictional payments company, Acme Pay.
- `config/taxonomy.md` is the signal list: types, the keyword patterns that pick paragraphs, and the product each type points at. `config/role-map.json` holds the people-stage titles and weights.

## Hosting the try page

`api/try.py` and `vercel.json` host the try page on Vercel. A deployment ships your own `data/accounts.json` and `data/coverage.json` (run `probe` and `xref` first), and needs a key in a workspace with a hard monthly limit, because anyone with the link can spend it.

## Tests

`uv run pytest` runs on `tests/fixtures/data`, a fictional company written by the real stages with a scripted model. No network, no key.

## Safety

- Fetching follows `robots.txt`, waits between requests and refuses private addresses (`backbook/urlguard.py`).
- Model spend stops at `--max-usd`.
- People data from a vendor goes to `data/people/` (or `$BACKBOOK_PEOPLE`), which git ignores; the stage refuses any folder git would track.
- Public pages are other organisations' content. `data/`, `evals/` and `exhibit/data.js` are git-ignored so a run's scraped text, model output and labels stay on your machine.

## Licence

MIT, see `LICENSE`.

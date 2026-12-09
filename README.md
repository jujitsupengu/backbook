# expansion-signals: GTM expansion-lead signals from your customers' public press pages

Reads your customers' public press pages and careers feeds, keeps only signals whose whole quote appears in the text it read, cross-references them against your company's public coverage pages, and drafts expansion leads for an account manager to accept, reject or edit.

This repository ships code and configuration only. It contains no scraped pages, model runs, labels or customer data; every run writes its own data under the folder you point it at.

## Your company, from its domain

```
export ANTHROPIC_API_KEY=...
export EXPANSION_HOME=~/leads/yourco          # one folder per company; this repository's own folders are never written
uv run expansion-signals company yourco.com --max-usd 1             # reads your site, proposes products and a signal list, stops
# read $EXPANSION_HOME/data/profile.json, edit it if needed, then:
uv run expansion-signals company yourco.com --max-usd 1 --confirm   # customers, their press pages, signals, leads, review page
open $EXPANSION_HOME/exhibit/index.html
```

It finds the customers your own public pages name (each kept only with a sentence found whole on the page), each
customer's press page (a site the model guesses is read only when its home page names the customer and the model,
shown that home page, says it is the same organisation; otherwise the customer is "not found" with the reason),
and drafts a first email for each dated announcement that points at a product you sell. Nobody has labelled a new
company's paragraphs, so every accuracy count on the review page reads "unmeasured". `--max-usd` caps each paid
stage. A stopped run resumes when the same command is run again. Strike a wrong customer in
`data/accounts.json` (`"kept": false` with your reason) and it stays struck.

## Setup

Python 3.12, [uv](https://docs.astral.sh/uv/), and your own `ANTHROPIC_API_KEY` for the stages that call a model.

```
uv sync
cp config/merchants.example.md config/merchants.md   # then list your own customers
uv run expansion-signals probe          # fetchability only; never stores page text
uv run expansion-signals fetch          # saves pages under data/cache (git-ignored)
uv run expansion-signals items          # picks the dated paragraphs that mention a signal keyword
uv run expansion-signals extract --dry-run   # the prompt and the number of calls, no call
uv run pytest
```

`EXPANSION_HOME=/path/to/folder` points every command at another folder holding `config/`, `data/`, `exhibit/` and `evals/`. `EXPANSION_DATA` overrides the data folder alone.

## Settings to review before use

- `config/vendor.json` is your company: name, site, what it is, the customer team a first touch goes to, and each product's first-touch template. The example is a fictional payments company, Acme Pay.
- `config/taxonomy.md` is the signal list: types, the keyword patterns that pick paragraphs, and the product each type points at. `config/role-map.json` holds the people-stage titles and weights.

## Hosting the try page

`api/try.py` and `vercel.json` host the try page on Vercel. A deployment ships your own `data/accounts.json` and `data/coverage.json` (run `probe` and `xref` first), and needs a key in a workspace with a hard monthly limit, because anyone with the link can spend it.

## Tests

`uv run pytest` runs on `tests/fixtures/data`, a fictional company written by the real stages with a scripted model. No network, no key.

## Safety

- Fetching follows `robots.txt`, waits between requests and refuses private addresses (`expansion_signals/urlguard.py`).
- Model spend stops at `--max-usd`.
- People data from a vendor goes to `data/people/` (or `$EXPANSION_PEOPLE`), which git ignores; the stage refuses any folder git would track.
- Public pages are other organisations' content. `data/`, `evals/` and `exhibit/data.js` are git-ignored so a run's scraped text, model output and labels stay on your machine.

## Licence

MIT, see `LICENSE`.

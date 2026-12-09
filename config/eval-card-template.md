# Eval card: the back-book tool

{read_by}

Written by `expansion-signals eval`. A re-run that changes anything here resets the `read_by` line.

## 1 What it tests

Whether the tool flags the paragraphs of a merchant's public press that one person blind-labelled as sales signals.

## 2 The traces

Run files under `data/runs/`, one per run, each recording its model, prompt hash, commit, constants and labels hash. The first set sits directly under `data/runs/`, and a second model's set under its own folder there.

## 3 The cases

cases: {items} take {take} decline {decline} unsure {unsure}. Every take with a type is a case to find and every decline a case not to pick. An unsure counts as a no by flag and type, the rule set before any run, and sits in no box on the later four-box reading.
synthetic_share: 0/{items}. Every case is a real public paragraph, numbered with no model involved.
worked: {worked}

## 4 The risks

- One person labelled the pool: the labeller, who has not worked in revenue operations. An account manager relabelling it is the pilot's first step.
- Eight of the first 31 labels were saved faster than 40 characters a second, and they stand as saved at the labeller's choice.
- The first 31 labels were made under earlier rule wording, and the bars are read on all the pooled paragraphs. A label corrected after a rule change sits in its own file and is listed in part 6, with the reading on the labels as first saved.
- The keyword list decides which paragraphs anyone sees, so found is out of the pool and not out of the page.
- The merchants were chosen on probe numbers for a readable newsroom, not at random, and 15 of the 50 labels added for the larger pool come from one of them, Proseware.
- The 34 labels on new merchants took about 4.25 minutes, about 7.5 seconds each.
- 7 of the 15 merchants added for breadth gave no paragraph, so the breadth is 8 merchants.
- The pool was cut with the keyword list unchanged, so the wider payment rule may miss paragraphs the keywords never surfaced.
- A second read against a written rule sheet, where there is one, was made after the runs by the same person, who had seen summary results.
- contamination: the blind labels were saved before any run. The eval refuses a run on other labels, or one that started before the last label. The model sees item text only.

## 5 The checks

- code quote_on_page: `guard.verify_quote`, at extract time and again here against `items.json`.
- code signal_type_on_list and date_in_window: `guard.judge_signal`.
- code no_person_field: the record shapes in `schemas.py` hold no field about a person and forbid extras. A quote is verbatim public text and can hold a name.
- code cross_reference_pass: the `CrossReference` shape cannot pass without a dated row, covered and not in use.
- judge second_vendor: not validated, directional.

## 6 The results

frame: {frame} They show how the tool fails and do not state a rate.

{results}

{boxes}

{list_frame}

{failures}

Judge agreement: {judge}

## 7 The comparison

{comparison}

{others}

## 8 The status

status: directional. One labeller, {to_find} signals to find in the pool, and a judge not validated.
prd_row: exploratory

## 9 When to retire it

retire: when an account manager has relabelled the pool, or when two versions in a row meet the bars.

## 10 The run history

{history}

## 11 What the numbers allow

claim: failure-discovery

They allow one statement: these are the failures the tool showed on {merchants} real merchants' public paragraphs, judged by one person, before any pilot. They do not give a production rate, and they do not say how the tool would do on merchants without a readable newsroom or against an account manager's judgment.

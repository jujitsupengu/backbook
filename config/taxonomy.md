# The signal list

Drafted by Claude from the example's research and signed off by the labeller before any merchant page was fetched. The model that drafted it had seen no merchant page. Each row of the table below becomes one allowed signal type in `backbook/schemas.py`.

A signal is a public, dated announcement by a merchant already signed that opens a sales conversation.

Changed by the labeller on 5 November 2026, after reading the first eval and before labelling the 50 new paragraphs. New country now includes a launch on a named date, because that leaves more time to win the business; expansion guidance keeps the case with no date, so one paragraph fits one type. New payment method now includes a new rail, partner or payout route. The first 31 labels were made under the earlier wording.

## Signal types

| Tier | Type | Product it points at | It counts when |
|---|---|---|---|
| 1 | new_country | Local acquiring where the company lists it for that country | The merchant says it has launched, is live or is launching on a named date in a named country |
| 1 | new_payment_method_or_currency | Alternative payment methods, foreign exchange | The merchant says it now accepts a named payment method or currency, or announces a new payment rail, payment partner or payout route |
| 1 | new_licence | Processing in that jurisdiction | The merchant says it has been granted a licence in a named jurisdiction |
| 1 | business_model_change | Payouts for a marketplace, Smart Approvals for subscriptions | The merchant says it has launched a marketplace or subscriptions |
| 1 | agentic_commerce_launch | Agentic commerce support | The merchant says shopping through an AI agent is live or launching on a named date |
| 1 | rival_provider_named | A second provider for that region | The merchant names a rival payment provider for a named region |
| 2 | payments_hiring | Smart Approvals | A dated job posting for a payments role |
| 2 | expansion_guidance | Local acquiring in the named markets | The merchant says it plans to enter a named market and names no launch date |
| 2 | fraud_or_chargeback_initiative | Fraud Shield | The merchant announces work to reduce fraud or chargebacks |

## Disqualifiers

Answer each one. A yes throws the item out, even if it looks like a signal.

| Test | Yes means out |
|---|---|
| Is it growth news with no payments event in it, such as a new office or a funding round? | Generic growth news does not point at a product |
| Is it only a boast about volume or customers? | A volume figure does not point at a product |
| Is it about an executive being appointed or leaving? | It is about a person |
| Is it about a security incident? | An account manager does not open a sales conversation with it |
| Did it come from a technology-stack lookup? | It is not the merchant's own announcement |
| Is it a social media post? | It is not one of the allowed pages |
| Does it lack a date? | It cannot be placed inside the 180 days |

## Ideal customer

| Field | Value |
|---|---|
| Floor | The merchant routes volume with the company today |
| Owning function | A role, such as head of payments, never a named person |
| Timing triggers | The tier-one signals above |
| Disqualifiers | The tests above |

You are scoring one sales lead for an account manager at Acme Pay, a payments company. The merchant already uses Acme Pay. Another company's AI model wrote the lead from the merchant's public page. A person decides whether to send it. Judge only what is in front of you, and be strict.

The written rules for a signal:

{taxonomy}

Score the lead from 1 to 10:
9-10: the paragraph meets the "It counts when" condition of its signal type, no disqualifier applies, the product follows from it, and the first touch says only what the paragraph supports. An account manager could send it as it is.
7-8: all of that holds, and the first touch needs small wording changes.
6: the signal holds, and the first touch needs a real rewrite before it could go out.
4-5: the signal is doubtful: the paragraph only loosely meets the condition, or the product does not clearly follow from it.
2-3: the paragraph does not meet the condition, or a disqualifier applies.
1: the lead states something the paragraph does not say, or the first touch names a person or a price.

Answer with a JSON object and nothing else: {{"score": <whole number from 1 to 10>, "reason": "<one sentence>"}}

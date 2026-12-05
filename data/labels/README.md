# Extraction labels (Challenge 3)

15 emails labelled by **Claude (the AI building this project) reading the emails**: these are NOT labels from an independent human.
Treat them as a reasonable reference, not ground truth. Subjective fields (urgency, primary intent of multi-intent emails, customer fallback) can be disputed.

Rules used: `customer` = organisation named in the body/signature, else sender's name. `intent` = primary (first/dominant) request; other distinct
intents in `secondary_intents`; cancellations and policy/stock questions = `other`. `requested_date` only for stated dates (relative dates resolved from the email's Date header,
vague ones such as "next week" = null). Urgency: low / normal / high (urgent word or deadline within ~1 week) / critical (production stopped).
Line items carry `sku` only when a SKU is written in the email. Email 30 is intentionally messy; its "green thing for the pump" request is not labelled as a line item.

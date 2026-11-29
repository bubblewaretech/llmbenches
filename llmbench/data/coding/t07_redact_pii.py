TASK = {
    "id": "redact_pii",
    "title": "PII redaction with validation rules",
    "difficulty": "medium",
    "entry_point": "redact",
}

PROMPT = r'''
Implement `redact(text: str) -> str` that replaces personal data in free text with tags. Apply the
four passes below IN THIS ORDER, each on the output of the previous pass. Everything not matched is
left exactly as it was.

1. Emails -> "[EMAIL]". An email is: a local part of one or more characters from
   [A-Za-z0-9._%+-], then "@", then one or more domain labels each followed by a ".", then a final
   label (the TLD) of 2+ ASCII letters. A domain label is 1+ characters from [A-Za-z0-9-] that does
   not start or end with "-". Match the longest possible email starting at the leftmost position.
   (A sentence-ending "." after the TLD is therefore not part of the email.)

2. US Social Security numbers -> "[SSN]". Form: ddd-dd-dddd (ASCII digits), where the first group is
   not 000, not 666 and not 900-999; the middle group is not 00; the last group is not 0000. The
   match must not be immediately preceded or followed by a digit or a "-".

3. Payment card numbers -> "[CARD]". Either 16 consecutive digits, or four groups of 4 digits
   separated by single spaces or by single hyphens (the same separator throughout). The match must
   not be immediately preceded or followed by a digit or a "-". Only redact if the 16 digits pass the
   Luhn checksum; otherwise leave the text unchanged.

4. US phone numbers -> "[PHONE]". Exactly these shapes, where AAA is an area code whose first digit
   is 2-9, and every other letter stands for any digit:
       AAA-EEE-NNNN     AAA.EEE.NNNN     (AAA) EEE-NNNN
   each optionally preceded by the country prefix "+1 " (plus, one, space), which is then included
   in the redaction. The match must not be immediately preceded by a digit or "+", nor immediately
   followed by a digit.
'''

REFERENCE = r'''
import re

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}")
_SSN = re.compile(r"(?<![\d-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\d-])")
_CARD = re.compile(r"(?<![\d-])(?:\d{4}([ -])\d{4}\1\d{4}\1\d{4}|\d{16})(?![\d-])")
_PHONE = re.compile(
    r"(?<![\d+])(?:\+1 )?(?:\([2-9]\d{2}\) \d{3}-\d{4}|[2-9]\d{2}-\d{3}-\d{4}|[2-9]\d{2}\.\d{3}\.\d{4})(?!\d)"
)

def _luhn(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0

def redact(text):
    text = _EMAIL.sub("[EMAIL]", text)
    text = _SSN.sub("[SSN]", text)
    def card(m):
        digits = re.sub(r"\D", "", m.group(0))
        return "[CARD]" if _luhn(digits) else m.group(0)
    text = _CARD.sub(card, text)
    text = _PHONE.sub("[PHONE]", text)
    return text
'''

CASES = [
    ("plain email", lambda f: f("Email me at jane.doe+work@mail.example.com today."),
     "Email me at [EMAIL] today."),
    ("email in brackets with sentence period", lambda f: f("Reach <bob_99@sub-domain.org>."),
     "Reach <[EMAIL]>."),
    ("email trailing period and case", lambda f: f("Write to J.Smith@Example.CO.uk."),
     "Write to [EMAIL]."),
    ("all phone shapes",
     lambda f: f("Call 555-123-4567, (555) 123-4567, 555.123.4567, +1 555-123-4567 or +1 (555) 123-4567."),
     "Call [PHONE], [PHONE], [PHONE], [PHONE] or [PHONE]."),
    ("invalid phones untouched",
     lambda f: f("Codes 155-123-4567 and 555-1234-567 and 5551234567 and 555-123-45678 and 555-123.4567."),
     "Codes 155-123-4567 and 555-1234-567 and 5551234567 and 555-123-45678 and 555-123.4567."),
    ("valid and invalid SSNs",
     lambda f: f("SSN 123-45-6789; invalid 000-12-3456, 666-12-3456, 912-34-5678, 123-00-6789, 123-45-0000."),
     "SSN [SSN]; invalid 000-12-3456, 666-12-3456, 912-34-5678, 123-00-6789, 123-45-0000."),
    ("SSN boundaries",
     lambda f: f("ref 1123-45-6789 and 123-45-6789-1 and ID-123-45-6789 but 234-56-7890!"),
     "ref 1123-45-6789 and 123-45-6789-1 and ID-123-45-6789 but [SSN]!"),
    ("cards with Luhn check",
     lambda f: f("Visa 4111 1111 1111 1111, MC 5500-0000-0000-0004, raw 4111111111111111, "
                 "bad 4111111111111112, mixed 4111 1111-1111 1111."),
     "Visa [CARD], MC [CARD], raw [CARD], bad 4111111111111112, mixed 4111 1111-1111 1111."),
    ("17 digits is not a card", lambda f: f("acct 41111111111111111 end"), "acct 41111111111111111 end"),
    ("email wins over phone", lambda f: f("555-123-4567@example.com is an address"),
     "[EMAIL] is an address"),
    ("mixed record",
     lambda f: f("Pt: J. Roe, SSN 078-05-1120, tel (212) 555-0199, card 4012-8888-8888-1881, j.roe@clinic.example.net"),
     "Pt: J. Roe, SSN [SSN], tel [PHONE], card [CARD], [EMAIL]"),
    ("plus-prefixed without country code", lambda f: f("Dial +44 207-555-0100 now"),
     "Dial +44 [PHONE] now"),
    ("no PII", lambda f: f("Nothing to see: 12-34, a@b, 2024-01-01."), "Nothing to see: 12-34, a@b, 2024-01-01."),
    ("empty", lambda f: f(""), ""),
]

import re
import numpy as np

# ------------------------
# REGEX DEFINITIONS
# ------------------------
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
PHONE_REGEX = re.compile(r"(\+?\d[\d\-\s().]{6,}\d)")
URL_REGEX = re.compile(
    r"(https?://[^\s]+|www\.[^\s]+|[a-zA-Z0-9\-]+\.[a-zA-Z]{2,}(/[^\s]*)?)"
)

JOB_KEYWORDS = [
    "manager", "director", "engineer", "consultant", "founder",
    "ceo", "cto", "cfo", "chief", "head", "lead", "officer",
    "designer", "developer", "marketing", "sales", "analyst",
    "vp", "president", "executive", "specialist", "associate"
]

COMPANY_SUFFIXES = [
    "inc", "corp", "co", "ltd", "llc", "pvt", "gmbh", "plc", "llp",
    "private", "limited"
]

# Common Indian address tokens
INDIA_ADDRESS_TOKENS = [
    "nagar", "layout", "colony", "enclave", "sector", "phase",
    "block", "road", "rd", "street", "st", "main", "cross", "circle",
    "avenue", "ave"
]

INDIA_STATE_NAMES = [
    "andhra pradesh", "arunachal pradesh", "assam", "bihar",
    "chhattisgarh", "goa", "gujarat", "haryana", "himachal pradesh",
    "jharkhand", "karnataka", "kerala", "madhya pradesh",
    "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland",
    "odisha", "punjab", "rajasthan", "sikkim", "tamil nadu",
    "telangana", "tripura", "uttar pradesh", "uttarakhand",
    "west bengal", "delhi", "nct of delhi", "jammu and kashmir",
    "ladakh"
]


# ------------------------
# HELPERS
# ------------------------
def normalize_phone(phone: str) -> str:
    """Keep digits and leading +, remove other symbols."""
    phone = phone.strip()
    # Keep leading '+' if present
    if phone.startswith("+"):
        return "+" + re.sub(r"\D", "", phone[1:])
    return re.sub(r"\D", "", phone)


def score_phone_india(phone: str) -> int:
    """
    Score how likely a phone is a primary Indian mobile:
    higher score = more likely to be main contact.
    """
    digits_only = re.sub(r"\D", "", phone)

    score = 0
    if phone.startswith("+91"):
        score += 3
    if len(digits_only) == 10:
        score += 2
        if digits_only[0] in "6789":  # typical Indian mobile prefixes
            score += 2
    if len(digits_only) in (11, 12) and digits_only.startswith("91"):
        score += 1
    # Landline patterns (std code + number) still get some score
    if "-" in phone or " " in phone:
        score += 1
    return score


def normalize_url(text: str) -> str:
    """Light cleanup for common OCR quirks in URLs / www / .com."""
    t = text.strip()
    # Normalize common www variants
    t = t.replace("WWW ", "www.").replace("www ", "www.")
    t = t.replace("wwW", "www").replace("wWW", "www").replace("Www", "www")

    # Remove trailing commas/periods
    t = t.strip(" ,.;")

    # Fix cases like 'example.com,' or 'example.com.' already mostly covered
    # by strip, but keep here if needed later.
    return t


def is_indian_pincode(token: str) -> bool:
    """Check if token looks like an Indian PIN code (6 digits)."""
    return bool(re.fullmatch(r"\d{6}", token.strip()))


def strong_name_pattern(line: str) -> bool:
    """
    Strong regex-ish signal for name-like lines:
    - 1–3 words
    - Start with a capital letter
    """
    line = line.strip()
    if not line:
        return False
    parts = line.split()
    if len(parts) < 1 or len(parts) > 3:
        return False
    for p in parts:
        if not p[0:1].isalpha():
            return False
        if not p[0].isupper():
            return False
    return True


def weak_name_pattern(line: str) -> bool:
    """Backup heuristic when strong pattern fails."""
    parts = line.split()
    if len(parts) < 2 or len(parts) > 4:
        return False
    caps = sum(1 for p in parts if p[:1].isupper())
    return caps >= len(parts) - 1


# ------------------------
# MAIN EXTRACTION LOGIC
# ------------------------
def extract_fields(ocr_items, conf_threshold=0.4, line_y_tolerance=10):
    """
    Improved, India-tuned extraction:
    - Filters low-confidence OCR
    - Groups words into lines
    - Uses regex + heuristics for fields
    - Biases to Indian mobiles, pincodes, address terms
    """

    # ---------------------------------------------------------
    # 1) FILTER LOW-CONFIDENCE OCR ITEMS
    # ---------------------------------------------------------
    filtered_items = [
        item for item in ocr_items
        if item["text"].strip() and float(item.get("conf", 0)) >= conf_threshold
    ]

    if not filtered_items:
        filtered_items = [item for item in ocr_items if item["text"].strip()]

    # ---------------------------------------------------------
    # 2) GROUP WORDS INTO LINES BY POSITION
    # ---------------------------------------------------------
    def word_pos(item):
        bbox = item["bbox"]
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        return np.mean(xs), np.mean(ys)

    filtered_items.sort(key=lambda it: (word_pos(it)[1], word_pos(it)[0]))

    lines = []
    current_line = []
    current_y = None

    for item in filtered_items:
        x_c, y_c = word_pos(item)
        if current_line and current_y is not None:
            if abs(y_c - current_y) <= line_y_tolerance:
                current_line.append((x_c, item["text"]))
                current_y = (current_y * (len(current_line) - 1) + y_c) / len(current_line)
            else:
                current_line.sort(key=lambda t: t[0])
                line_text = " ".join(t[1] for t in current_line).strip()
                if line_text:
                    lines.append(line_text)
                current_line = [(x_c, item["text"])]
                current_y = y_c
        else:
            current_line = [(x_c, item["text"])]
            current_y = y_c

    if current_line:
        current_line.sort(key=lambda t: t[0])
        line_text = " ".join(t[1] for t in current_line).strip()
        if line_text:
            lines.append(line_text)

    full_text = "\n".join(lines)

    # ---------------------------------------------------------
    # 3) PATTERN EXTRACTION: EMAILS, PHONES, URLS, SOCIALS
    # ---------------------------------------------------------
    emails, phones_raw, websites_raw = set(), set(), set()
    linkedin, twitter = None, None
    other_social = []

    for line in lines:
        # Emails
        for m in EMAIL_REGEX.findall(line):
            emails.add(m)

        # Phones
        for m in PHONE_REGEX.findall(line):
            raw = m if isinstance(m, str) else m[0]
            norm = normalize_phone(raw)
            if len(re.sub(r"\D", "", norm)) >= 7:
                phones_raw.add(norm)

        # URLs / websites
        for match in URL_REGEX.findall(line):
            candidate = match[0] if isinstance(match, tuple) else match
            candidate = normalize_url(candidate)
            lc = candidate.lower()

            if "linkedin" in lc:
                linkedin = linkedin or candidate
            elif "twitter" in lc or "x.com" in lc:
                twitter = twitter or candidate
            else:
                websites_raw.add(candidate)

        # Social mentions without explicit URL
        lcl = line.lower()
        if "linkedin" in lcl and not linkedin:
            linkedin = line.strip()
        if ("twitter" in lcl or "x (" in lcl) and not twitter:
            twitter = line.strip()
        if any(s in lcl for s in ["instagram", "ig ", "fb ", "facebook"]):
            other_social.append(line.strip())

    # Rank phones by Indian relevance
    phones_sorted = sorted(phones_raw, key=score_phone_india, reverse=True)

    # Website fallback from email domain
    website = None
    if websites_raw:
        website = list(websites_raw)[0]
    elif emails:
        domain = list(emails)[0].split("@")[-1]
        website = domain

    # ---------------------------------------------------------
    # 4) NAME, COMPANY, TITLE, ADDRESS (INDIA-TUNED)
    # ---------------------------------------------------------
    name = company = title = None
    address_lines = []
    detected_pincode = None
    detected_state = None

    top_lines = lines[:8]

    # TITLE detection
    for line in top_lines:
        if any(k in line.lower() for k in JOB_KEYWORDS):
            title = line
            break

    # COMPANY detection
    for line in top_lines:
        lcl = line.lower()
        tokens = re.split(r"\s+", lcl)
        if any(suff in tokens for suff in COMPANY_SUFFIXES):
            company = line
            break
        if line.isupper() and 2 <= len(line.split()) <= 5:
            company = line
            break

    # NAME detection – strong pattern first, then fallback
    used = {title, company}
    for line in top_lines:
        if line in used:
            continue
        if any(c.isdigit() for c in line):
            continue
        if strong_name_pattern(line):
            name = line
            break

    if not name:
        for line in top_lines:
            if line in used:
                continue
            if any(c.isdigit() for c in line):
                continue
            if weak_name_pattern(line):
                name = line
                break

    # ADDRESS + PINCODE + STATE detection
    for line in lines:
        lcl = line.lower()

        # Detect pincode in line
        for token in re.findall(r"\d+", line):
            if is_indian_pincode(token):
                detected_pincode = token
                if line not in address_lines:
                    address_lines.append(line)

        if any(tok in lcl for tok in INDIA_ADDRESS_TOKENS):
            if line not in address_lines:
                address_lines.append(line)

        # State detection
        for st_name in INDIA_STATE_NAMES:
            if st_name in lcl:
                detected_state = st_name
                if line not in address_lines:
                    address_lines.append(line)

        # Generic catch if line ends with 'India'
        if lcl.strip().endswith("india"):
            if line not in address_lines:
                address_lines.append(line)

    # Deduplicate while preserving order
    seen_addr = set()
    uniq_addr = []
    for l in address_lines:
        if l not in seen_addr:
            seen_addr.add(l)
            uniq_addr.append(l)

    address_full = ", ".join(uniq_addr) if uniq_addr else ""

    # ---------------------------------------------------------
    # FINAL RESULT (SCHEMA UNCHANGED)
    # ---------------------------------------------------------
    return {
        "name": name or "",
        "company": company or "",
        "job_title": title or "",
        "email_primary": list(emails)[0] if emails else "",
        "email_secondary": list(emails)[1] if len(emails) > 1 else "",
        "phone_primary": phones_sorted[0] if phones_sorted else "",
        "phone_secondary": phones_sorted[1] if len(phones_sorted) > 1 else "",
        "website": website or "",
        "address_full": address_full,
        "social_linkedin": linkedin or "",
        "social_twitter": twitter or "",
        "social_other": "; ".join(other_social),
        "raw_text": full_text,
    }

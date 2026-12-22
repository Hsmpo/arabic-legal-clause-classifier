"""Split a contract into candidate clauses (the Milestone 1 segmentation rules)."""
import re
import unicodedata

# A line that starts a new clause: "البند الأول", "المادة 3", "1-", "٢)", or a common legal sub-heading.
HEADING = re.compile(
    r'^\s*(?:[-–—•]\s*)?'
    r'(?:(?:البند|المادة)\s+(?:(?:ال[اأإآء-ي]+)|(?:\d+|[٠-٩]+))\s*[:\-–—.]?'
    r'|(?:\d{1,2}|[٠-٩]{1,2})\s*[-–—.)/]'
    r'|(?:تمهيد|مقدمة|القيمة الإيجارية|مدة الإيجار|التأخير في دفع الإيجار|الشرط الجزائي|الاختصاص القضائي)\s*[:：-])'
    r'(?:\s|$)', re.I)


def split_contract(text: str) -> list:
    """Return the list of candidate clauses of one contract, in order."""
    text = unicodedata.normalize('NFKC', str(text)).replace('\r\n', '\n').replace('\r', '\n')
    lines = [x.strip() for x in text.split('\n')]
    chunks, cur = [], []
    for line in lines:
        if not line:
            continue
        if HEADING.match(line) and cur:
            chunks.append(' '.join(cur).strip())
            cur = []
        cur.append(line)
    if cur:
        chunks.append(' '.join(cur).strip())
    # No headings found: fall back to paragraph blocks (blank-line separated).
    if len(chunks) < 2:
        alt = [re.sub(r'\s+', ' ', x).strip() for x in re.split(r'\n\s*\n+', text) if x.strip()]
        if len(alt) > 1:
            chunks = alt
    return [c for c in chunks if c.strip()]

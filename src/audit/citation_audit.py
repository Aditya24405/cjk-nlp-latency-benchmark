import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from difflib import SequenceMatcher
from pathlib import Path
from xml.etree import ElementTree

WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CITE_PATTERN = re.compile(r"\[(\d+(?:\s*(?:,|–|—|-)\s*\d+)*)\]")
REF_PATTERN = re.compile(r"^\\?\[(\d+)\\?\]\s*(.+)$")
YEAR_PATTERN = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
QUOTED_TITLE = re.compile(r"[\"“”]([^\"“”]{12,}?)[,.]?[\"“”]")


def read_paragraphs(path: Path) -> list[str]:
    if path.suffix.lower() == ".docx":
        with zipfile.ZipFile(path) as z:
            root = ElementTree.fromstring(z.read("word/document.xml"))
        paragraphs = []
        for p in root.iter(f"{WORD_NS}p"):
            text = "".join(t.text or "" for t in p.iter(f"{WORD_NS}t"))
            paragraphs.append(text.strip())
        return [p for p in paragraphs if p]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_document(paragraphs: list[str]) -> tuple[list[str], list[str]]:
    for i in range(len(paragraphs) - 1, -1, -1):
        if re.fullmatch(r"\**\s*references\s*\**", paragraphs[i], flags=re.IGNORECASE):
            return paragraphs[:i], paragraphs[i + 1 :]
    raise ValueError("no References heading found")


def parse_references(lines: list[str]) -> dict[int, str]:
    refs: dict[int, str] = {}
    current = None
    for line in lines:
        m = REF_PATTERN.match(line)
        if m:
            current = int(m.group(1))
            refs[current] = m.group(2).replace("\\", "").strip()
        elif current is not None:
            refs[current] += " " + line.replace("\\", "").strip()
    return refs


def expand(token: str) -> list[int]:
    out: list[int] = []
    parts = [p.strip() for p in token.split(",")]
    for part in parts:
        pieces = re.split(r"\s*(?:–|—|-)\s*", part)
        if len(pieces) == 2 and all(p.isdigit() for p in pieces):
            lo, hi = int(pieces[0]), int(pieces[1])
            out.extend(range(lo, hi + 1))
        else:
            out.extend(int(p) for p in pieces if p.isdigit())
    return out


def sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(". ", 0, start), text.rfind("? ", 0, start), text.rfind("! ", 0, start))
    right_candidates = [i for i in (text.find(". ", end), text.find("? ", end), text.find("! ", end)) if i != -1]
    right = min(right_candidates) if right_candidates else len(text) - 1
    return text[left + 2 if left != -1 else 0 : right + 1].strip()


def collect_citations(body: list[str]) -> list[dict]:
    rows = []
    for idx, para in enumerate(body):
        for m in CITE_PATTERN.finditer(para):
            for n in expand(m.group(1)):
                rows.append({"ref": n, "paragraph": idx, "marker": m.group(0), "context": sentence_around(para, m.start(), m.end())})
    return rows


def title_of(ref: str) -> str:
    m = QUOTED_TITLE.search(ref)
    return m.group(1).strip() if m else ""


def crossref_lookup(title: str, year: int | None, contact: str) -> dict:
    query = urllib.parse.urlencode({"query.bibliographic": title, "rows": 1, "select": "DOI,title,issued,container-title"})
    request = urllib.request.Request(f"https://api.crossref.org/works?{query}", headers={"User-Agent": f"cjk-citation-audit/1.0 (mailto:{contact})" if contact else "cjk-citation-audit/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))
    items = data.get("message", {}).get("items", [])
    if not items:
        return {"status": "no_match"}
    item = items[0]
    found_title = (item.get("title") or [""])[0]
    ratio = SequenceMatcher(None, title.lower(), found_title.lower()).ratio()
    issued = item.get("issued", {}).get("date-parts", [[None]])[0][0]
    return {
        "status": "match" if ratio >= 0.9 else "weak_match",
        "title_similarity": round(ratio, 3),
        "found_title": found_title,
        "found_year": issued,
        "year_agrees": (issued == year) if (issued and year) else "",
        "candidate_doi": item.get("DOI", ""),
        "found_venue": (item.get("container-title") or [""])[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manuscript")
    parser.add_argument("--out-dir", default="results/audit")
    parser.add_argument("--crossref", action="store_true")
    parser.add_argument("--contact", default="")
    args = parser.parse_args()

    paragraphs = read_paragraphs(Path(args.manuscript))
    body, ref_lines = split_document(paragraphs)
    refs = parse_references(ref_lines)
    cites = collect_citations(body)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cited = sorted({c["ref"] for c in cites})
    first_seen: dict[int, int] = {}
    order = []
    for pos, c in enumerate(cites):
        if c["ref"] not in first_seen:
            first_seen[c["ref"]] = pos
            order.append(c["ref"])

    checks: list[tuple[str, str, str, str]] = []

    def add(name: str, ok: bool, detail: str, level: str = "FAIL") -> None:
        checks.append((name, "PASS" if ok else level, "" if ok else detail, level))

    numbers = sorted(refs)
    add("reference numbers are consecutive from 1", numbers == list(range(1, len(numbers) + 1)), f"numbers={numbers}")
    undefined = sorted(set(cited) - set(refs))
    add("every in-text citation has a reference entry", not undefined, f"undefined: {undefined}")
    uncited = sorted(set(refs) - set(cited))
    add("every reference is cited in the text", not uncited, f"uncited: {uncited}")
    add("references are numbered in order of first citation", order == sorted(order) and order == [n for n in sorted(first_seen)], f"first-citation order: {order}", "WARN")
    dup_titles = {}
    for n, text in refs.items():
        key = re.sub(r"\W+", " ", text.lower())[:60]
        dup_titles.setdefault(key, []).append(n)
    dups = [v for v in dup_titles.values() if len(v) > 1]
    add("no duplicate reference entries", not dups, f"duplicates: {dups}")
    no_year = [n for n, t in refs.items() if not YEAR_PATTERN.search(t)]
    add("every reference has a year", not no_year, f"missing year: {no_year}")
    stray = [p for p in body if re.search(r"\[(?:\?|TBD|TODO|citation needed)\]", p, flags=re.IGNORECASE)]
    add("no unresolved citation placeholders", not stray, f"{len(stray)} paragraphs")
    ref_year_future = [n for n, t in refs.items() if (m := YEAR_PATTERN.findall(t)) and int(YEAR_PATTERN.search(t).group(0)) > 2026]
    add("no reference year after 2026", not ref_year_future, f"{ref_year_future}")

    with (out_dir / "citation_checks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["check", "status", "detail", "level"])
        w.writerows(checks)
    with (out_dir / "citation_contexts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ref", "reference_text", "marker", "paragraph", "sentence_citing_it", "claim_supported_by_source (yes/partly/no, fill manually)"])
        for c in sorted(cites, key=lambda r: (r["ref"], r["paragraph"])):
            w.writerow([c["ref"], refs.get(c["ref"], "UNDEFINED"), c["marker"], c["paragraph"], c["context"], ""])

    rows = []
    for n in numbers:
        text = refs[n]
        year_match = YEAR_PATTERN.findall(text)
        year = int(year_match[-1]) if year_match else None
        row = {
            "ref": n,
            "times_cited": sum(1 for c in cites if c["ref"] == n),
            "year": year or "",
            "has_doi_or_url_in_entry": bool(re.search(r"doi\.org|10\.\d{4,}/|https?://|arXiv:", text)),
            "entry": text,
            "crossref_status": "",
            "title_similarity": "",
            "found_title": "",
            "found_year": "",
            "year_agrees": "",
            "candidate_doi": "",
            "found_venue": "",
        }
        if args.crossref:
            title = title_of(text)
            if not title:
                row["crossref_status"] = "no_quoted_title_manual_check"
            else:
                try:
                    row.update({"crossref_status": "", **crossref_lookup(title, year, args.contact)})
                except Exception as exc:
                    row["crossref_status"] = f"error: {type(exc).__name__}"
                time.sleep(0.4)
        rows.append(row)
    fieldnames = list(rows[0].keys()) if rows else []
    with (out_dir / "reference_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    fails = [c for c in checks if c[1] == "FAIL"]
    warns = [c for c in checks if c[1] == "WARN"]
    for name, status, detail, _ in checks:
        print(f"{status}: {name}" + (f" ({detail})" if detail else ""))
    print(f"references={len(refs)} citations={len(cites)} distinct_cited={len(cited)} fail={len(fails)} warn={len(warns)}")
    print(f"written to {out_dir}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

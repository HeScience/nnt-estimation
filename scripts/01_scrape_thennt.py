#!/usr/bin/env python3
"""
Phase 1A: Scrape TheNNT.com for curated NNT/NNH values.

Extracts intervention-condition-NNT entries from all NNT review pages.
Outputs:
  - data/tier1_thennt/raw_extract.json (full extraction)
  - data/tier1_thennt/thennt_nnt.csv (flat CSV for DuckDB)
  - data/nnt-paper.duckdb (reference_nnt table)
  - data/tier1_thennt/extraction_report.json (summary stats)
"""

import json
import csv
import re
import time
import math
import os
import sys
from pathlib import Path
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TIER1_DIR = DATA_DIR / "tier1_thennt"
DB_PATH = DATA_DIR / "nnt-paper.duckdb"

SITEMAP_URL = "https://thennt.com/nnt-review-sitemap.xml"
BASE_URL = "https://thennt.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (NNT Research Scraper - academic use)"}
REQUEST_DELAY = 1.5  # seconds between requests


def get_review_urls() -> list[str]:
    """Fetch all NNT review URLs from the sitemap."""
    resp = requests.get(SITEMAP_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    # Strip BOM and leading whitespace before parsing XML
    content = resp.content.lstrip(b"\xef\xbb\xbf").lstrip()
    root = ElementTree.fromstring(content)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = [loc.text for loc in root.findall(".//sm:loc", ns)]
    # Filter out the index page
    urls = [u for u in urls if u != f"{BASE_URL}/nnt/" and "/nnt/" in u]
    return urls


def parse_nnt_value(text: str) -> float | None:
    """Parse an NNT value from text. Handles ranges (geometric mean) and plain numbers."""
    text = text.strip().replace(",", "")
    # Range like "10-20" → geometric mean
    range_match = re.match(r"(\d+\.?\d*)\s*[-–—to]+\s*(\d+\.?\d*)", text)
    if range_match:
        low, high = float(range_match.group(1)), float(range_match.group(2))
        if low > 0 and high > 0:
            return round(math.sqrt(low * high), 1)
        return None
    # Plain number
    num_match = re.match(r"(\d+\.?\d*)", text)
    if num_match:
        val = float(num_match.group(1))
        return val if val > 0 else None
    return None


def extract_outcome_from_description(desc: str) -> str:
    """Extract the outcome description from the 'helped/harmed' text."""
    # "1 in 83 were helped (life saved)" -> "life saved"
    # "1 in 50 were harmed (develop diabetes: ...)" -> "develop diabetes"
    paren_match = re.search(r"\(([^)]+)\)", desc)
    if paren_match:
        outcome = paren_match.group(1)
        # Truncate at colon if present (removes extended notes)
        if ":" in outcome:
            outcome = outcome.split(":")[0].strip()
        return outcome
    # "were helped" or "were harmed" without parens
    helped = re.search(r"were (?:helped|harmed)\s+(.+)", desc)
    if helped:
        return helped.group(1).strip()
    return desc.strip()


def scrape_review_page(url: str) -> dict:
    """Scrape a single NNT review page and extract all data."""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    result = {
        "url": url,
        "title": None,
        "full_title": None,
        "color_rating": None,
        "primary_nnt": None,
        "primary_outcome": None,
        "benefits": [],
        "harms": [],
        "sources": [],
        "efficacy_endpoints": None,
        "harm_endpoints": None,
        "narrative": None,
        "caveats": None,
        "author": None,
        "published_updated": None,
    }

    # Title and color rating from <section id="mb_fulltitle" class="green">
    title_section = soup.find("section", id="mb_fulltitle")
    if title_section:
        result["color_rating"] = next(
            (c for c in title_section.get("class", [])
             if c in ("green", "yellow", "red", "black", "caution")),
            None,
        )
        h2 = title_section.find("h2")
        if h2:
            result["full_title"] = h2.text.strip()

    # Fallback title from <title> tag
    og_title = soup.find("meta", property="og:title")
    if og_title:
        raw = og_title.get("content", "")
        result["title"] = raw.split("–")[0].split("—")[0].strip()
    elif result["full_title"]:
        result["title"] = result["full_title"]

    # Primary NNT caption: <article class="mb_caption"><span class="cap">83</span> for mortality</article>
    caption = soup.find("article", class_="mb_caption")
    if caption:
        cap_span = caption.find("span", class_="cap")
        if cap_span:
            result["primary_nnt"] = parse_nnt_value(cap_span.text)
        # Outcome is the text after the span
        caption_text = caption.get_text(strip=True)
        if cap_span:
            after_nnt = caption_text.replace(cap_span.text.strip(), "", 1).strip()
            if after_nnt.startswith("for "):
                after_nnt = after_nnt[4:]
            result["primary_outcome"] = after_nnt if after_nnt else None
        else:
            result["primary_outcome"] = caption_text if caption_text else None

    # Extract NNT rows from the page.
    # The page has two views (NNT and %) but both are in the HTML.
    # We want only the "1 in X were helped/harmed" rows (NNT view).
    # ben_har_B contains only harms; ben_har_A may contain both benefits AND harms.
    # Strategy: use ben_har_B for harms, then get benefits from ben_har_A
    # by filtering out rows that describe harm.

    def extract_nnt_rows(section):
        """Extract NNT rows from a ben_har section, filtering to '1 in X' format only."""
        rows_out = []
        if not section:
            return rows_out
        for row in section.find_all("div", class_="row__container"):
            divs = row.find_all("div", recursive=False)
            if len(divs) < 2:
                continue
            desc = divs[1].text.strip()
            # Only keep "1 in X were helped/harmed" rows, skip percentage rows
            if not re.match(r"1 in \d", desc):
                continue
            nnt_val = parse_nnt_value(divs[0].text)
            if nnt_val:
                outcome = extract_outcome_from_description(desc)
                is_harm = "harmed" in desc.lower()
                rows_out.append({
                    "nnt": nnt_val,
                    "description": desc,
                    "outcome": outcome,
                    "is_harm": is_harm,
                })
        return rows_out

    # Harms from ben_har_B (definitive harms section)
    harms_section = soup.find("article", class_="ben_har_B")
    harm_rows = extract_nnt_rows(harms_section)
    result["harms"] = [{"nnt": r["nnt"], "description": r["description"], "outcome": r["outcome"]} for r in harm_rows]

    # Benefits from ben_har_A (may also contain harms, so filter)
    benefits_section = soup.find("article", class_="ben_har_A")
    all_a_rows = extract_nnt_rows(benefits_section)
    result["benefits"] = [
        {"nnt": r["nnt"], "description": r["description"], "outcome": r["outcome"]}
        for r in all_a_rows if not r["is_harm"]
    ]

    # Details section: <article class="nnt_rev_details">
    details = soup.find("article", class_="nnt_rev_details")
    if details:
        for div in details.find_all("div", recursive=False):
            h3 = div.find("h3")
            if not h3:
                continue
            heading = h3.text.strip().lower()
            # Get text after the h3
            content_text = div.get_text(strip=True)
            content_text = content_text[len(h3.text.strip()):].strip()

            if heading == "source":
                # Extract individual citations with links
                for a in div.find_all("a"):
                    href = a.get("href", "")
                    cite_text = a.text.strip()
                    if cite_text or href:
                        result["sources"].append({
                            "citation": cite_text,
                            "url": href,
                        })
                # Also capture non-linked text
                if not result["sources"] and content_text:
                    result["sources"].append({
                        "citation": content_text,
                        "url": None,
                    })
            elif "efficacy" in heading:
                result["efficacy_endpoints"] = content_text
            elif "harm" in heading and "endpoint" in heading:
                result["harm_endpoints"] = content_text
            elif heading == "narrative":
                result["narrative"] = content_text
            elif heading == "caveats":
                result["caveats"] = content_text
            elif heading == "author":
                result["author"] = content_text
            elif "published" in heading or "updated" in heading:
                result["published_updated"] = content_text

    # Check for author/date in other locations
    footnotes = soup.find("article", class_="nnt_rev_footnotes")
    if footnotes and not result["author"]:
        text = footnotes.get_text(strip=True)
        if text:
            result["author"] = text

    return result


def flatten_to_rows(raw_data: list[dict]) -> list[dict]:
    """Convert raw extraction to flat rows (one per NNT/NNH value)."""
    rows = []
    row_id = 0
    for entry in raw_data:
        title = entry.get("full_title") or entry.get("title") or "Unknown"
        color = entry.get("color_rating")
        url = entry.get("url", "")
        source_citation = "; ".join(
            s.get("citation", "") for s in entry.get("sources", []) if s.get("citation")
        )
        source_url = "; ".join(
            s.get("url", "") for s in entry.get("sources", []) if s.get("url")
        )

        # Derive condition and intervention from the title
        # Titles follow pattern: "Intervention for Condition" or "Intervention Given for X for Condition"
        condition, intervention = parse_title(title)

        # Benefits (direction = 'benefit')
        for b in entry.get("benefits", []):
            row_id += 1
            rows.append({
                "id": row_id,
                "condition": condition,
                "intervention": intervention,
                "comparator": "standard of care",
                "outcome": b.get("outcome", ""),
                "nnt": b["nnt"],
                "direction": "benefit",
                "ci_low": None,
                "ci_high": None,
                "color_rating": color,
                "source_citation": source_citation,
                "source_url": source_url,
                "timeframe": extract_timeframe(title),
                "tier": 1,
                "extraction_method": "scrape_validated",
                "page_title": title,
                "page_url": url,
            })

        # Harms (direction = 'harm')
        for h in entry.get("harms", []):
            row_id += 1
            rows.append({
                "id": row_id,
                "condition": condition,
                "intervention": intervention,
                "comparator": "standard of care",
                "outcome": h.get("outcome", ""),
                "nnt": h["nnt"],
                "direction": "harm",
                "ci_low": None,
                "ci_high": None,
                "color_rating": color,
                "source_citation": source_citation,
                "source_url": source_url,
                "timeframe": extract_timeframe(title),
                "tier": 1,
                "extraction_method": "scrape_validated",
                "page_title": title,
                "page_url": url,
            })

        # If no benefits or harms but has a primary NNT, use that
        if not entry.get("benefits") and not entry.get("harms"):
            primary = entry.get("primary_nnt")
            if primary:
                row_id += 1
                rows.append({
                    "id": row_id,
                    "condition": condition,
                    "intervention": intervention,
                    "comparator": "standard of care",
                    "outcome": entry.get("primary_outcome", ""),
                    "nnt": primary,
                    "direction": "benefit",
                    "ci_low": None,
                    "ci_high": None,
                    "color_rating": color,
                    "source_citation": source_citation,
                    "source_url": source_url,
                    "timeframe": extract_timeframe(title),
                    "tier": 1,
                    "extraction_method": "scrape_validated",
                    "page_title": title,
                    "page_url": url,
                })

    return rows


def parse_title(title: str) -> tuple[str, str]:
    """Parse title into (condition, intervention). Best effort."""
    # Common patterns:
    # "Statins Given for 5 Years for Heart Disease Prevention (With Known Heart Disease)"
    # "Aspirin Given Immediately for a Major Heart Attack (STEMI)"
    # "Antibiotics for COPD Exacerbation"
    # "Steroids for Croup"

    # Remove parenthetical qualifiers for cleaner parsing
    clean = re.sub(r"\s*\([^)]*\)\s*", " ", title).strip()
    # Remove "Given for X Years" or "Given Immediately"
    clean = re.sub(r"\s+Given\s+(?:Immediately\s+)?(?:for\s+\d+\s+\w+\s+)?", " ", clean).strip()

    # Split on " for " — first part is intervention, rest is condition
    parts = re.split(r"\s+for\s+", clean, maxsplit=1)
    if len(parts) == 2:
        intervention = parts[0].strip()
        condition = parts[1].strip()
    else:
        # Patterns with "vs" or "versus"
        vs_match = re.split(r"\s+(?:vs\.?|versus)\s+", clean, maxsplit=1)
        if len(vs_match) == 2:
            intervention = clean
            condition = "See title"
        else:
            intervention = clean
            condition = "See title"

    return condition, intervention


def extract_timeframe(title: str) -> str | None:
    """Extract timeframe from title if present."""
    match = re.search(r"(?:for|over|at)\s+(\d+\s+(?:years?|months?|weeks?|days?))", title, re.I)
    if match:
        return match.group(1)
    match = re.search(r"(\d+)\s*[-–]\s*(?:year|month|week|day)", title, re.I)
    if match:
        return match.group(0)
    return None


def load_into_duckdb(rows: list[dict]):
    """Create and populate reference_nnt table in DuckDB."""
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS reference_nnt")
    con.execute("""
        CREATE TABLE reference_nnt (
            id INTEGER PRIMARY KEY,
            condition TEXT NOT NULL,
            intervention TEXT NOT NULL,
            comparator TEXT DEFAULT 'standard of care',
            outcome TEXT,
            nnt FLOAT NOT NULL,
            direction TEXT NOT NULL,
            ci_low FLOAT,
            ci_high FLOAT,
            color_rating TEXT,
            source_citation TEXT,
            source_url TEXT,
            timeframe TEXT,
            tier INTEGER DEFAULT 1,
            extraction_method TEXT DEFAULT 'scrape_validated',
            page_title TEXT,
            page_url TEXT
        )
    """)

    for row in rows:
        con.execute(
            """INSERT INTO reference_nnt VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )""",
            [
                row["id"], row["condition"], row["intervention"],
                row["comparator"], row["outcome"], row["nnt"],
                row["direction"], row["ci_low"], row["ci_high"],
                row["color_rating"], row["source_citation"],
                row["source_url"], row["timeframe"], row["tier"],
                row["extraction_method"], row["page_title"], row["page_url"],
            ],
        )

    con.close()


def generate_report(raw_data: list[dict], rows: list[dict]) -> dict:
    """Generate extraction report."""
    nnt_values = [r["nnt"] for r in rows]
    benefit_rows = [r for r in rows if r["direction"] == "benefit"]
    harm_rows = [r for r in rows if r["direction"] == "harm"]
    colors = {}
    for r in rows:
        c = r.get("color_rating") or "unknown"
        colors[c] = colors.get(c, 0) + 1

    # Pages with no extractable NNT
    no_nnt_pages = [e["url"] for e in raw_data if not e.get("benefits") and not e.get("harms") and not e.get("primary_nnt")]

    report = {
        "total_pages_scraped": len(raw_data),
        "pages_with_data": len(raw_data) - len(no_nnt_pages),
        "pages_without_nnt": len(no_nnt_pages),
        "no_nnt_urls": no_nnt_pages,
        "total_nnt_rows": len(rows),
        "benefit_rows": len(benefit_rows),
        "harm_rows": len(harm_rows),
        "color_distribution": colors,
        "nnt_statistics": {
            "min": min(nnt_values) if nnt_values else None,
            "max": max(nnt_values) if nnt_values else None,
            "median": sorted(nnt_values)[len(nnt_values) // 2] if nnt_values else None,
            "mean": round(sum(nnt_values) / len(nnt_values), 1) if nnt_values else None,
        },
        "unique_conditions": len(set(r["condition"] for r in rows)),
        "unique_interventions": len(set(r["intervention"] for r in rows)),
    }
    return report


def main():
    # Ensure output directories exist
    TIER1_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "gates").mkdir(parents=True, exist_ok=True)

    # Step 1: Get all review URLs
    print("Fetching review URLs from sitemap...")
    urls = get_review_urls()
    print(f"Found {len(urls)} NNT review pages")

    # Step 2: Scrape each page
    raw_data = []
    for i, url in enumerate(urls):
        print(f"[{i+1}/{len(urls)}] Scraping {url.split('/nnt/')[-1].rstrip('/')}")
        try:
            data = scrape_review_page(url)
            raw_data.append(data)
        except Exception as e:
            print(f"  ERROR: {e}")
            raw_data.append({"url": url, "error": str(e)})
        time.sleep(REQUEST_DELAY)

    # Step 3: Save raw extraction
    raw_path = TIER1_DIR / "raw_extract.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_data, f, indent=2, ensure_ascii=False)
    print(f"Saved raw extraction to {raw_path}")

    # Step 4: Flatten to rows
    rows = flatten_to_rows(raw_data)
    print(f"Extracted {len(rows)} NNT/NNH rows")

    # Step 5: Save CSV
    csv_path = TIER1_DIR / "thennt_nnt.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved CSV to {csv_path}")

    # Step 6: Load into DuckDB
    if rows:
        load_into_duckdb(rows)
        print(f"Loaded {len(rows)} rows into DuckDB at {DB_PATH}")

    # Step 7: Generate report
    report = generate_report(raw_data, rows)
    report_path = TIER1_DIR / "extraction_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nExtraction Report:")
    print(f"  Pages scraped: {report['total_pages_scraped']}")
    print(f"  Pages with data: {report['pages_with_data']}")
    print(f"  Total NNT rows: {report['total_nnt_rows']}")
    print(f"  Benefits: {report['benefit_rows']}, Harms: {report['harm_rows']}")
    print(f"  Color distribution: {report['color_distribution']}")
    print(f"  NNT range: {report['nnt_statistics']['min']} - {report['nnt_statistics']['max']}")
    print(f"  Unique conditions: {report['unique_conditions']}")
    print(f"  Unique interventions: {report['unique_interventions']}")

    return report


if __name__ == "__main__":
    main()

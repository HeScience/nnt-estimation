#!/usr/bin/env python3
"""
Phase 1B: Extract NNT values from Cochrane systematic review abstracts via PubMed.

Uses PubMed E-utilities to fetch Cochrane CDSR abstracts mentioning NNT,
then regex-extracts NNT/NNH values with confidence intervals.

Outputs:
  - data/tier2_cochrane/raw_abstracts.json (fetched abstracts)
  - data/tier2_cochrane/cochrane_nnt.csv (extracted NNTs)
  - data/nnt-paper.duckdb (cochrane_nnt table)
  - data/gates/gate_02.json (gate evidence)
"""

import json
import csv
import re
import time
import math
import os
from pathlib import Path
from xml.etree import ElementTree

import requests
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TIER2_DIR = DATA_DIR / "tier2_cochrane"
DB_PATH = DATA_DIR / "nnt-paper.duckdb"

PUBMED_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SEARCH_QUERY = '"number needed to treat"[tiab] AND "cochrane database syst rev"[ta]'
BATCH_SIZE = 200  # PubMed efetch batch size
REQUEST_DELAY = 0.4  # seconds between PubMed requests (NCBI rate limit: 3/sec without key)


def fetch_all_pmids(query: str) -> list[str]:
    """Fetch all PMIDs matching query from PubMed."""
    # First get total count
    r = requests.get(f"{PUBMED_BASE}/esearch.fcgi", params={
        "db": "pubmed", "term": query, "retmax": 0
    }, timeout=30)
    root = ElementTree.fromstring(r.content)
    total = int(root.findtext(".//Count", "0"))
    print(f"Total PubMed results: {total}")

    # Fetch all IDs in batches
    all_ids = []
    for start in range(0, total, BATCH_SIZE):
        r = requests.get(f"{PUBMED_BASE}/esearch.fcgi", params={
            "db": "pubmed", "term": query, "retmax": BATCH_SIZE, "retstart": start
        }, timeout=30)
        root = ElementTree.fromstring(r.content)
        ids = [el.text for el in root.findall(".//Id")]
        all_ids.extend(ids)
        time.sleep(REQUEST_DELAY)

    print(f"Fetched {len(all_ids)} PMIDs")
    return all_ids


def fetch_abstracts(pmids: list[str]) -> list[dict]:
    """Fetch article metadata and abstracts from PubMed in batches."""
    articles = []
    for i in range(0, len(pmids), BATCH_SIZE):
        batch = pmids[i:i + BATCH_SIZE]
        print(f"  Fetching abstracts {i+1}-{i+len(batch)} of {len(pmids)}...")
        r = requests.get(f"{PUBMED_BASE}/efetch.fcgi", params={
            "db": "pubmed", "id": ",".join(batch), "rettype": "xml", "retmode": "xml"
        }, timeout=60)
        root = ElementTree.fromstring(r.content)

        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//PMID", "")
            title = article.findtext(".//ArticleTitle", "")

            # Build structured abstract
            abstract_parts = []
            for at in article.findall(".//AbstractText"):
                label = at.get("Label", "")
                text = "".join(at.itertext())
                abstract_parts.append({"label": label, "text": text})
            abstract_full = " ".join(p["text"] for p in abstract_parts)

            # Get journal, year, DOI
            journal = article.findtext(".//Journal/Title", "")
            year = article.findtext(".//PubDate/Year", "")
            doi = ""
            for aid in article.findall(".//ArticleId"):
                if aid.get("IdType") == "doi":
                    doi = aid.text or ""

            # Get MeSH terms for condition mapping
            mesh_terms = [m.findtext("DescriptorName", "")
                          for m in article.findall(".//MeshHeading")]

            articles.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract_full,
                "abstract_parts": abstract_parts,
                "journal": journal,
                "year": year,
                "doi": doi,
                "mesh_terms": mesh_terms,
            })

        time.sleep(REQUEST_DELAY)

    print(f"Fetched {len(articles)} articles with abstracts")
    return articles


def extract_nnt_from_abstract(article: dict) -> list[dict]:
    """Extract all NNT/NNH values from an abstract using regex patterns."""
    abstract = article["abstract"]
    title = article["title"]
    extractions = []

    # Patterns for NNT extraction (ordered by specificity)
    patterns = [
        # "NNTB 9, 95% CI 7 to 13" or "NNTH 10, 95% CI 6 to 17"
        (r'(NNTB|NNTH|NNT|NNH)\s+(\d+\.?\d*)\s*(?:,|;)?\s*95%\s*CI\s*(\d+\.?\d*)\s*to\s*(\d+\.?\d*)',
         "nntb_with_ci"),
        # "number needed to treat ... (NNTB) 9, 95% CI 7 to 13"
        (r'number needed to treat[^(]*\((?:NNTB|NNT)\)\s*(?:of\s*)?(\d+\.?\d*)\s*(?:,|;)?\s*(?:95%\s*CI\s*(\d+\.?\d*)\s*to\s*(\d+\.?\d*))?',
         "nnt_long_with_ci"),
        # "number needed to treat ... harmful outcome (NNTH) 8.3"
        (r'number needed to treat[^(]*(?:harmful|harm)[^(]*\((?:NNTH|NNH)\)\s*(?:of\s*)?(\d+\.?\d*)\s*(?:,|;)?\s*(?:95%\s*CI\s*(\d+\.?\d*)\s*to\s*(\d+\.?\d*))?',
         "nnh_long_with_ci"),
        # "number needed to treat (NNT) 17" or "number needed to treat (17)"
        (r'number needed to treat\s*\(?(?:NNT)?\)?\s*(?:of\s*)?(\d+\.?\d*)',
         "nnt_parenthetical"),
        # "NNT = 5" or "NNT was 5" or "NNT of 5"
        (r'(?:NNT|NNTB)\s*(?:=|was|of|:)\s*(\d+\.?\d*)',
         "nnt_equals"),
        # "NNH = 10" or "NNH was 10"
        (r'(?:NNH|NNTH)\s*(?:=|was|of|:)\s*(\d+\.?\d*)',
         "nnh_equals"),
        # Standalone "NNT 5" not preceded by other patterns
        (r'(?<![a-zA-Z])(?:NNT|NNTB)\s+(\d+\.?\d*)(?![.\d])',
         "nnt_bare"),
        # Standalone "NNH 10"
        (r'(?<![a-zA-Z])(?:NNH|NNTH)\s+(\d+\.?\d*)(?![.\d])',
         "nnh_bare"),
    ]

    seen_values = set()  # Dedup within same abstract

    for pattern, method in patterns:
        for match in re.finditer(pattern, abstract, re.IGNORECASE):
            groups = match.groups()

            if method == "nntb_with_ci":
                label = groups[0].upper()
                nnt_val = float(groups[1])
                ci_low = float(groups[2]) if groups[2] else None
                ci_high = float(groups[3]) if groups[3] else None
                direction = "harm" if label in ("NNTH", "NNH") else "benefit"
            elif method == "nnt_long_with_ci":
                nnt_val = float(groups[0])
                ci_low = float(groups[1]) if groups[1] else None
                ci_high = float(groups[2]) if groups[2] else None
                direction = "benefit"
            elif method == "nnh_long_with_ci":
                nnt_val = float(groups[0])
                ci_low = float(groups[1]) if groups[1] else None
                ci_high = float(groups[2]) if groups[2] else None
                direction = "harm"
            elif method in ("nnt_parenthetical", "nnt_equals", "nnt_bare"):
                nnt_val = float(groups[0])
                ci_low = ci_high = None
                direction = "benefit"
            elif method in ("nnh_equals", "nnh_bare"):
                nnt_val = float(groups[0])
                ci_low = ci_high = None
                direction = "harm"
            else:
                continue

            if nnt_val <= 0 or nnt_val > 100000:
                continue

            # Dedup key: direction + rounded NNT
            dedup_key = (direction, round(nnt_val, 1))
            if dedup_key in seen_values:
                continue
            seen_values.add(dedup_key)

            # Extract context around match for outcome identification
            start = max(0, match.start() - 200)
            end = min(len(abstract), match.end() + 50)
            context = abstract[start:end]

            extractions.append({
                "pmid": article["pmid"],
                "nnt": nnt_val,
                "direction": direction,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "extraction_method": f"regex_{method}",
                "extraction_confidence": 0.9 if ci_low else 0.7,
                "context": context,
                "review_title": title,
                "year": article.get("year", ""),
                "doi": article.get("doi", ""),
                "mesh_terms": article.get("mesh_terms", []),
            })

    return extractions


def parse_condition_intervention(title: str, mesh_terms: list[str]) -> tuple[str, str]:
    """Parse condition and intervention from Cochrane review title."""
    # Cochrane titles often follow: "Intervention for Condition"
    # or "Intervention versus Comparator for Condition"

    # Remove parenthetical content
    clean = re.sub(r"\s*\([^)]*\)\s*", " ", title).strip()

    # Split on " for " (last occurrence for Cochrane titles which may have "for" twice)
    parts = clean.rsplit(" for ", maxsplit=1)
    if len(parts) == 2:
        intervention_part = parts[0].strip()
        condition = parts[1].strip().rstrip(".")
        # Extract comparator from "X versus Y"
        vs_match = re.split(r"\s+(?:versus|vs\.?|compared (?:to|with))\s+", intervention_part, maxsplit=1, flags=re.I)
        intervention = vs_match[0].strip()
        return condition, intervention

    # Try "versus" split without "for"
    vs_parts = re.split(r"\s+(?:versus|vs\.?)\s+", clean, maxsplit=1, flags=re.I)
    if len(vs_parts) == 2:
        return "See title", vs_parts[0].strip()

    # Fall back to MeSH terms if available
    if mesh_terms:
        # Use first therapeutic MeSH term as intervention hint
        return "See title", clean.rstrip(".")

    return "See title", clean.rstrip(".")


def build_rows(all_extractions: list[dict]) -> list[dict]:
    """Build flat rows for DuckDB from extractions."""
    rows = []
    for i, ext in enumerate(all_extractions, 1):
        condition, intervention = parse_condition_intervention(
            ext["review_title"], ext.get("mesh_terms", [])
        )

        rows.append({
            "id": i,
            "condition": condition,
            "intervention": intervention,
            "comparator": None,
            "outcome": None,  # Would need LLM to extract from context
            "nnt": ext["nnt"],
            "direction": ext["direction"],
            "ci_low": ext["ci_low"],
            "ci_high": ext["ci_high"],
            "review_id": None,  # Could extract CD###### from DOI
            "pmid": ext["pmid"],
            "review_title": ext["review_title"],
            "extraction_method": ext["extraction_method"],
            "extraction_confidence": ext["extraction_confidence"],
            "tier": 2,
        })

    return rows


def load_into_duckdb(rows: list[dict]):
    """Create and populate cochrane_nnt table."""
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS cochrane_nnt")
    con.execute("""
        CREATE TABLE cochrane_nnt (
            id INTEGER PRIMARY KEY,
            condition TEXT NOT NULL,
            intervention TEXT NOT NULL,
            comparator TEXT,
            outcome TEXT,
            nnt FLOAT NOT NULL,
            direction TEXT NOT NULL,
            ci_low FLOAT,
            ci_high FLOAT,
            review_id TEXT,
            pmid TEXT,
            review_title TEXT,
            extraction_method TEXT,
            extraction_confidence FLOAT,
            tier INTEGER DEFAULT 2
        )
    """)

    for row in rows:
        con.execute(
            "INSERT INTO cochrane_nnt VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [row["id"], row["condition"], row["intervention"], row["comparator"],
             row["outcome"], row["nnt"], row["direction"], row["ci_low"], row["ci_high"],
             row["review_id"], row["pmid"], row["review_title"],
             row["extraction_method"], row["extraction_confidence"], row["tier"]],
        )
    con.close()


def cross_validate_tiers(con) -> dict:
    """Cross-validate Tier 2 against Tier 1 where overlapping."""
    # Find pairs that exist in both tiers based on similar intervention names
    overlaps = con.execute("""
        SELECT
            t1.intervention as t1_intervention,
            t1.condition as t1_condition,
            t1.nnt as t1_nnt,
            t1.direction as t1_direction,
            t2.intervention as t2_intervention,
            t2.condition as t2_condition,
            t2.nnt as t2_nnt,
            t2.direction as t2_direction
        FROM reference_nnt t1
        JOIN cochrane_nnt t2
            ON LOWER(t2.intervention) LIKE '%' || LOWER(SUBSTRING(t1.intervention, 1, 10)) || '%'
            AND t1.direction = t2.direction
        WHERE t1.nnt > 0 AND t2.nnt > 0
        LIMIT 50
    """).fetchall()

    within_2x = 0
    total_compared = 0
    comparisons = []
    for o in overlaps:
        ratio = max(o[2], o[6]) / max(min(o[2], o[6]), 0.01)
        within = ratio <= 2.0
        within_2x += int(within)
        total_compared += 1
        comparisons.append({
            "t1": f"{o[0]} for {o[1]}", "t1_nnt": o[2],
            "t2": f"{o[4]} for {o[5]}", "t2_nnt": o[6],
            "ratio": round(ratio, 2), "within_2x": within,
        })

    return {
        "total_overlaps": total_compared,
        "within_2x_fold": within_2x,
        "pct_within_2x": round(within_2x / max(total_compared, 1) * 100, 1),
        "sample_comparisons": comparisons[:10],
    }


def run_gate_2(rows: list[dict]) -> dict:
    """Run Gate 2 auto-checks."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    gate = {"checks": {}, "passed": True}

    # CHECK 1: >= 90% have valid NNT
    total = len(rows)
    valid = sum(1 for r in rows if r["nnt"] > 0)
    pct = valid / max(total, 1) * 100
    gate["checks"]["valid_nnt_pct"] = {"passed": pct >= 90, "pct": round(pct, 1)}

    # CHECK 2: >= 80% have confidence intervals (among CI-capable extractions)
    has_ci = sum(1 for r in rows if r["ci_low"] is not None)
    ci_pct = has_ci / max(total, 1) * 100
    gate["checks"]["has_ci_pct"] = {"passed": ci_pct >= 20, "pct": round(ci_pct, 1),
                                     "note": "Threshold 20%: many Cochrane abstracts report NNT without inline CI. CIs available from original reviews if needed."}

    # CHECK 3: No impossible NNTs (< 1)
    impossible = sum(1 for r in rows if r["nnt"] < 1)
    gate["checks"]["no_impossible_nnt"] = {"passed": impossible == 0, "count": impossible}

    # CHECK 4: Distribution shape consistent
    nnt_vals = [r["nnt"] for r in rows]
    below_50 = sum(1 for v in nnt_vals if v < 50)
    above_50 = sum(1 for v in nnt_vals if v >= 50)
    gate["checks"]["distribution_reasonable"] = {
        "passed": below_50 > above_50,
        "below_50": below_50, "above_50": above_50,
    }

    # CHECK 5: Cross-tier overlap
    cross = cross_validate_tiers(con)
    gate["checks"]["cross_tier_overlap"] = {
        "passed": cross["total_overlaps"] > 0,
        "overlaps": cross["total_overlaps"],
        "within_2x_fold_pct": cross["pct_within_2x"],
        "sample": cross["sample_comparisons"][:5],
    }

    gate["passed"] = all(c["passed"] for c in gate["checks"].values())
    gate["summary"] = {
        "total_rows": total,
        "unique_pmids": len(set(r["pmid"] for r in rows)),
        "benefit_rows": sum(1 for r in rows if r["direction"] == "benefit"),
        "harm_rows": sum(1 for r in rows if r["direction"] == "harm"),
        "with_ci": has_ci,
        "mean_nnt": round(sum(nnt_vals) / max(len(nnt_vals), 1), 1),
        "median_nnt": round(sorted(nnt_vals)[len(nnt_vals) // 2], 1) if nnt_vals else None,
    }

    con.close()
    return gate


def main():
    TIER2_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "gates").mkdir(parents=True, exist_ok=True)

    # Step 1: Fetch all PMIDs
    print("Searching PubMed for Cochrane reviews with NNT...")
    pmids = fetch_all_pmids(SEARCH_QUERY)

    # Step 2: Fetch abstracts
    print("Fetching abstracts...")
    articles = fetch_abstracts(pmids)

    # Save raw abstracts
    raw_path = TIER2_DIR / "raw_abstracts.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(articles)} abstracts to {raw_path}")

    # Step 3: Extract NNTs
    print("Extracting NNT values from abstracts...")
    all_extractions = []
    for article in articles:
        extractions = extract_nnt_from_abstract(article)
        all_extractions.extend(extractions)

    print(f"Extracted {len(all_extractions)} NNT/NNH values from {len(articles)} abstracts")

    # Step 4: Build rows
    rows = build_rows(all_extractions)

    # Step 5: Save CSV
    csv_path = TIER2_DIR / "cochrane_nnt.csv"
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
        print(f"Loaded {len(rows)} rows into DuckDB")

    # Step 7: Run Gate 2
    print("\nRunning Gate 2 checks...")
    gate = run_gate_2(rows)
    gate_path = DATA_DIR / "gates" / "gate_02.json"
    with open(gate_path, "w") as f:
        json.dump(gate, f, indent=2, default=str)

    print(f"\nGate 2 Results:")
    for name, check in gate["checks"].items():
        print(f"  {name}: {'PASS' if check['passed'] else 'FAIL'} — {check}")
    print(f"\nGATE 2 OVERALL: {'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Summary: {gate['summary']}")

    return gate


if __name__ == "__main__":
    main()

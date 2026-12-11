import os
import re
import gzip
import time
import json
import base64
import xml.etree.ElementTree as ET
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import gspread
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# --- Configuration ---
ROLES = ["AWS Architect", "AWS Engineer", "Cloud Specialist"]
KEYWORDS = ["aws", "cloud", "architect", "architekt", "devops", "kubernetes", "terraform", "azure", "gcp"]
SHEET_NAME = "Freelancermap_Jobs"
MODEL_ID = "gemini-3.8-flash"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}


class CuratedJob(BaseModel):
    title: str
    company: str
    location: str
    url: str
    match_reason: str = Field(description="1-sentence explanation of why this is a strong cloud/AWS match.")


class TopJobsResponse(BaseModel):
    top_jobs: list[CuratedJob]


def get_google_sheet():
    """Connects to Google Sheets using Base64-encoded credentials or local file."""
    creds_b64 = os.environ.get("GCP_SERVICE_ACCOUNT_JSON")
    if creds_b64:
        decoded_json = base64.b64decode(creds_b64.strip()).decode("utf-8")
        gc = gspread.service_account_from_dict(json.loads(decoded_json))
    else:
        gc = gspread.service_account(filename="service_account.json")
    return gc.open(SHEET_NAME).sheet1


def parse_xml_response(resp: requests.Response) -> ET.Element:
    """Parses plain XML or gzip-compressed (.xml.gz) sitemap responses."""
    raw = resp.content
    if raw[:2] == b"\x1f\x8b":  # Gzip magic bytes
        raw = gzip.decompress(raw)
    return ET.fromstring(raw)


def fetch_from_sitemaps(existing_urls: set[str], max_candidates: int = 25) -> list[dict]:
    """Discovers active project URLs from freelancermap's public XML sitemaps."""
    sitemap_indexes = [
        "https://www.freelancermap.com/sitemap.xml",
        "https://www.freelancermap.de/sitemap.xml",
    ]
    matched_urls = []
    seen = set(existing_urls)

    for index_url in sitemap_indexes:
        try:
            resp = requests.get(index_url, headers=HEADERS, timeout=15)
            print(f"Sitemap index {index_url} -> HTTP {resp.status_code}")
            if resp.status_code != 200:
                continue

            root = parse_xml_response(resp)
            child_sitemaps = [
                loc.text.strip()
                for loc in root.findall(".//{*}loc")
                if loc.text and ("project" in loc.text.lower() or "projekt" in loc.text.lower())
            ]
            print(f"  -> Project sub-sitemaps: {child_sitemaps}")

            for sm_url in child_sitemaps:
                sm_resp = requests.get(sm_url, headers=HEADERS, timeout=15)
                print(f"  -> Fetching {sm_url} -> HTTP {sm_resp.status_code} ({len(sm_resp.content)} bytes)")
                if sm_resp.status_code != 200:
                    continue

                sm_root = parse_xml_response(sm_resp)
                all_locs = [el.text.strip() for el in sm_root.findall(".//{*}loc") if el.text]
                print(f"     Total URLs in sub-sitemap: {len(all_locs)} | Sample: {all_locs[:2]}")

                for proj_url in all_locs:
                    if proj_url in seen:
                        continue

                    slug = proj_url.lower()
                    if any(kw in slug for kw in KEYWORDS):
                        seen.add(proj_url)
                        raw_slug = proj_url.rstrip("/").split("/")[-1]
                        clean_title = re.sub(r"^\d+-", "", raw_slug).replace("-", " ").title()
                        matched_urls.append({
                            "search_role": "Sitemap Match",
                            "title": clean_title,
                            "company": "See listing",
                            "location": "Remote / Europe",
                            "url": proj_url,
                            "snippet": f"Matched URL slug: {raw_slug}",
                        })
                        if len(matched_urls) >= max_candidates:
                            return matched_urls
                time.sleep(1)
        except Exception as e:
            print(f"  -> Sitemap error for {index_url}: {type(e).__name__}: {e}")

    return matched_urls


def fetch_from_search_pages(existing_urls: set[str], max_candidates: int = 25) -> list[dict]:
    """Fallback: extracts project links directly from freelancermap search pages."""
    seen = set(existing_urls)
    candidates = []
    search_endpoints = [
        ("https://www.freelancermap.com/projects", ["AWS", "Cloud", "Architect"]),
        ("https://www.freelancermap.de/projektboerse.html", ["AWS", "Cloud"]),
    ]

    for base_url, queries in search_endpoints:
        for q in queries:
            try:
                resp = requests.get(base_url, params={"query": q, "sort": "1"}, headers=HEADERS, timeout=15)
                print(f"Search fallback {base_url}?query={q} -> HTTP {resp.status_code} ({len(resp.text)} chars)")
                if resp.status_code != 200:
                    continue

                soup = BeautifulSoup(resp.text, "html.parser")
                links = soup.select('a[href*="/project/"], a[href*="/projekt/"]')
                print(f"  -> Found {len(links)} project anchors")

                for link in links:
                    href = link.get("href", "").split("?")[0]
                    title = link.get_text(" ", strip=True)
                    if not title or len(title) < 8:
                        continue

                    domain = "https://www.freelancermap.de" if ".de" in base_url else "https://www.freelancermap.com"
                    full_url = f"{domain}{href}" if href.startswith("/") else href
                    if full_url in seen:
                        continue
                    seen.add(full_url)

                    parent = link.find_parent(["div", "article", "li"])
                    snippet = parent.get_text(" | ", strip=True)[:350] if parent else title

                    candidates.append({
                        "search_role": q,
                        "title": title,
                        "company": "See listing",
                        "location": "Remote / Check listing",
                        "url": full_url,
                        "snippet": snippet,
                    })
                    if len(candidates) >= max_candidates:
                        return candidates
                time.sleep(2)
            except Exception as e:
                print(f"  -> Search fallback error: {e}")

    return candidates


def enrich_candidate_details(candidates: list[dict]) -> list[dict]:
    """Fetches actual page title and summary snippet for candidate URLs."""
    enriched = []
    for item in candidates[:20]:
        try:
            resp = requests.get(item["url"], headers=HEADERS, timeout=12)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                h1 = soup.find("h1")
                if h1 and h1.get_text(strip=True):
                    item["title"] = h1.get_text(strip=True)
                meta_desc = soup.find("meta", attrs={"name": "description"})
                if meta_desc and meta_desc.get("content"):
                    item["snippet"] = meta_desc["content"][:350]
            enriched.append(item)
            time.sleep(1)
        except Exception:
            enriched.append(item)
    return enriched


def rank_top_10_with_gemini(candidates: list[dict]) -> list[CuratedJob]:
    """Uses a single Gemini API call to rank and select the best 10 jobs."""
    client = genai.Client()

    prompt = f"""
    Analyze these {len(candidates)} newly fetched freelance projects for AWS Architect, AWS Engineer, and Cloud Specialist roles.
    Select the single BEST 10 projects based on cloud infrastructure depth, AWS relevance, and role clarity.
    Return at most 10 jobs.

    Candidate Listings:
    {json.dumps(candidates, indent=2)}
    """

    response = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=TopJobsResponse,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        ),
    )

    parsed = TopJobsResponse.model_validate_json(response.text)
    return parsed.top_jobs[:10]


def main():
    sheet = get_google_sheet()
    existing_urls = set(sheet.col_values(5)[1:])  # Column E holds URLs
    print(f"Loaded {len(existing_urls)} existing URLs from sheet.")

    raw_candidates = fetch_from_sitemaps(existing_urls, max_candidates=20)
    if not raw_candidates:
        print("Sitemap keyword match returned 0 items. Trying HTML search fallback...")
        raw_candidates = fetch_from_search_pages(existing_urls, max_candidates=20)

    if not raw_candidates:
        print("No new matching projects found today.")
        return

    print(f"Found {len(raw_candidates)} matching URLs. Fetching page details...")
    candidates = enrich_candidate_details(raw_candidates)

    print("Ranking top 10 with Gemini...")
    top_10 = rank_top_10_with_gemini(candidates)

    today = datetime.now().strftime("%Y-%m-%d")
    rows_to_add = [
        [today, job.title, job.company, job.location, job.url, job.match_reason]
        for job in top_10
    ]

    if rows_to_add:
        sheet.append_rows(rows_to_add, value_input_option="USER_ENTERED")
        print(f"Successfully added {len(rows_to_add)} jobs to '{SHEET_NAME}'.")


if __name__ == "__main__":
    main()

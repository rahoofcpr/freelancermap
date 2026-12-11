import os
import time
import json
import base64
from datetime import datetime
import requests
from bs4 import BeautifulSoup
import gspread
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# --- Configuration ---
ROLES = ["AWS Architect", "AWS Engineer", "Cloud Specialist"]
SHEET_NAME = "Freelancermap_Jobs"
MODEL_ID = "gemini-3.8-flash"  # Free tier workhorse model

# --- Pydantic Schema for Guaranteed JSON Output ---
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


def fetch_freelancermap_jobs(roles: list[str], existing_urls: set[str]) -> list[dict]:
    """Scrapes public freelancermap listings and filters out already-logged URLs."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    }
    seen_urls = set(existing_urls)
    candidates = []

    for role in roles:
        print(f"Fetching listings for: {role}...")
        resp = requests.get(
            "https://www.freelancermap.com/projects",
            params={"query": role, "sort": "1"},
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        cards = soup.select("div.project-container, div[data-project-id], article.project-item")
        for card in cards[:15]:
            title_el = card.select_one("a.project-title, h2 a, h3 a")
            if not title_el:
                continue

            href = title_el.get("href", "")
            full_url = f"https://www.freelancermap.com{href}" if href.startswith("/") else href

            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)

            company_el = card.select_one(".company, .project-company")
            location_el = card.select_one(".location, .project-location")
            desc_el = card.select_one(".description, .project-description, p")

            candidates.append({
                "search_role": role,
                "title": title_el.get_text(strip=True),
                "company": company_el.get_text(strip=True) if company_el else "N/A",
                "location": location_el.get_text(strip=True) if location_el else "N/A",
                "url": full_url,
                "snippet": desc_el.get_text(strip=True)[:300] if desc_el else "",
            })

        time.sleep(2)  # Polite delay between requests

    return candidates


def rank_top_10_with_gemini(candidates: list[dict]) -> list[CuratedJob]:
    """Uses a single Gemini API call to rank and select the best 10 jobs."""
    client = genai.Client()  # Reads GEMINI_API_KEY automatically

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

    candidates = fetch_freelancermap_jobs(ROLES, existing_urls)
    if not candidates:
        print("No new projects found today.")
        return

    print(f"Found {len(candidates)} new unique candidates. Ranking top 10 with Gemini...")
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

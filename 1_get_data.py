import os
import pandas as pd
import requests

# 1. Ask the World Bank API for 200 English reports on "climate change"
url = "https://search.worldbank.org/api/v3/wds"
params = {
    "format": "json",
    "qterm": "climate change",
    "lang_exact": "English",
    "rows": 200,
    "fl": "display_title,abstracts,count,admreg,docdt",
}

print("Fetching global reports from World Bank API...")
response = requests.get(url, params=params, timeout=20)
response.raise_for_status()
raw_docs = response.json().get("documents", {})


# Helper to safely unpack text (World Bank sometimes wraps text inside a dictionary)
def clean_text(value):
    if isinstance(value, dict):
        return value.get("cdata!", "")
    return str(value) if value else ""


# 2. Extract only the columns we need into a clean list
rows = []
for key, doc in raw_docs.items():
    if key == "facets" or not isinstance(doc, dict):
        continue

    title = clean_text(doc.get("display_title"))
    abstract = clean_text(doc.get("abstracts"))
    full_text = f"{title}. {abstract}".strip()

    rows.append({
        "title": title,
        "country": doc.get("count", "Unknown"),
        "region": doc.get("admreg", "Global / Unspecified"),
        "date": str(doc.get("docdt", ""))[:4],  # Keep just the 4-digit year
        "text": full_text,
    })

# 3. Save as a clean CSV
df = pd.DataFrame(rows)
df = df[df["text"].str.len() > 40]  # Drop empty/tiny entries

os.makedirs("data", exist_ok=True)
df.to_csv("data/global_reports.csv", index=False)

print(f"Success! Saved {len(df)} global reports to data/global_reports.csv")
print("\nReports per region:")
print(df["region"].value_counts().head(6))

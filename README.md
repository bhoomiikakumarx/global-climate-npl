# Global Climate Policy NLP Tracker

This project pulls climate change reports from the World Bank API and uses topic modelling (TF-IDF and NMF) to see how climate policy priorities vary across world regions.

## What the Data Showed

* **Latin America & the Caribbean (`n=15`)** leaned heavily toward *Climate Finance & Mitigation* (40%). In contrast, **Africa (`n=85`)** was focused mostly on physical adaptation: *Urban Climate & Cities* (32%), *Stormwater & Drainage* (27%), and *River Basins & Land* (22%).
* **Cleaning out jargon made all the difference.** On the first run, the NMF model just grouped reports by World Bank admin words (`disclosable`, `isr`, `restructuring`, `tip sheet`) and country names. Adding a custom stopword list fixed that and forced the model to group documents by actual policy topics instead of document formats.
* **Watch out for sample skew.** Africa makes up 43% of the 198 English reports returned by the API. Because of that imbalance, three of the five topics specialized in African urban and water projects, turning *Water, Agriculture and Livelihoods* into a catch-all bucket for East Asia & Pacific (100%), South Asia (95%), and Global / Multi-Region (94%).

![Global Climate Policy Focus by World Region](outputs/global_climate_themes.png)

## How It Works

1. `1_get_data.py`: Queries the World Bank Documents & Reports API (`api/v3/wds`) for 200 English climate change documents, unpacks the nested JSON text fields, and saves a clean CSV to `data/global_reports.csv`.
2. `2_find_topics.py`: Strips out English stopwords plus World Bank boilerplate and place names, converts the text using TF-IDF, and fits a 5-topic NMF model with `scikit-learn`.
3. `3_make_chart.py`: Merges the split Africa region labels (`Eastern and Southern Africa`, `Western and Central Africa`, and `Africa`), drops regions with fewer than 10 reports, and saves the stacked bar chart to `outputs/`.

## Running It Locally

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python 1_get_data.py
python 2_find_topics.py
python 3_make_chart.py
```

## What I'd Improve Next

* Pull an equal number of reports per region (for example, 50 each) instead of taking the top 200 global results, so larger regions don't steer the whole topic model.
* Filter out title-only records so the model only trains on full abstracts, and test other topic counts (`k = 5` to `10`) or an embedding model like BERTopic to better separate the smaller regions.

## Data Source

Public open data from the World Bank Documents & Reports API (v3).

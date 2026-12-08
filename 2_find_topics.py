import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# 1. Load your global World Bank reports
df = pd.read_csv("data/global_reports.csv")
df = df.dropna(subset=["text"]).reset_index(drop=True)

# 2. Strip World Bank admin jargon and place names so ML focuses on policy substance
CUSTOM_STOPWORDS = {
    # World Bank document boilerplate
    "project", "projects", "plan", "plans", "paper", "report", "reports",
    "version", "disclosable", "sequence", "isr", "restructuring", "procurement",
    "mgt", "management", "development", "task", "team", "teams", "tip", "sheet",
    "sheets", "illustrative", "opportunities", "action", "actions", "bank",
    "world", "support", "program", "phase", "additional", "financing",
    "implementation", "status", "results", "climate", "change",
    # Place names (we already compare regions in step 3)
    "africa", "african", "western", "eastern", "southern", "central",
    "latin", "america", "caribbean", "asia", "pacific", "republic", "national",
    "regional", "global", "country", "countries", "senegal", "mozambique",
    "chile", "india", "kenya", "nigeria", "ghana", "ethiopia", "bangladesh",
    "pakistan", "brazil", "mexico", "china", "vietnam", "indonesia",
}
all_stopwords = list(ENGLISH_STOP_WORDS.union(CUSTOM_STOPWORDS))

# 3. Turn cleaned text into TF-IDF scores
vectorizer = TfidfVectorizer(
    stop_words=all_stopwords,
    max_df=0.6,
    min_df=2,
    max_features=1000,
    token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
)
tfidf_matrix = vectorizer.fit_transform(df["text"])

# 4. Train NMF to discover 5 policy themes
nmf = NMF(n_components=5, random_state=42)
doc_topics = nmf.fit_transform(tfidf_matrix)

# 5. Print the top 8 keywords defining each theme
words = vectorizer.get_feature_names_out()
print("Cleaned Global Policy Themes:\n")
for i, weights in enumerate(nmf.components_):
    top_words = [words[idx] for idx in weights.argsort()[-8:][::-1]]
    print(f"Theme {i + 1}: {', '.join(top_words)}")

# 6. Save updated theme assignments
df["theme_id"] = doc_topics.argmax(axis=1) + 1
df.to_csv("data/global_reports_with_themes.csv", index=False)

print("\nNumber of reports per theme:")
print(df["theme_id"].value_counts().sort_index())

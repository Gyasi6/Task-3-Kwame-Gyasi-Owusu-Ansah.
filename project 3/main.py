import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 0. SETUP: Mocking the 'raw_skills.csv' Dataset
# ==========================================
# The project brief maps job roles to combinations of tools, platforms, and goals.
data = {
    'Job Role': [
        'Data Scientist',
        'DevOps Engineer',
        'Backend Developer',
        'Cloud Architect',
        'Sys Admin'
    ],
    'Skills': [
        'Python SQL Machine Learning ML Data Analysis R Statistics Pandas',
        'AWS Docker Kubernetes K8s CI/CD Automation Linux Git Jenkins Python',
        'Java Python SQL APIs Django Node.js Databases Git Rest',
        'AWS Cloud Computing Azure GCP Infrastructure Architecture Security Automation',
        'Linux Bash Automation Networking Security Scripting Cloud Sys Admin'
    ]
}

df = pd.DataFrame(data)


def run_recommendation_engine():
    print("=" * 50)
    print("       DECODELABS: TECH STACK RECOMMENDER       ")
    print("=" * 50)

    # ------------------------------------------
    # STEP 1: Ingestion (Capture User State)
    # Requirement: Accept a minimum of three user inputs.
    # ------------------------------------------
    print("\n[Step 1/4] Ingestion: Please enter 3 skills or career goals.")
    user_skills = []
    for i in range(1, 4):
        skill = input(f"Enter skill #{i}: ").strip()
        if skill:
            user_skills.append(skill)

    # Combine the user inputs into a single string query
    user_query = " ".join(user_skills)
    print(f"\nCaptured User State: Vectorizing data for target: ['{', '.join(user_skills)}']")

    # ------------------------------------------
    # STEP 2: Scoring (TF-IDF Weighting & Cosine Similarity)
    # Requirement: Transform qualitative arrays to numerical vocabulary space.
    # ------------------------------------------
    print("\n[Step 2/4] Scoring: Vectorizing and executing similarity logic...")

    # Initialize the TF-IDF Vectorizer to automatically handle frequency and global dampening
    vectorizer = TfidfVectorizer(stop_words='english')

    # Fit and transform the dataset items (Job Roles metadata)
    tfidf_matrix = vectorizer.fit_transform(df['Skills'])

    # Transform the user profile query into the exact same vector space vocabulary
    user_vector = vectorizer.transform([user_query])

    # Calculate the mathematical alignment angle (Cosine Similarity)
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()

    # Attach scores back to our dataframe
    df['Similarity Score'] = similarity_scores

    # ------------------------------------------
    # STEP 3: Sorting (Ranked Data Structure)
    # Requirement: Organize dataset in descending order.
    # ------------------------------------------
    print("[Step 3/4] Sorting: Ranking matches by mathematical alignment...")
    ranked_df = df.sort_values(by='Similarity Score', ascending=False)

    # ------------------------------------------
    # STEP 4: Filtering (Preventing Choice Overload)
    # Requirement: Truncate output to generate the Top-N list (Top 3 items).
    # ------------------------------------------
    print("[Step 4/4] Filtering: Truncating down to Top-3 Recommendations.\n")

    top_3 = ranked_df.head(3)

    print("-" * 50)
    print("             TOP 3 RECOMMENDED ROLES            ")
    print("-" * 50)

    for idx, row in top_3.iterrows():
        # Match score converted to clean percentage format
        match_percentage = row['Similarity Score'] * 100
        print(f"🎯 Role: {row['Job Role']}")
        print(f"   Alignment Score: {match_percentage:.2f}%")
        print(f"   Associated Stack: {row['Skills']}")
        print("-" * 50)


if __name__ == "__main__":
    run_recommendation_engine()
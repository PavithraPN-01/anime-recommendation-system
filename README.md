# 🎌 Anime Recommendation System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python\&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas\&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy\&logoColor=white)](https://numpy.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikit-learn\&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter\&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A content-based recommendation system that uses TF-IDF and Cosine Similarity to identify and recommend anime with similar metadata.**

---

## 📌 Executive Summary

This project implements an **end-to-end content-based anime recommendation system** using Python and Scikit-learn.

The system processes anime metadata, performs missing-value handling and feature preparation, transforms **genre and broadcast type** into numerical representations using **TF-IDF**, and calculates pairwise similarity using **Cosine Similarity**.

For a selected anime, the system ranks similar titles and returns the **Top-10 recommendations**.

The project also includes **similarity-threshold experimentation and automated validation tests** to verify that the recommendation pipeline behaves as expected.

### Key Results

| Metric                   |              Result |
| ------------------------ | ------------------: |
| Original records         |          **12,294** |
| Cleaned records          |          **12,232** |
| TF-IDF features          |              **52** |
| Similarity matrix        | **12,232 × 12,232** |
| Default recommendations  |          **Top 10** |
| Highest tested threshold |             **0.8** |
| Lowest tested threshold  |             **0.1** |
| Validation tests         |    **3 / 3 Passed** |

---

## 🎯 Business Problem

With thousands of anime titles available, users may find it difficult to discover content similar to what they already enjoy.

A recommendation system can reduce this discovery problem by identifying titles with similar characteristics.

This project addresses the problem:

> **"Given an anime title, which other anime are most similar based on their metadata?"**

The solution uses a **content-based filtering approach**, meaning recommendations are generated from the characteristics of the anime rather than historical user behavior.

---

## 🧠 Solution Approach

The recommendation pipeline follows:

```text
                    Anime Dataset
                          │
                          ▼
                Data Preprocessing
                          │
                          ▼
                Missing Value Handling
                          │
                          ▼
                  Feature Engineering
                          │
                          ▼
                 Genre + Type Features
                          │
                          ▼
                  TF-IDF Vectorization
                          │
                          ▼
                   Feature Matrix
                          │
                          ▼
                  Cosine Similarity
                          │
                          ▼
                 Similarity Ranking
                          │
                          ▼
                 Top-10 Recommendations
                          │
                          ▼
              Threshold Experimentation
                          │
                          ▼
                Automated Validation
```

---

## 🔍 Recommendation Methodology

### 1. Data Preprocessing

The original dataset contains **12,294 anime records and 7 attributes**.

Missing values were handled using feature-appropriate strategies:

* Missing `genre` records were removed because genre is required for similarity calculation.
* Missing `rating` values were replaced using the median rating.
* Missing `type` values were replaced with `"Unknown"`.
* `"Unknown"` values in `episodes` were converted to missing values.
* Missing episode values were imputed using the median.
* The cleaned dataset contains **12,232 records** with no remaining missing values.

---

### 2. Feature Engineering

The recommendation model combines:

* `genre`
* `type`

into a single feature:

```text
genre + type
```

For example:

```text
Sci-Fi, Thriller TV
```

This combined representation captures both the anime's **content category** and **broadcast format**.

---

### 3. TF-IDF Vectorization

The combined text representation is transformed using:

```python
TfidfVectorizer(stop_words='english')
```

The resulting feature matrix contains:

```text
12,232 anime × 52 features
```

TF-IDF converts the categorical/textual metadata into numerical vectors suitable for similarity computation.

---

### 4. Cosine Similarity

Cosine Similarity is used to compare the TF-IDF vectors of all anime.

The resulting similarity matrix has dimensions:

```text
(12232, 12232)
```

Each row represents an anime, while each column represents its similarity with another anime.

For a selected anime, the system:

1. Retrieves its similarity scores.
2. Sorts the scores in descending order.
3. Removes the selected anime itself.
4. Returns the Top-10 most similar titles.

---

## 🎬 Example Recommendation

### Input

```text
Steins;Gate
```

### Top Recommendations

| Rank | Anime                                      | Type    |
| ---: | ------------------------------------------ | ------- |
|    1 | Steins;Gate Movie: Fuka Ryouiki no Déjà vu | Movie   |
|    2 | Steins;Gate: Oukoubakko no Poriomania      | Special |
|    3 | Steins;Gate: Kyoukaimenjou no Missing Link | Special |
|    4 | Under the Dog                              | OVA     |
|    5 | Loups=Garous                               | Movie   |
|    6 | Loups=Garous Pilot                         | Special |
|    7 | Gankutsuou                                 | TV      |
|    8 | Ibara no Ou                                | Movie   |
|    9 | Higashi no Eden                            | TV      |
|   10 | Arve Rezzle: Kikaijikake no Yousei-tachi   | Movie   |

The returned recommendations show strong overlap with **Sci-Fi, Thriller, Mystery, and related genres**.

---

## 🎚️ Similarity Threshold Analysis

A similarity threshold was implemented to control how strictly the system defines "similar."

The system was tested using `Steins;Gate`.

| Threshold | Recommendations | Recommendation Behavior |
| --------: | --------------: | ----------------------- |
|   **0.8** |           **4** | Very strict             |
|   **0.4** |         **380** | Moderate                |
|   **0.1** |       **3,664** | Broad                   |

At a threshold of `0.8`, only highly similar anime are returned. At `0.1`, the system accepts much weaker similarity relationships and therefore returns many more titles.

### Key Observation

```text
Higher Similarity Threshold
          ↓
Fewer Recommendations
          ↓
Higher Similarity Requirement
```

```text
Lower Similarity Threshold
          ↓
More Recommendations
          ↓
Broader Recommendation Coverage
```

This demonstrates how similarity thresholds can be used to control the trade-off between **recommendation precision and coverage**.

---

# 🧪 Testing & Validation

Rather than relying only on visual inspection, the notebook includes **three automated validation tests**.

## Test 1 — Recommendation Output

The first test verifies that:

* The output is a Pandas DataFrame.
* Exactly 10 recommendations are returned.
* The target anime does not appear in its own recommendations.

### Result

```text
✓ Test Passed: Recommendation system returned 10 results.
✓ Test Passed: Target anime is not included.
```

**Status: PASS ✅**

---

## Test 2 — Cosine Similarity Validation

The second test validates:

* Similarity matrix dimensions.
* Valid similarity score range.
* Approximately `1.0` self-similarity for every anime.

### Result

```text
Similarity Matrix Shape: (12232, 12232)
Minimum Similarity: 0.0000000000
Maximum Similarity: 1.0000000000

✓ Test Passed: Similarity matrix dimensions are correct.
✓ Test Passed: Cosine similarity values are within the valid range.
✓ Test Passed: Each anime has approximately 1.0 self-similarity.
```

**Status: PASS ✅**

---

## Test 3 — Threshold Behavior

The third test validates the expected relationship between similarity threshold and recommendation count.

### Result

```text
Threshold 0.8 → 4 recommendations
Threshold 0.4 → 380 recommendations
Threshold 0.1 → 3664 recommendations

✓ Test Passed: Threshold behavior is working correctly.
✓ Higher threshold → fewer recommendations.
✓ Lower threshold → more recommendations.
```

**Status: PASS ✅**

### Overall Validation

```text
┌──────────────────────────────────────┐
│       RECOMMENDATION SYSTEM          │
│                                      │
│       Test 1       ✓ PASS            │
│       Test 2       ✓ PASS            │
│       Test 3       ✓ PASS            │
│                                      │
│       3 / 3 Tests Passed             │
└──────────────────────────────────────┘
```

---

## 🛠️ Technology Stack

| Technology            | Role                            |
| --------------------- | ------------------------------- |
| **Python**            | Core development                |
| **Pandas**            | Data loading and preprocessing  |
| **NumPy**             | Numerical operations            |
| **Scikit-learn**      | Machine learning utilities      |
| **TF-IDF**            | Feature extraction              |
| **Cosine Similarity** | Similarity computation          |
| **MinMaxScaler**      | Numerical feature normalization |
| **Jupyter Notebook**  | Development and experimentation |

---

## 📂 Dataset Features

The dataset contains:

| Feature    | Description             |
| ---------- | ----------------------- |
| `anime_id` | Unique anime identifier |
| `name`     | Anime title             |
| `genre`    | Anime genre(s)          |
| `type`     | Broadcast type          |
| `episodes` | Number of episodes      |
| `rating`   | Average user rating     |
| `members`  | Community member count  |

The notebook also explores numerical summaries and anime-type distributions during preprocessing.

---

## 📁 Project Structure

```text
anime-recommendation-system/
│
├── Recommendation System.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

### Local Dataset

The dataset is intentionally **not committed to GitHub**:

```text
anime.csv
```

CSV files are excluded through:

```gitignore
*.csv
```

This keeps the repository lightweight and avoids committing the dataset.

---

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/PavithraPN-01/anime-recommendation-system.git
```

### 2. Navigate to the Project

```bash
cd anime-recommendation-system
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

For Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the Dataset Locally

Place `anime.csv` in the project directory:

```text
anime-recommendation-system/
│
├── anime.csv
├── Recommendation System.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

> The dataset is required to execute the notebook but is intentionally excluded from version control.

### 6. Launch Jupyter

```bash
jupyter notebook
```

Open:

```text
Recommendation System.ipynb
```

Run the notebook cells sequentially.

---

## 💼 Skills Demonstrated

This project demonstrates practical experience with:

### Data Science

* Data preprocessing
* Missing-value treatment
* Exploratory data analysis
* Feature engineering
* Numerical feature normalization
* Statistical summaries

### Machine Learning

* Feature representation
* TF-IDF
* Vector similarity
* Cosine Similarity
* Content-based recommendation

### Software & Engineering Practices

* Modular recommendation functions
* Parameterized threshold experimentation
* Automated assertions
* Validation testing
* Reproducible notebook workflow
* Dependency management
* Git/GitHub project organization

---

## ⚠️ Limitations

The current implementation is a **content-based recommendation system**.

It does not currently use:

* User-item interaction history
* Individual user profiles
* Collaborative filtering
* User-specific preferences

The actual TF-IDF similarity calculation uses **genre and broadcast type**. Although `rating`, `members`, and `episodes` are normalized during preprocessing, those normalized numerical features are not currently included in the cosine-similarity feature matrix.
Therefore, the recommendations should be interpreted as **metadata-based similarity**, not personalized recommendations based on individual user behavior.

---

## 🚀 Future Enhancements

The system can be extended into a more production-oriented recommendation platform by:

### 1. Hybrid Recommendation

Combine:

```text
Content-Based Filtering
          +
Collaborative Filtering
          ↓
Hybrid Recommendation System
```

### 2. Weighted Feature Similarity

Incorporate:

* Genre
* Type
* Rating
* Episodes
* Popularity

using configurable feature weights.

### 3. Personalized Recommendations

Allow users to provide:

* Favorite anime
* Preferred genres
* Preferred formats
* Minimum rating

and generate personalized recommendations.

### 4. Interactive Application

Develop a Streamlit interface where users can:

```text
Select Anime
     ↓
Choose Similarity Threshold
     ↓
Generate Recommendations
     ↓
View Similarity Scores
```

### 5. Recommendation Evaluation

Future versions can introduce ranking-based metrics and user feedback to evaluate recommendation quality more systematically.

---

## 🎓 Project Learning Outcomes

Through this project, I gained practical experience in:

* Translating a recommendation-system problem into a data science workflow.
* Cleaning and preparing real-world tabular data.
* Engineering text-based features from categorical metadata.
* Applying TF-IDF to transform textual information into numerical vectors.
* Using Cosine Similarity for content comparison.
* Designing reusable recommendation functions.
* Experimenting with recommendation thresholds.
* Writing automated validation tests.
* Documenting a complete data science project for reproducibility.

---

## 👩‍💻 Author

### Pavithra P N

**Certified Data Science & Generative AI Professional**

Interested in:

* Data Science
* Data Analytics
* Statistical Analysis
* Machine Learning
* Generative AI

🔗 **GitHub:**
https://github.com/PavithraPN-01

---

## 🙏 Acknowledgments

I would like to acknowledge:

* The **Data Science learning and mentoring community** for guidance and support during the development of this project.
* The open-source communities behind **Python, Pandas, NumPy, Scikit-learn, and Jupyter** for providing the tools used to build and validate the solution.
* The providers of the anime metadata dataset used for educational and portfolio purposes.

---

## 📜 License

This project is licensed under the **MIT License**.

See the [`LICENSE`](LICENSE) file for details.

---

## ⭐ Project Highlights

```text
✓ End-to-End Recommendation System
✓ Content-Based Filtering
✓ TF-IDF Feature Engineering
✓ Cosine Similarity
✓ Top-10 Anime Recommendations
✓ Similarity Threshold Analysis
✓ 3 Automated Validation Tests
✓ 3/3 Tests Passed
✓ Clean Data Science Workflow
✓ GitHub-Ready Documentation
```

---

## 📬 Feedback & Contributions

Feedback, suggestions, and improvements are welcome.

If you find an issue or have an idea for improving the recommendation approach, feel free to open an issue or submit a pull request.
If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.

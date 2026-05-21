# Movie Recommendation System

## Project Overview

This project is a movie recommendation system built with Python and Streamlit. It reads a movie dataset, computes text-based similarity using TF-IDF, and presents recommendations through a user-friendly web interface. The aim is to help users discover movies similar to a selected title and to explore movies using filters such as genre, keywords, director, writer, actor, rating, runtime, and popularity.

## Key Files

- `app.py`: Main application and recommendation logic.
- `movies_dataset.csv`: Movie metadata used by the recommender.
- `tfidf_matrix.npy`: Serialized TF-IDF feature matrix for the dataset.
- `movie-recommendation-system.ipynb`: Exploratory notebook for development and analysis.
- `requirements.txt`: Python dependencies required to run the app.

## Project Goals

- Build a content-based recommendation engine.
- Provide a modern Streamlit UI for exploration and recommendation.
- Enable multiple search modes: title-based, genre-based, keyword-based, rating-based, and more.
- Support rich movie cards with metadata such as poster image, overview, director, actors, runtime, budget, and revenue.

## How the System Works

1. Data Loading
   - The app loads `movies_dataset.csv` into a pandas DataFrame.
   - It optionally loads precomputed TF-IDF data from `tfidf_matrix.npy` and `tfidf_vectorizer.pkl`.

2. TF-IDF Feature Construction
   - The app builds a combined corpus from movie `title`, `overview`, `genres`, and `keywords`.
   - It generates a TF-IDF matrix with `sklearn.feature_extraction.text.TfidfVectorizer`.

3. Similarity Computation
   - Recommendations are generated using cosine similarity between movie TF-IDF vectors.
   - The app finds the most similar movies to the selected title and returns the top recommendations.

4. Filtering and Scoring
   - Alternative recommendation modes use filtering logic in `filter_recommendations()`.
   - Movies are scored using a weighted combination of normalized rating, popularity, and keyword overlap.

## User Interface Features

- Sidebar controls for recommendation mode and filter parameters.
- Title search with fuzzy matching for near-title lookups.
- Multi-criteria filters for genres, keywords, directors, writers, actors, runtime, and rating.
- Global top lists for highest-rated, most popular, and top revenue movies.
- Detail lookup panel for any movie in the dataset.
- Styled cards with posters, metadata, and expandable details.

## Installation

1. Create a virtual environment and activate it.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

## Running the App

Start the Streamlit application:

```bash
streamlit run app.py
```

Then open the displayed local URL in your browser.

## Usage Guide

1. Open the app and use the sidebar to select a recommendation mode.
2. For `By Title`, enter a movie name or choose one from the list.
3. Set the desired number of recommendations using the slider.
4. Click `Recommend` to generate results.
5. Use `Movie Details Lookup` to inspect a single movie.
6. View the `Global Top Lists` for top-rated, most popular, and highest revenue movies.

## Implementation Notes

- Caching is implemented for movie data and TF-IDF resources using Streamlit decorators.
- The recommendation engine handles missing values gracefully and normalizes numeric fields.
- Genre parsing supports both pipe-separated (`|`) and comma-separated formats.
- Keyword parsing handles values separated by both `|` and commas.

## Limitations

- The system is content-based and does not use collaborative filtering.
- Recommendation quality depends on dataset completeness and metadata quality.
- Genre and keyword matching is exact-token-based, so synonyms may not match well.
- The current model does not account for time-based preferences or user personalization.

## Future Enhancements

- Add collaborative filtering using user ratings or explicit feedback.
- Improve natural language keyword matching with word embeddings or semantic search.
- Add year-based and language-based filters.
- Support more dataset formats and automated dataset validation.
- Add richer evaluation metrics such as precision@k, recall, or user satisfaction tests.

## Suggested Report Sections

Use these sections directly in your report:

1. Introduction
2. Objectives
3. Data Sources
4. System Architecture
5. Methodology
   - TF-IDF text processing
   - Cosine similarity recommendation
   - Filter-based ranking
6. Implementation Details
7. User Interface and Features
8. Results and Example Use Cases
9. Limitations
10. Future Work
11. Conclusion

## Example Report Synopsis

This movie recommendation system demonstrates how natural language processing and information retrieval techniques can power a practical content-based recommender. The app is designed for ease of use, enabling users to find movies through multiple paths while offering a polished presentation layer for exploration and analysis.

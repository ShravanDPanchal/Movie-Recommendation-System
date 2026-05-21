import os
import pickle
from typing import List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from difflib import get_close_matches
from sklearn.feature_extraction.text import TfidfVectorizer
from math import isfinite


BASE_PATH = ""


def load_movies(path: str = "movies_dataset.csv") -> pd.DataFrame:
    try:
        df = pd.read_csv(os.path.join(BASE_PATH, path))
        return df
    except Exception as e:
        st.error(f"Error loading {path}: {e}")
        return None


def load_tfidf_data(matrix_path: str = "tfidf_matrix.npz", vectorizer_path: str = "tfidf_vectorizer.pkl"):
    m_path = os.path.join(BASE_PATH, matrix_path)
    v_path = os.path.join(BASE_PATH, vectorizer_path)
    
    matrix = None
    vectorizer = None
    
    if os.path.exists(m_path):
        from scipy.sparse import load_npz
        matrix = load_npz(m_path)

    if os.path.exists(v_path):
        with open(v_path, "rb") as f:
            vectorizer = pickle.load(f)
            
    return matrix, vectorizer


def build_tfidf_data(df: pd.DataFrame, matrix_path: str = "tfidf_matrix.npz", vectorizer_path: str = "tfidf_vectorizer.pkl"):
    title = df.get("title", "").fillna("").astype(str)
    overview = df.get("overview", "").fillna("").astype(str)
    genres = df.get("genres", "").fillna("").astype(str)
    keywords = df.get("keywords", "").fillna("").astype(str)
    corpus = (title + " " + overview + " " + genres + " " + keywords).str.strip()
    
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vectorizer.fit_transform(corpus)
    
    try:
        from scipy.sparse import save_npz
        save_npz(os.path.join(BASE_PATH, matrix_path), matrix)
        with open(os.path.join(BASE_PATH, vectorizer_path), "wb") as f:
            pickle.dump(vectorizer, f)
    except Exception as e:
        st.warning(f"Could not save TF-IDF data: {e}")
        
    return matrix, vectorizer


def _to_float_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def _split_tags(val: str) -> List[str]:
    if not isinstance(val, str) or not val:
        return []
    for sep in [",", ";"]:
        val = val.replace(sep, "|")
    return [p.strip() for p in val.split("|") if p.strip()]


def _tokenize_keywords(val: str) -> List[str]:
    return _split_tags(val)


def _format_money(v) -> str:
    try:
        num = float(v)
        if not isfinite(num) or num == 0:
            return "N/A"
        if abs(num) >= 1_000_000_000:
            return f"${num/1_000_000_000:.2f}B"
        if abs(num) >= 1_000_000:
            return f"${num/1_000_000:.2f}M"
        if abs(num) >= 1_000:
            return f"${num/1_000:.2f}K"
        return f"${num:,.0f}"
    except Exception:
        return "N/A"


def _format_na(val) -> str:
    if pd.isna(val) or val == "" or val == 0 or val == "0" or val == "0.0" or str(val).lower() == "nan":
        return "N/A"
    return str(val)


def _row_to_result(row: pd.Series, score: float) -> dict:
    title_val = _format_na(row.get("title", ""))
    overview_val = _format_na(row.get("overview", ""))
    genres_val = row.get("genres", "")
    poster_val = row.get("poster_url", "")
    rating_val = _format_na(row.get("rating", ""))
    release_date_val = _format_na(row.get("release_date", ""))
    director_val = _format_na(row.get("director", ""))
    writer_val = _format_na(row.get("writer", ""))
    actors_val = row.get("actors", "")
    homepage_val = row.get("homepage", "")
    certificate_val = _format_na(row.get("certificate", ""))
    runtime_val = _format_na(row.get("runtime", ""))
    budget_val = row.get("budget", "")
    revenue_val = row.get("revenue", "")
    spoken_languages_val = row.get("spoken_languages", "")
    keywords_val = row.get("keywords", "")

    actors_list = _split_tags(str(actors_val)) if actors_val and not pd.isna(actors_val) else []
    actors_top4 = actors_list[:4] if actors_list else ["N/A"]

    keywords_list = _split_tags(str(keywords_val)) if keywords_val and not pd.isna(keywords_val) else []
    keywords_top5 = keywords_list[:5] if keywords_list else ["N/A"]

    spoken_langs = _split_tags(str(spoken_languages_val)) if spoken_languages_val and not pd.isna(spoken_languages_val) else ["N/A"]

    movie_genres = []
    if "genres" in row.index:
        movie_genres = _split_tags(genres_val)
    elif "listed_in" in row.index:
        movie_genres = _split_tags(row.get("listed_in", ""))
    
    if not movie_genres:
        movie_genres = ["N/A"]

    return {
        "title": title_val,
        "score": float(score),
        "overview": overview_val,
        "genres": movie_genres,
        "poster_url": str(poster_val) if not pd.isna(poster_val) else "",
        "rating": rating_val,
        "release_date": release_date_val,
        "director": director_val,
        "writer": writer_val,
        "actors": actors_top4,
        "homepage": str(homepage_val) if not pd.isna(homepage_val) and str(homepage_val).lower() != "nan" else "",
        "certificate": certificate_val,
        "runtime": runtime_val,
        "budget_fmt": _format_money(budget_val),
        "revenue_fmt": _format_money(revenue_val),
        "spoken_languages": spoken_langs,
        "keywords": keywords_top5,
    }


def _display_movie_card(r: dict, show_score: bool = True):
    cols = st.columns([1, 4])
    with cols[0]:
        img = r.get("poster_url") or "https://via.placeholder.com/140x200.png?text=Poster"
        st.image(img, width=120)
    with cols[1]:
        score_text = f"Score: {r['score']:.2f} | " if show_score and r.get('score', 0) > 0 else ""
        st.markdown(
            f"""
            <div class='card'>
                <div class='movie-title'>{r['title']}</div>
                <div class='meta-small'>{score_text}Rating: {r['rating']} | Genres: {', '.join(r['genres'])}</div>
            </div>
            """, 
            unsafe_allow_html=True
        )
        with st.expander("Show details"):
            homepage_link = f"<br/><span class='label'>Homepage:</span> <a href='{r['homepage']}' target='_blank'>{r['homepage']}</a>" if r.get('homepage') and r['homepage'] != "" else ""
            st.markdown(
                f"""
                <div class='card'>
                    <p>{r['overview']}</p>
                    <p>
                        <span class='label'>Director:</span> {r['director']} | 
                        <span class='label'>Writer:</span> {r['writer']}<br/>
                        <span class='label'>Actors:</span> {', '.join(r['actors'])}<br/>
                        <span class='label'>Keywords:</span> {', '.join(r['keywords'])}<br/>
                        <span class='label'>Spoken Languages:</span> {', '.join(r['spoken_languages'])}<br/>
                        <span class='label'>Release Date:</span> {r['release_date']}<br/>
                        <span class='label'>Revenue:</span> {r['revenue_fmt']} | 
                        <span class='label'>Budget:</span> {r['budget_fmt']} | 
                        <span class='label'>Runtime:</span> {r['runtime']} min | 
                        <span class='label'>Certificate:</span> {r['certificate']}
                        {homepage_link}
                    </p>
                </div>
                """, 
                unsafe_allow_html=True
            )


@st.cache_data
def recommend(title: str, _df: pd.DataFrame, _tfidf_matrix: any, top_n: int = 10, genre_filter: Optional[List[str]] = None):
    titles = _df["title"].tolist()
    if title not in titles:
        matches = get_close_matches(title, titles, n=1, cutoff=0.5)
        if matches:
            title = matches[0]
        else:
            return []
            
    idx = _df.index[_df["title"] == title].tolist()[0]
    if _tfidf_matrix is None or idx >= _tfidf_matrix.shape[0]:
        return []
        
    # Using dot product for sparse matrix is usually faster than linear_kernel
    sim_scores = (_tfidf_matrix[idx] @ _tfidf_matrix.T).toarray().flatten()
    related_indices = sim_scores.argsort()[::-1]
    
    results = []
    for i in related_indices:
        if i == idx:
            continue
        if i >= len(_df):
            continue
            
        row = _df.iloc[i]
        score = sim_scores[i]
        
        movie_genres = []
        if "genres" in _df.columns:
            movie_genres = _split_tags(row.get("genres", ""))
        elif "listed_in" in _df.columns:
            movie_genres = _split_tags(row.get("listed_in", ""))
        elif "type" in _df.columns:
            movie_genres = [str(row.get("type", ""))]
            
        if genre_filter and len(genre_filter) > 0:
            if not any(g in movie_genres for g in genre_filter):
                continue
                
        r = _row_to_result(row, float(score))
        r["genres"] = movie_genres
        results.append(r)
        
        if len(results) >= top_n:
            break
            
    return results


@st.cache_data
def filter_recommendations(_df: pd.DataFrame, mode: str, params: dict, top_n: int = 10) -> list:
    sub = _df.copy()
    if mode == "By Genre":
        want = params.get("genres") or []
        if "genres" in sub.columns and want:
            sub = sub[sub["genres"].fillna("").apply(lambda x: any(g in str(x) for g in want))]
    elif mode == "By Keywords":
        want_kw = [w.lower() for w in (params.get("keywords") or []) if w]
        if want_kw:
            def has_kw(x):
                toks = [t.lower() for t in _tokenize_keywords(str(x))]
                return any(w in toks for w in want_kw)
            sub = sub[sub.get("keywords", "").fillna("").apply(has_kw)]
    elif mode == "By Rating":
        min_rating = params.get("min_rating", 0.0)
        ratings = _to_float_series(sub.get("rating", pd.Series(dtype=float)))
        sub = sub[ratings >= float(min_rating)]
    elif mode == "By Director":
        d = str(params.get("director") or "").strip()
        if d:
            sub = sub[sub.get("director", "").fillna("").astype(str).str.lower() == d.lower()]
    elif mode == "By Writer":
        w = str(params.get("writer") or "").strip()
        if w:
            sub = sub[sub.get("writer", "").fillna("").astype(str).str.lower() == w.lower()]
    elif mode == "By Actor":
        a = str(params.get("actor") or "").strip()
        if a:
            sub = sub[sub.get("actors", "").fillna("").astype(str).str.contains(a, case=False, na=False)]
    elif mode == "By Runtime":
        rmin, rmax = params.get("runtime_min", 0), params.get("runtime_max", 1_000)
        runtimes = _to_float_series(sub.get("runtime", pd.Series(dtype=float)))
        sub = sub[(runtimes >= rmin) & (runtimes <= rmax)]
    elif mode == "By Release Year":
        ymin, ymax = params.get("year_min", 1900), params.get("year_max", 2026)
        years = pd.to_datetime(sub.get("release_date", ""), errors="coerce").dt.year
        sub = sub[(years >= ymin) & (years <= ymax)]
    elif mode == "By Spoken Languages":
        want_lang = [l.lower() for l in (params.get("languages") or []) if l]
        if want_lang:
            def has_lang(x):
                toks = [t.lower() for t in _split_tags(str(x))]
                return any(l in toks for l in want_lang)
            sub = sub[sub.get("spoken_languages", "").fillna("").apply(has_lang)]
    elif mode == "By Certificate":
        cert = str(params.get("certificate") or "").strip()
        if cert:
            sub = sub[sub.get("certificate", "").fillna("").astype(str) == cert]
    elif mode == "Multi Criteria":
        want_genres = params.get("genres") or []
        if "genres" in sub.columns and want_genres:
            sub = sub[sub["genres"].fillna("").apply(lambda x: any(g in str(x) for g in want_genres))]
        min_rating = params.get("min_rating", None)
        if min_rating is not None:
            ratings = _to_float_series(sub.get("rating", pd.Series(dtype=float)))
            sub = sub[ratings >= float(min_rating)]
        d = str(params.get("director") or "").strip()
        if d:
            sub = sub[sub.get("director", "").fillna("").astype(str).str.lower() == d.lower()]
        w = str(params.get("writer") or "").strip()
        if w:
            sub = sub[sub.get("writer", "").fillna("").astype(str).str.lower() == w.lower()]
        a = str(params.get("actor") or "").strip()
        if a:
            sub = sub[sub.get("actors", "").fillna("").astype(str).str.contains(a, case=False, na=False)]
        rmin = params.get("runtime_min", None)
        rmax = params.get("runtime_max", None)
        if rmin is not None and rmax is not None:
            runtimes = _to_float_series(sub.get("runtime", pd.Series(dtype=float)))
            sub = sub[(runtimes >= rmin) & (runtimes <= rmax)]
        ymin = params.get("year_min", None)
        ymax = params.get("year_max", None)
        if ymin is not None and ymax is not None:
            years = pd.to_datetime(sub.get("release_date", ""), errors="coerce").dt.year
            sub = sub[(years >= ymin) & (years <= ymax)]
        want_langs = [l.lower() for l in (params.get("languages") or []) if l]
        if want_langs:
            def has_lang(x):
                toks = [t.lower() for t in _split_tags(str(x))]
                return any(l in toks for l in want_langs)
            sub = sub[sub.get("spoken_languages", "").fillna("").apply(has_lang)]
        cert = params.get("certificate") or ""
        if cert:
            sub = sub[sub.get("certificate", "").fillna("").astype(str) == cert]
        want_kw = [t.lower() for t in (params.get("keywords") or []) if t]
        if want_kw:
            def has_kw(x):
                toks = [t.lower() for t in _tokenize_keywords(str(x))]
                return any(w in toks for w in want_kw)
            sub = sub[sub.get("keywords", "").fillna("").apply(has_kw)]

    if len(sub) == 0:
        return []

    score = pd.Series(0.0, index=sub.index)
    rating_num = _to_float_series(sub.get("rating", pd.Series(dtype=float))).fillna(0)
    pop_num = _to_float_series(sub.get("popularity", pd.Series(dtype=float))).fillna(0)
    kw_weight = pd.Series(0.0, index=sub.index)
    if mode in ("By Keywords", "Multi Criteria"):
        want_kw = [t.lower() for t in (params.get("keywords") or []) if t]
        if want_kw:
            def overlap_count(x):
                toks = [t.lower() for t in _tokenize_keywords(str(x))]
                return sum(1 for w in want_kw if w in toks)
            counts = sub.get("keywords", "").fillna("").apply(overlap_count).astype(float)
            if counts.max() > 0:
                kw_weight = counts / counts.max()
    if rating_num.max() > 0:
        score = score + 0.5 * (rating_num / (rating_num.max() if rating_num.max() else 1.0))
    if pop_num.max() > 0:
        score = score + 0.3 * (pop_num / (pop_num.max() if pop_num.max() else 1.0))
    if (mode in ("By Keywords", "Multi Criteria")) and (kw_weight.max() > 0 or kw_weight.sum() > 0):
        score = score + 0.2 * kw_weight

    sub = sub.assign(_score=score).sort_values(by="_score", ascending=False)
    out = []
    for _, row in sub.head(top_n).iterrows():
        out.append(_row_to_result(row, float(row["_score"])))
    return out


st.set_page_config(page_title="Movie Recommender", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #000000 0%, #3b0000 55%, #7a0000 100%);
        color: #f4eefc;
    }
    .card {
        background: linear-gradient(180deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
        border-radius: 12px;
        padding: 14px;
        margin-bottom: 12px;
        box-shadow: 0 6px 18px rgba(23,2,2,0.6);
    }
    .movie-title { font-weight:700; font-size:22px; line-height:1.2; }
    .score { color: #ff5c5c; font-weight:600 }
    .meta-small { font-size:15px; opacity:0.95 }
    .meta-large { font-size:16px; line-height:1.6; opacity:0.95 }
    .label { color:#ff8a8a; font-weight:600 }
    </style>
    <div style='padding:10px 0 18px'>
    <h1 style='margin:4px 0 0; color:#ffb3b3'>Movie Recommendation System</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def get_cached_movies():
    return load_movies()

@st.cache_data
def get_sidebar_options(df):
    if df is None:
        return {}
    
    # Pre-calculate all options for the sidebar
    if "genres" in df.columns:
        genre_list = sorted(df["genres"].dropna().astype(str).str.replace(",", "|").str.split("|").explode().str.strip().unique().tolist())
    elif "listed_in" in df.columns:
        genre_list = sorted(df["listed_in"].dropna().astype(str).str.replace(",", "|").str.split("|").explode().str.strip().unique().tolist())
    else:
        genre_list = []
        
    directors = sorted(df.get("director", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
    writers = sorted(df.get("writer", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
    
    actors_series = df.get("actors", pd.Series(dtype=str)).dropna().astype(str)
    all_actors = actors_series.str.replace(",", "|").str.split("|").explode().str.strip().unique().tolist()
    actors_list = sorted([a for a in all_actors if a])
    
    kw_raw = df.get("keywords", pd.Series(dtype=str)).dropna().astype(str)
    kw_all = []
    for v in kw_raw.tolist():
        kw_all.extend(_tokenize_keywords(v))
    keywords_list = sorted(list({k for k in kw_all if k}))
    
    rts = _to_float_series(df.get("runtime", pd.Series(dtype=float))).dropna()
    runtime_min, runtime_max = (0, 500)
    if not rts.empty:
        runtime_min, runtime_max = int(rts.min()), int(rts.max())
        
    rtg = _to_float_series(df.get("rating", pd.Series(dtype=float))).dropna()
    rating_min, rating_max = (0.0, 10.0)
    if not rtg.empty:
        rating_min, rating_max = float(rtg.min()), float(rtg.max())

    release_years = pd.to_datetime(df.get("release_date", ""), errors="coerce").dt.year.dropna()
    year_min, year_max = (1900, 2026)
    if not release_years.empty:
        year_min, year_max = int(release_years.min()), int(release_years.max())

    all_langs = sorted(df["spoken_languages"].dropna().astype(str).str.replace(",", "|").str.split("|").explode().str.strip().unique().tolist())
    certificates = sorted(df["certificate"].dropna().astype(str).unique().tolist())
    titles_list = df["title"].tolist()
    
    return {
        "genres": genre_list,
        "directors": directors,
        "writers": writers,
        "actors": actors_list,
        "keywords": keywords_list,
        "runtime": (runtime_min, runtime_max),
        "rating": (rating_min, rating_max),
        "years": (year_min, year_max),
        "languages": all_langs,
        "certificates": certificates,
        "titles": titles_list
    }

@st.cache_resource
def get_cached_tfidf(df):
    matrix, vectorizer = load_tfidf_data()
    if matrix is None or vectorizer is None or matrix.shape[0] != len(df):
        matrix, vectorizer = build_tfidf_data(df)
    return matrix, vectorizer

df = get_cached_movies()
tfidf_matrix = None
if df is not None:
    tfidf_matrix, vectorizer = get_cached_tfidf(df)

@st.cache_data
def get_top_lists(_df: pd.DataFrame, n: int = 50):
    # Top Rated
    df_r = _df.copy()
    df_r["rating"] = pd.to_numeric(df_r["rating"], errors="coerce")
    top_rated = df_r.sort_values("rating", ascending=False).head(n)
    
    # Most Popular
    df_p = _df.copy()
    df_p["popularity"] = pd.to_numeric(df_p["popularity"], errors="coerce")
    top_popular = df_p.sort_values("popularity", ascending=False).head(n)
    
    # Top Revenue
    df_v = _df.copy()
    df_v["revenue"] = pd.to_numeric(df_v["revenue"], errors="coerce")
    top_revenue = df_v.sort_values("revenue", ascending=False).head(n)
    
    return top_rated, top_popular, top_revenue

if df is None or tfidf_matrix is None:
    st.warning("Dataset or TF-IDF matrix not found. Place `movies_dataset.csv` next to this app.")
else:
    # Use cached sidebar options
    options = get_sidebar_options(df)
    genre_list = options.get("genres", [])
    directors = options.get("directors", [])
    writers = options.get("writers", [])
    actors_list = options.get("actors", [])
    keywords_list = options.get("keywords", [])
    runtime_min, runtime_max = options.get("runtime", (0, 500))
    rating_min, rating_max = options.get("rating", (0.0, 10.0))
    year_min, year_max = options.get("years", (1900, 2026))
    all_langs = options.get("languages", [])
    certificates = options.get("certificates", [])
    titles_list = options.get("titles", [])

    with st.sidebar:
        st.header("Controls")
        num_rec = st.slider("Number of recommendations", 3, 20, 8)
        
        mode = st.selectbox("Recommendation mode", ["By Title", "By Genre", "By Keywords", "By Rating", "By Director", "By Writer", "By Actor", "By Runtime", "By Release Year", "By Spoken Languages", "By Certificate", "Multi Criteria"])
        
        # Mode-specific inputs
        params = {}
        if mode == "By Genre":
            params["genres"] = st.multiselect("Pick genres", genre_list)
        elif mode == "By Keywords":
            params["keywords"] = st.multiselect("Pick keywords", keywords_list)
        elif mode == "By Rating":
            params["min_rating"] = st.slider("Minimum rating", rating_min, rating_max, 8.0)
        elif mode == "By Director":
            params["director"] = st.selectbox("Pick director", directors)
        elif mode == "By Writer":
            params["writer"] = st.selectbox("Pick writer", writers)
        elif mode == "By Actor":
            params["actor"] = st.selectbox("Pick actor", actors_list)
        elif mode == "By Runtime":
            rt_range = st.slider("Runtime range", runtime_min, runtime_max, (runtime_min, min(runtime_max, 180)))
            params["runtime_min"], params["runtime_max"] = rt_range
        elif mode == "By Release Year":
            col_y1, col_y2 = st.columns(2)
            with col_y1:
                manual_min = st.number_input("Min Year", year_min, year_max, max(year_min, 2000))
            with col_y2:
                manual_max = st.number_input("Max Year", year_min, year_max, year_max)
            params["year_min"], params["year_max"] = manual_min, manual_max
        elif mode == "By Spoken Languages":
            params["languages"] = st.multiselect("Pick languages", all_langs)
        elif mode == "By Certificate":
            params["certificate"] = st.selectbox("Pick certificate", certificates)
        elif mode == "Multi Criteria":
            params["genres"] = st.multiselect("Pick genres", genre_list)
            params["keywords"] = st.multiselect("Pick keywords", keywords_list)
            params["languages"] = st.multiselect("Pick languages", all_langs)
            params["min_rating"] = st.slider("Minimum rating", rating_min, rating_max, 7.0)
            params["director"] = st.selectbox("Pick director (optional)", [""] + directors)
            params["writer"] = st.selectbox("Pick writer (optional)", [""] + writers)
            params["actor"] = st.selectbox("Pick actor (optional)", [""] + actors_list)
            params["certificate"] = st.selectbox("Pick certificate (optional)", [""] + certificates)
            rt_range = st.slider("Runtime range", runtime_min, runtime_max, (runtime_min, min(runtime_max, 180)))
            params["runtime_min"], params["runtime_max"] = rt_range
            col_my1, col_my2 = st.columns(2)
            with col_my1:
                manual_my_min = st.number_input("Min Year ", year_min, year_max, year_min)
            with col_my2:
                manual_my_max = st.number_input("Max Year ", year_min, year_max, year_max)
            params["year_min"], params["year_max"] = manual_my_min, manual_my_max

    st.markdown("### Search movie")
    if mode == "By Title":
        col1, col2 = st.columns([3, 1])
        with col1:
            query = st.text_input("Type a movie title", value="The Godfather")
        with col2:
            pick = st.selectbox("Or pick a title", titles_list)
        use_title = pick if st.button("Use selected title") else query
    else:
        use_title = None

    if st.button("Recommend"):
        with st.spinner("Computing recommendations..."):
            if mode == "By Title":
                recs = recommend(use_title, df, tfidf_matrix, top_n=num_rec, genre_filter=params.get("genres"))
            else:
                recs = filter_recommendations(df, mode, params, top_n=num_rec)
        
        if not recs:
            st.info("No recommendations found.")
        else:
            st.markdown(f"### Recommendations — {mode if mode != 'By Title' else use_title}")
            for r in recs:
                _display_movie_card(r)

    st.markdown("---")
    st.markdown("### Movie Details Lookup")
    colx1, colx2 = st.columns([3, 1])
    with colx1:
        details_query = st.text_input("Type movie title for details", value="")
    with colx2:
        details_btn = st.button("Show details")
    
    if details_btn and details_query:
        matches = get_close_matches(details_query, titles_list, n=1, cutoff=0.5)
        if matches:
            row = df[df["title"] == matches[0]].iloc[0]
            r = _row_to_result(row, 0.0)
            _display_movie_card(r, show_score=False)

    st.markdown("---")
    st.header("Global Top Lists")
    t1, t2, t3 = st.tabs(["Top Rated", "Most Popular", "Top Revenue"])
    
    # Pre-fetch top lists (cached)
    top_rated_all, top_popular_all, top_revenue_all = get_top_lists(df)

    with t1:
        n_r = st.slider("Select N", 5, 50, 10, key="nr")
        top_list = top_rated_all.head(n_r)
        for _, row in top_list.iterrows():
            r = _row_to_result(row, 0.0)
            _display_movie_card(r, show_score=False)
            
    with t2:
        n_p = st.slider("Select N", 5, 50, 10, key="np")
        top_list = top_popular_all.head(n_p)
        for _, row in top_list.iterrows():
            r = _row_to_result(row, 0.0)
            _display_movie_card(r, show_score=False)
            
    with t3:
        n_v = st.slider("Select N", 5, 50, 10, key="nv")
        top_list = top_revenue_all.head(n_v)
        for _, row in top_list.iterrows():
            r = _row_to_result(row, 0.0)
            _display_movie_card(r, show_score=False)

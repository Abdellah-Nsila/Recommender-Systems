from types import SimpleNamespace
import pandas as pd
import pytest

from recommender.data import (
    COLUMNS,
    _extract_director,
    _extract_names,
    _parse_list,
    clean_columns,
    load_movies,
    validate_and_dedupe,
)


# ---------------------------------------------------------------------------
# 1. Parsing Helpers
# ---------------------------------------------------------------------------


def test_parse_list_handles_valid_and_invalid_inputs() -> None:
    valid = '[{"id": 28, "name": "Action"}, "ignore-non-dict", {"id": 12, "name": "Adventure"}]'
    assert _parse_list(valid) == [
        {"id": 28, "name": "Action"},
        {"id": 12, "name": "Adventure"},
    ]
    assert _parse_list("") == []
    assert _parse_list("   ") == []
    assert _parse_list(None) == []  # type: ignore[arg-type]
    assert _parse_list("not-valid-json") == []
    assert _parse_list('{"id": 1, "name": "NotAList"}') == []


def test_extract_names_respects_limit_and_missing_keys() -> None:
    raw = '[{"name": "Actor 1"}, {"id": 2}, {"name": "Actor 2"}, {"name": "Actor 3"}, {"name": "Actor 4"}]'
    assert _extract_names(raw) == ["Actor 1", "Actor 2", "Actor 3", "Actor 4"]
    assert _extract_names(raw, limit=3) == ["Actor 1", "Actor 2", "Actor 3"]
    assert _extract_names("invalid") == []


def test_extract_director_finds_director_or_returns_empty() -> None:
    crew_with_director = (
        '[{"job": "Producer", "name": "Jane Doe"}, '
        '{"job": " Director ", "name": "Christopher Nolan"}]'
    )
    crew_without_director = '[{"job": "Writer", "name": "Jonathan Nolan"}]'

    assert _extract_director(crew_with_director) == "Christopher Nolan"
    assert _extract_director(crew_without_director) == ""
    assert _extract_director("") == ""


# ---------------------------------------------------------------------------
# 2. Validation & Deduplication
# ---------------------------------------------------------------------------


def test_validate_and_dedupe_drops_invalid_and_duplicate_rows() -> None:
    raw_df = pd.DataFrame(
        [
            {"id": 1, "title": "  Inception  "},
            {"id": 1, "title": "Inception Duplicate ID"},  # duplicate id -> drop
            {"id": 2, "title": "Inception"},  # duplicate title after strip -> drop
            {"id": None, "title": "Missing ID"},  # missing id -> drop
            {"id": 3, "title": None},  # missing title -> drop
            {"id": 4, "title": "   "},  # blank title -> drop
            {"id": 5, "title": "Interstellar"},
        ]
    )

    result = validate_and_dedupe(raw_df)

    assert result["id"].tolist() == [1, 5]
    assert result["title"].tolist() == ["Inception", "Interstellar"]


# ---------------------------------------------------------------------------
# 3. Column Cleaning & Type Coercion
# ---------------------------------------------------------------------------


def test_clean_columns_parses_nested_fields_and_coerces_types() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "id": 10,
                "title": "The Matrix",
                "overview": "  A computer hacker learns about reality.  ",
                "genres": '[{"id": 28, "name": "Action"}, {"id": 878, "name": "Sci-Fi"}]',
                "keywords": '[{"id": 1, "name": "hacker"}, {"id": 2, "name": "simulation"}]',
                "cast": '[{"name": "Keanu"}, {"name": "Laurence"}, {"name": "Carrie-Anne"}, {"name": "Hugo"}]',
                "crew": '[{"job": "Director", "name": "Lana Wachowski"}]',
                "release_date": "1999-03-31",
                "vote_average": "8.7",
                "vote_count": "24000",
            },
            {
                "id": 11,
                "title": "Broken Metadata Movie",
                "overview": None,
                "genres": "bad-json",
                "keywords": None,
                "cast": "[]",
                "crew": "[]",
                "release_date": "not-a-date",
                "vote_average": "invalid",
                "vote_count": None,
            },
        ]
    )

    cleaned = clean_columns(raw_df)

    # Row 0: normal values
    assert cleaned.loc[0, "overview"] == "A computer hacker learns about reality."
    assert cleaned.loc[0, "genres"] == ["Action", "Sci-Fi"]
    assert cleaned.loc[0, "keywords"] == ["hacker", "simulation"]
    assert cleaned.loc[0, "cast"] == ["Keanu", "Laurence", "Carrie-Anne"]  # capped at 3
    assert cleaned.loc[0, "director"] == "Lana Wachowski"
    assert cleaned.loc[0, "release_date"] == pd.Timestamp("1999-03-31")
    assert cleaned.loc[0, "vote_average"] == pytest.approx(8.7)
    assert cleaned.loc[0, "vote_count"] == 24000

    # Row 1: fallback defaults on missing/malformed data
    assert cleaned.loc[1, "overview"] == ""
    assert cleaned.loc[1, "genres"] == []
    assert cleaned.loc[1, "keywords"] == []
    assert cleaned.loc[1, "cast"] == []
    assert cleaned.loc[1, "director"] == ""
    assert pd.isna(cleaned.loc[1, "release_date"])
    assert cleaned.loc[1, "vote_average"] == 0.0
    assert cleaned.loc[1, "vote_count"] == 0


# ---------------------------------------------------------------------------
# 4. End-to-End Pipeline (load_movies)
# ---------------------------------------------------------------------------


def test_load_movies_merges_cleans_and_resets_index(tmp_path, monkeypatch) -> None:
    movies_csv = tmp_path / "movies.csv"
    credits_csv = tmp_path / "credits.csv"

    pd.DataFrame(
        [
            {
                "id": 100,
                "title": "  Dropped Duplicate  ",
                "overview": "First",
                "genres": '[{"name": "Drama"}]',
                "keywords": "[]",
                "release_date": "2020-01-01",
                "vote_average": 7.5,
                "vote_count": 100,
            },
            {
                "id": 101,
                "title": "",  # invalid row -> will be dropped, creating an index gap
                "overview": "Invalid",
                "genres": "[]",
                "keywords": "[]",
                "release_date": "2020-01-01",
                "vote_average": 5.0,
                "vote_count": 10,
            },
            {
                "id": 102,
                "title": "Valid Movie",
                "overview": "Second",
                "genres": '[{"name": "Comedy"}]',
                "keywords": '[{"name": "buddy"}]',
                "release_date": "2021-06-15",
                "vote_average": 8.1,
                "vote_count": 500,
            },
            {
                "id": 999,  # not in credits.csv -> excluded by inner merge
                "title": "Unmatched Movie",
                "overview": "Third",
                "genres": "[]",
                "keywords": "[]",
                "release_date": "2022-01-01",
                "vote_average": 6.0,
                "vote_count": 50,
            },
        ]
    ).to_csv(movies_csv, index=False)

    pd.DataFrame(
        [
            {
                "movie_id": 100,
                "title": "Dropped Duplicate",
                "cast": '[{"name": "Alice"}]',
                "crew": '[{"job": "Director", "name": "Dir A"}]',
            },
            {
                "movie_id": 101,
                "title": "",
                "cast": "[]",
                "crew": "[]",
            },
            {
                "movie_id": 102,
                "title": "Valid Movie",
                "cast": '[{"name": "Bob"}, {"name": "Charlie"}]',
                "crew": '[{"job": "Director", "name": "Dir B"}]',
            },
        ]
    ).to_csv(credits_csv, index=False)

    monkeypatch.setattr(
        "recommender.data.load_settings",
        lambda: SimpleNamespace(
            data_dir=tmp_path,
            movies_file="movies.csv",
            credits_file="credits.csv",
        ),
    )

    df = load_movies()

    assert list(df.columns) == COLUMNS
    assert list(df.index) == [0, 1]  # contiguous 0..N-1 index for scikit-learn
    assert df["id"].tolist() == [100, 102]
    assert df["title"].tolist() == ["Dropped Duplicate", "Valid Movie"]
    assert df["director"].tolist() == ["Dir A", "Dir B"]
    assert pd.api.types.is_datetime64_any_dtype(df["release_date"])
    assert pd.api.types.is_float_dtype(df["vote_average"])
    assert pd.api.types.is_integer_dtype(df["vote_count"])
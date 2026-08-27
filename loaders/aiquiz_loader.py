import pandas as pd
import json
from pathlib import Path
from utils import get_academic_course


def calculate_pct_coverage(series, total_set):
    """Calculates percentage coverage of unique items against a total set."""
    if not total_set:
        return 0.0
    coverage = len(set(series.dropna()) & total_set) / len(total_set)
    return round(coverage * 100, 3)


def map_difficulty_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Maps difficulty levels to numeric values."""
    difficulty_map = {"facil": 0, "intermedio": 1, "avanzado": 2, "dificil": 2}
    df["diff_num"] = df["difficulty"].map(difficulty_map)
    return df


def load_aiquiz_data(file_path: str) -> pd.DataFrame:
    """Read the AIQuiz JSON file and clean it into a DataFrame."""
    print(f"Loading AIQuiz data...")
    processed_records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entry = json.loads(line)
                    processed_records.append(
                        {
                            "email": entry.get("studentEmail"),
                            "subject": entry.get("subject"),
                            "topic": entry.get("language"),
                            "subtopic": entry.get("topic"),
                            "difficulty": entry.get("difficulty"),
                            "correct": entry.get("correct"),
                            "date": entry.get("createdAt", {}).get("$date"),
                        }
                    )
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(processed_records)


def clean_aiquiz_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans the AIQuiz DataFrame by converting dates, calculating academic courses, and mapping."""
    print("Cleaning AIQuiz data...")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["course"] = df["date"].apply(get_academic_course)
    df = df.dropna(subset=["course"])

    df = df.map(lambda x: x.lower() if isinstance(x, str) else x)
    df = map_difficulty_to_numeric(df)
    df = aggregate_aiquiz_data(df)
    return df


def aggregate_aiquiz_data(df: pd.DataFrame) -> pd.DataFrame:
    """Applies aggregations and custom metrics based on subject structure."""
    print("Aggregating AIQuiz data...")
    with Path("exports/raw/aiquiz/estructura_asignaturas.json").open(
        "r", encoding="utf-8"
    ) as f:
        structure = json.load(f)

    results = []
    grouped = df.groupby(["email", "subject", "course"], sort=False)
    for (email, subject, course), group in grouped:
        struct = structure.get(subject, {})
        total_topics = set(struct.keys())
        total_subtopics = {item for items in struct.values() for item in items}

        row = {
            "email": email,
            "subject": subject,
            "course": course,
            "aiquiz_%_topics": calculate_pct_coverage(group["topic"], total_topics),
            "aiquiz_%_subtopics": calculate_pct_coverage(
                group["subtopic"], total_subtopics
            ),
            "aiquiz_%_difficulty": (
                round((group["diff_num"].mean() / 2) * 100, 3)
                if not group["diff_num"].isna().all()
                else 0.0
            ),
            "aiquiz_%_successes": round(group["correct"].mean() * 100, 3),
            "aiquiz_first_use": group["date"].min(),
            "aiquiz_last_use": group["date"].max(),
        }

        if "used_time" in group.columns:
            row["used_time_sum"] = round(group["used_time"].sum(), 3)
            row["used_time_mean"] = round(group["used_time"].mean(), 3)

        results.append(row)

    return pd.DataFrame(results)

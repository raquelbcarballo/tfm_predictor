import pandas as pd
from utils import add_subject_column, get_academic_course


def process_creation_at(df: pd.DataFrame) -> pd.DataFrame:
    """Processes the 'createdAt' column in the DataFrame to extract datetime and academic course information."""
    df["datetime"] = pd.to_datetime(
        df["createdAt"].astype(str).str.split().str[0:2].str.join(" "),
        errors="coerce",
        utc=True,
    )
    df.drop(columns=["createdAt"], inplace=True)

    df["course"] = df["datetime"].apply(get_academic_course)
    df = df.dropna(subset=["course"])

    return df


def load_autocorector_data(file_path: str) -> pd.DataFrame:
    """Read the Autocorector CSV file and clean it into a DataFrame."""
    print(f"Loading Autocorector data...")
    return pd.read_csv(file_path)


def clean_autocorector_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans the Autocorector DataFrame by processing dates and calculating academic courses."""
    print("Cleaning Autocorector data...")
    df = df.dropna()
    df = process_creation_at(df)
    df = aggregate_autocorector_data(df)
    df = add_subject_column(df)
    return df


def aggregate_autocorector_data(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa por assignment/email y luego por email/course."""
    print("Aggregating Autocorector data...")

    def _agg_first_level(group):
        submitted_rows = group[group["submitted"] == "t"]
        last_submitted_score = (
            submitted_rows["score"].iloc[-1] if len(submitted_rows) > 0 else 0
        )
        return pd.Series(
            {
                "course_id": group["courseId"].iloc[0],
                "median_score": group["score"].median(),
                "max_score": group["score"].max(),
                "min_score": group["score"].min(),
                "last_submitted_score": last_submitted_score,
                "attempts": len(group),
                "datetime_diff": group["datetime"].max() - group["datetime"].min(),
                "last_attempt": group["datetime"].max(),
            }
        )

    df_02 = (
        df.sort_values("datetime")
        .groupby(["assignmentId", "email", "course"])
        .apply(_agg_first_level)
        .reset_index()
    )

    df_03 = (
        df_02.groupby(["email", "course_id", "course"], dropna=False)
        .agg(
            autocorector_assignments_count=("assignmentId", "nunique"),
            autocorector_median_score=("median_score", "median"),
            autocorector_max_score=("max_score", "max"),
            autocorector_min_score=("min_score", "min"),
            autocorector_max_last_submitted_score=("last_submitted_score", "max"),
            autocorector_min_last_submitted_score=("last_submitted_score", "min"),
            autocorector_total_attempts=("attempts", "sum"),
            autocorector_median_attempts=("attempts", "median"),
            autocorector_max_attempts=("attempts", "max"),
            autocorector_min_attempts=("attempts", "min"),
            autocorector_median_datetime_diff=("datetime_diff", "median"),
            autocorector_max_datetime_diff=("datetime_diff", "max"),
            autocorector_min_datetime_diff=("datetime_diff", "min"),
            autocorector_first_attempt=("last_attempt", "min"),
            autocorector_last_attempt=("last_attempt", "max"),
        )
        .assign(
            autocorector_time_diff=lambda x: x["autocorector_last_attempt"]
            - x["autocorector_first_attempt"]
        )
        .reset_index()
    )
    return df_03

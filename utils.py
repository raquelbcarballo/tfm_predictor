import pandas as pd


def get_academic_course(date: pd.Timestamp) -> str:
    if pd.isna(date):
        return None
    year = date.year
    if date.month >= 9:
        start_year = year
        end_year = year + 1
    else:
        start_year = year - 1
        end_year = year

    return f"{str(start_year)[-2:]}/{str(end_year)[-2:]}"


def add_subject_column(df: pd.DataFrame) -> pd.DataFrame:
    df_moodle = pd.read_csv("exports/raw/moodle/moodle_course_ids.csv")
    df_moodle = df_moodle.map(lambda x: x.lower() if isinstance(x, str) else x)

    df = (
        df.merge(
            df_moodle[["id", "shortname"]],
            left_on="course_id",
            right_on="id",
            how="left",
        )
        .rename(columns={"shortname": "subject"})
        .drop(columns=["id", "course_id"])
    )

    first = ["email", "subject", "course"]
    df = df[first + [col for col in df.columns if col not in first]]
    return df


def reorganize_df(df):
    first = ["email", "subject", "course"]
    df = df[first + [col for col in df.columns if col not in first]]
    return df

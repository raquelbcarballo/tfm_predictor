import pandas as pd
from utils import get_academic_course, reorganize_df


def get_last_user_connections(df: pd.DataFrame, subject: str) -> pd.DataFrame:
    """Calculates the last connection of each user based on the 'Hora' column in the DataFrame."""
    datetime_col = pd.to_datetime(df["Hora"], format="%d/%m/%y, %H:%M:%S")
    df_result = (
        df.assign(datetime=datetime_col)
        .groupby("Nombre completo del usuario")["datetime"]
        .max()
        .reset_index()
    )
    df_result = df_result.rename(
        columns={
            "Nombre completo del usuario": "full_name",
            "datetime": "last_connection",
        }
    )
    df_result["last_connection"] = df_result["last_connection"].dt.strftime(
        "%d/%m/%y, %H:%M:%S"
    )
    df_result["subject"] = subject
    return df_result


def load_moodle_data(
    users: str,
    logs_bbdd_gib: str,
    logs_bdfi_gisd: str,
    logs_bbdd: str,
    logs_bdfi: str,
    logs_bdnr: str,
    logs_cdps: str,
    logs_core: str,
    logs_fbid: str,
    logs_ibdn: str,
    logs_iweb: str,
    logs_sibd: str,
) -> pd.DataFrame:
    """Read the Moodle CSV file and clean it into a DataFrame."""
    print(f"Loading Moodle data...")
    df_users = pd.read_csv(users)
    df_users = df_users.map(lambda x: x.lower() if isinstance(x, str) else x)

    df_logs_bbdd_gib = pd.read_excel(logs_bbdd_gib)
    df_logs_bdfi_gisd = pd.read_excel(logs_bdfi_gisd)
    df_logs_bbdd = pd.read_csv(logs_bbdd, low_memory=False)
    df_logs_bdfi = pd.read_excel(logs_bdfi)
    df_logs_bdnr = pd.read_excel(logs_bdnr)
    df_logs_cdps = pd.read_excel(logs_cdps)
    df_logs_core = pd.read_excel(logs_core)
    df_logs_fbid = pd.read_excel(logs_fbid)
    df_logs_ibdn = pd.read_excel(logs_ibdn)
    df_logs_iweb = pd.read_csv(logs_iweb)
    df_logs_sibd = pd.read_excel(logs_sibd)

    return (
        df_users,
        df_logs_bbdd_gib,
        df_logs_bdfi_gisd,
        df_logs_bbdd,
        df_logs_bdfi,
        df_logs_bdnr,
        df_logs_cdps,
        df_logs_core,
        df_logs_fbid,
        df_logs_ibdn,
        df_logs_iweb,
        df_logs_sibd,
    )


def clean_moodle_data(
    df_users: pd.DataFrame,
    df_logs_bbdd_gib: pd.DataFrame,
    df_logs_bdfi_gisd: pd.DataFrame,
    df_logs_bbdd: pd.DataFrame,
    df_logs_bdfi: pd.DataFrame,
    df_logs_bdnr: pd.DataFrame,
    df_logs_cdps: pd.DataFrame,
    df_logs_core: pd.DataFrame,
    df_logs_fbid: pd.DataFrame,
    df_logs_ibdn: pd.DataFrame,
    df_logs_iweb: pd.DataFrame,
    df_logs_sibd: pd.DataFrame,
) -> pd.DataFrame:
    """Cleans the Moodle DataFrame by processing dates and calculating academic courses."""
    print("Cleaning Moodle data...")

    df_last_conn_bbdd_gib = get_last_user_connections(df_logs_bbdd_gib, "bbdd_gib")
    df_last_conn_bdfi_gisd = get_last_user_connections(df_logs_bdfi_gisd, "bdfi_gisd")
    df_last_conn_bbdd = get_last_user_connections(df_logs_bbdd, "bbdd")
    df_last_conn_bdfi = get_last_user_connections(df_logs_bdfi, "bdfi")
    df_last_conn_bdnr = get_last_user_connections(df_logs_bdnr, "bdnr")
    df_last_conn_cdps = get_last_user_connections(df_logs_cdps, "cdps")
    df_last_conn_core = get_last_user_connections(df_logs_core, "core")
    df_last_conn_fbid = get_last_user_connections(df_logs_fbid, "fbid")
    df_last_conn_ibdn = get_last_user_connections(df_logs_ibdn, "ibdn")
    df_last_conn_iweb = get_last_user_connections(df_logs_iweb, "iweb")
    df_last_conn_sibd = get_last_user_connections(df_logs_sibd, "sibd")

    df_last_connection = pd.concat(
        [
            df_last_conn_bbdd_gib,
            df_last_conn_bdfi_gisd,
            df_last_conn_bbdd,
            df_last_conn_bdfi,
            df_last_conn_bdnr,
            df_last_conn_cdps,
            df_last_conn_core,
            df_last_conn_fbid,
            df_last_conn_ibdn,
            df_last_conn_iweb,
            df_last_conn_sibd,
        ],
        ignore_index=True,
    )

    df_last_connection["full_name"] = df_last_connection["full_name"].str.lower()

    df = df_last_connection.merge(
        df_users[["full_name", "email"]], on="full_name", how="left"
    )
    df = df.dropna(subset=["email"])
    df = df.drop(columns=["full_name"])

    df["last_connection"] = pd.to_datetime(
        df["last_connection"],
        format="%d/%m/%y, %H:%M:%S",
    )
    df["course"] = df["last_connection"].apply(get_academic_course)
    df = df.dropna(subset=["course"])

    df = reorganize_df(df)
    return df

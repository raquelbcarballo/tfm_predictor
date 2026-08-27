import pandas as pd
from utils import reorganize_df


def load_notes_data(
    bbdd_notes: str,
    bdfi_notes: str,
    iweb_notes: str,
    sibd_notes: str,
) -> pd.DataFrame:
    """Read the Notes files and clean it into a DataFrame."""
    print(f"Loading Notes data...")

    df_bbdd = pd.read_excel(bbdd_notes)
    df_bdfi = pd.read_excel(bdfi_notes)
    df_iweb = pd.read_excel(iweb_notes)
    df_sibd = pd.read_excel(sibd_notes)

    return (
        df_bbdd,
        df_bdfi,
        df_iweb,
        df_sibd,
    )


def clean_notes_data(
    df_bbdd: pd.DataFrame,
    df_bdfi: pd.DataFrame,
    df_iweb: pd.DataFrame,
    df_sibd: pd.DataFrame,
) -> pd.DataFrame:
    print("Cleaning Notes data...")

    df_bbdd = df_bbdd[["Dirección de correo", "NOTA PARCIAL"]].rename(
        columns={"Dirección de correo": "email", "NOTA PARCIAL": "note"}
    )
    df_bbdd["course"] = "25/26"
    df_bbdd["subject"] = "bbdd"

    df_bdfi = df_bdfi[
        ["Dirección de correo", "FINAL ESTA PARTE DE LA ASIGNATURA"]
    ].rename(
        columns={
            "Dirección de correo": "email",
            "FINAL ESTA PARTE DE LA ASIGNATURA": "note",
        }
    )
    df_bdfi["course"] = "25/26"
    df_bdfi["subject"] = "bdfi"

    df_iweb = df_iweb[["Dirección de correo", "TOTAL CON ESCAPE ROOM"]].rename(
        columns={"Dirección de correo": "email", "TOTAL CON ESCAPE ROOM": "note"}
    )
    df_iweb["course"] = "25/26"
    df_iweb["subject"] = "iweb"

    df_sibd = df_sibd[["Dirección de correo", "Total del curso (Real)"]].rename(
        columns={"Dirección de correo": "email", "Total del curso (Real)": "note"}
    )
    df_sibd["course"] = "25/26"
    df_sibd["subject"] = "sibd"

    df = pd.concat([df_bbdd, df_bdfi, df_iweb, df_sibd], ignore_index=True)

    df = reorganize_df(df)
    return df

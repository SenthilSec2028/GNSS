"""Verify the dedicated local login and create the project .env without overwriting files."""
from getpass import GetPassWarning, getpass
from io import StringIO
from pathlib import Path
import sys
import warnings

from dotenv import dotenv_values
import psycopg


ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"
DB = "gnss_map_matching"
USER = "gnss_user"


def configuration(password: str) -> str:
    # Preserve literal quotes and backslashes in python-dotenv single-quoted values.
    escaped = password.replace("\\", "\\\\").replace("'", "\\'")
    return (
        "POSTGRES_HOST=127.0.0.1\nPOSTGRES_PORT=5432\n"
        f"POSTGRES_DB={DB}\nPOSTGRES_USER={USER}\nPOSTGRES_PASSWORD='{escaped}'\n"
        "ALLOW_SQLITE_FALLBACK=false\n"
        f"SQLITE_FALLBACK_PATH={(ROOT / 'data/runtime/gnss_step16_fallback.db').as_posix()}\n"
    )


def main() -> None:
    if ENV.exists():
        sys.exit("Existing .env preserved. Review configuration locally.")
    warnings.simplefilter("error", GetPassWarning)
    password = getpass("Re-enter the NEW GNSS app password for .env (hidden): ")
    if not password:
        sys.exit("Empty password. No file created.")
    content = configuration(password)
    if dotenv_values(stream=StringIO(content)).get("POSTGRES_PASSWORD") != password:
        sys.exit("Password cannot be represented literally in .env. No file created.")
    try:
        with psycopg.connect(host="127.0.0.1", port=5432, dbname=DB, user=USER,
                             password=password, connect_timeout=5) as conn:
            for table in ("gnss_trajectories", "gnss_processing_runs", "gnss_classification_points"):
                conn.execute(psycopg.sql.SQL("SELECT 1 FROM public.{} LIMIT 0").format(
                    psycopg.sql.Identifier(table)
                ))
    except psycopg.Error:
        sys.exit("GNSS login or table check failed. No .env written. Retry step16_configure.py only.")
    with ENV.open("x", encoding="utf-8") as output:
        output.write(content)
    print("GNSS login and three tables verified. Local .env created.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, GetPassWarning, KeyboardInterrupt):
        sys.exit("Local configuration interrupted. Check the terminal and file permissions.")

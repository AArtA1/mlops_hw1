"""Settings come from environment variables. The defaults run the image on its own, as in homework 1."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

BUNDLED_MODEL = Path(__file__).resolve().parent.parent / "model" / "california_housing.onnx"


@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    name: str
    user: str
    password: str = field(repr=False)


@dataclass(frozen=True)
class Settings:
    model_name: str = "california-housing"
    model_path: Path = BUNDLED_MODEL
    version: str = "dev"
    database: DatabaseSettings | None = None  # no database: only raw features are accepted

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        database = None
        if env.get("DB_HOST"):
            database = DatabaseSettings(
                host=env["DB_HOST"],
                port=int(env.get("DB_PORT", "5432")),
                name=env["DB_NAME"],
                user=env["DB_USER"],
                password=env["DB_PASSWORD"],
            )
        return cls(
            model_name=env.get("MODEL_NAME") or cls.model_name,
            model_path=Path(env.get("MODEL_PATH") or cls.model_path),
            version=env.get("APP_VERSION") or cls.version,
            database=database,
        )

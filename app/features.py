"""Feature store: raw district features read from PostgreSQL by district id."""

import asyncpg
import numpy as np

from app.config import DatabaseSettings

COLUMNS = (
    "med_inc",
    "house_age",
    "ave_rooms",
    "ave_bedrms",
    "population",
    "ave_occup",
    "latitude",
    "longitude",
)
QUERY = (
    f"SELECT district_id, {', '.join(COLUMNS)} FROM district_features WHERE district_id = ANY($1::bigint[])"
)
TIMEOUT_SECONDS = 2.0


class FeatureStoreUnavailable(Exception):
    pass


class UnknownDistrict(Exception):
    pass


class FeatureStore:
    def __init__(self, settings: DatabaseSettings) -> None:
        self._settings = settings
        self._pool: asyncpg.Pool | None = None

    async def open(self) -> None:
        # min_size=0 opens connections on demand, so the server starts and stays ready without the database.
        self._pool = await asyncpg.create_pool(
            host=self._settings.host,
            port=self._settings.port,
            database=self._settings.name,
            user=self._settings.user,
            password=self._settings.password,
            min_size=0,
            max_size=5,
            timeout=TIMEOUT_SECONDS,
            command_timeout=TIMEOUT_SECONDS,
        )

    async def close(self) -> None:
        if self._pool:
            self._pool.terminate()

    async def fetch(self, district_ids: list[int]) -> np.ndarray:
        """Features in the order of district_ids. Not cached: a change in the database shows up at once."""
        try:
            async with self._pool.acquire(timeout=TIMEOUT_SECONDS) as connection:
                records = await connection.fetch(QUERY, district_ids)
        except (OSError, TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
            raise FeatureStoreUnavailable(f"{type(exc).__name__}: {exc}") from exc

        rows = {record["district_id"]: record for record in records}
        for district_id in district_ids:
            if district_id not in rows:
                raise UnknownDistrict(f"unknown district_id {district_id}")
        return np.array(
            [[rows[district_id][column] for column in COLUMNS] for district_id in district_ids],
            dtype=np.float32,
        )

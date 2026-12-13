"""Tests run in-process by default, or against a live server when BASE_URL is set (CI, real image)."""

import os

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def client():
    base_url = os.environ.get("BASE_URL")
    if base_url:
        with httpx.Client(base_url=base_url, timeout=30) as live:
            yield live
    else:
        from app.main import app

        with TestClient(app, raise_server_exceptions=False) as local:
            yield local

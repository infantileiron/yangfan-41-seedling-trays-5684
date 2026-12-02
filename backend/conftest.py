"""pytest 全局环境。

- 本机直接跑（无 Compose 环境变量）时，把存储指到隔离的临时 SQLite，
  不依赖 PostgreSQL / Redis；
- 若运行环境已提供 DATABASE_URL（例如后端容器内），则沿用该库，
  只补建表与测试账号，不清理任何既有业务数据；
- 显式把 backend/ 放入 sys.path，保证 `pytest` 控制台入口与
  `python -m pytest` 都能导入 src / scripts / migrations。
"""

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/yangfan_trial_pytest.db?check_same_thread=False")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("JWT_SECRET", "pytest-jwt-secret-" + "a" * 40)
os.environ.setdefault("JWT_ISSUER", "pytest-issuer")
os.environ.setdefault("SEED_DEMO", "false")

import pytest
from fastapi.testclient import TestClient

from migrations.bootstrap import migrate
from src.config.settings import Session, engine
from src.main import app
from src.models.account import Account
from src.utils.passwords import hash_password

ANALYST_EMAIL = "trial-analyst@demo.local"
ANALYST_PASSWORD = "Trial-test-2026!"


@pytest.fixture(scope="session")
def database_ready():
    migrate(engine)
    with Session.begin() as db:
        if db.get(Account, ANALYST_EMAIL) is None:
            db.add(Account(email=ANALYST_EMAIL, role="analyst",
                           password_hash=hash_password(ANALYST_PASSWORD)))
    yield


@pytest.fixture()
def client(database_ready):
    with TestClient(app) as test_client:
        response = test_client.post("/api/auth/login", json={
            "email": ANALYST_EMAIL, "password": ANALYST_PASSWORD})
        assert response.status_code == 200, response.text
        test_client.headers["Authorization"] = f"Bearer {response.json()['token']}"
        yield test_client


@pytest.fixture()
def anonymous_client(database_ready):
    with TestClient(app) as test_client:
        yield test_client

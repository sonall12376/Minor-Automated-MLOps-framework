
from pathlib import Path
from unittest.mock import MagicMock, patch
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.payload_adapter import normalize_run
from backend.services.production_service import create_demo_batch
from backend.schemas import ProductionRequest


OLD_RUN = "20261121_183059_d961cb66"
NEW_RUN = "20261202_130310_a11671d0"


def test_old_payload():
    result = normalize_run(OLD_RUN)

    assert result["source"] == "legacy"
    assert result["record_count"] == 70
    assert len(result["feature_rows"]) == 3

    print("Legacy payload: PASS")


def test_new_payload():
    result = normalize_run(NEW_RUN)

    assert result["source"] == "open_meteo"
    assert result["record_count"] == 70
    assert len(result["feature_rows"]) == 6
    assert len(result["predictions"]["records"]) == 70

    print("Open-Meteo payload: PASS")


def test_database_integration_without_writes():
    # Mock SQLAlchemy session.
    fake_db = MagicMock()

    # No existing batch.
    fake_db.query.return_value.filter.return_value.first.return_value = None

    # Fake refresh operation does not access a real database.
    fake_db.refresh.return_value = None

    request = ProductionRequest(batch_name=NEW_RUN)

    with patch(
        "backend.services.production_service.normalize_run"
    ) as mock_normalize:

        mock_normalize.return_value = normalize_run(NEW_RUN)

        result = create_demo_batch(fake_db, request)

    assert result.batch_name == NEW_RUN

    # Verify that the function attempted to create
    # the database records using the mock session.
    assert fake_db.add.call_count == 2
    assert fake_db.add_all.call_count == 1
    assert fake_db.commit.call_count == 1

    print("Mock database integration: PASS")


if __name__ == "__main__":

    print("\n================================")
    print("BACKEND INTEGRATION TESTS")
    print("================================")

    test_old_payload()
    test_new_payload()
    test_database_integration_without_writes()

    print("\nAll backend integration tests passed!")

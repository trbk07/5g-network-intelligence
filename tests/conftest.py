"""Never execute model-fitting tests on the owner's local computer."""
import pytest

from src.utils.runtime import is_cloud_runtime


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Expose every hosted fitting test to ``-m 'not fitting'`` before selection."""
    for item in items:
        if "cloud_training" in item.keywords:
            item.add_marker(pytest.mark.fitting)
    if not is_cloud_runtime():
        marker = pytest.mark.skip(reason="Owner forbids local training; run this test in Colab/Kaggle")
        for item in items:
            if "cloud_training" in item.keywords:
                item.add_marker(marker)

import pytest

from app.services import vectorstore


@pytest.fixture(autouse=True)
def clean_db_before_each():
    vectorstore.reset()
    vectorstore.get_collection()
    yield

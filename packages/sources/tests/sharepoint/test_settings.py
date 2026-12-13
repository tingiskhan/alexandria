import pytest
from pydantic import ValidationError

from .fakes import settings


def test_a_site_or_a_drive_id_is_required() -> None:
    with pytest.raises(ValidationError, match="ALEXANDRIA_SHAREPOINT_SITE or ALEXANDRIA_SHAREPOINT_DRIVE_ID"):
        settings(site=None)

    assert settings(site=None, drive_id="b!abc").drive_id == "b!abc"

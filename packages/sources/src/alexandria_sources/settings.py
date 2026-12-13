"""Which source to use. Each backend keeps its own settings class next to its code."""

from typing import Literal

from pydantic_settings import BaseSettings

from alexandria_core.settings import settings_config


class SourceSettings(BaseSettings):
    """Which file source to sync from (ALEXANDRIA_SOURCE_*)."""

    model_config = settings_config("ALEXANDRIA_SOURCE_")

    kind: Literal["dropbox", "s3", "sharepoint"]  # which backend in alexandria_sources to use

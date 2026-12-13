"""Settings for the MCP server: its HTTP transport and page images."""

from pathlib import Path
from typing import Annotated

from mcp.server.transport_security import TransportSecuritySettings
from pydantic import NonNegativeInt, field_validator
from pydantic_settings import BaseSettings, NoDecode

from alexandria_core.settings import settings_config

LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")


class McpSettings(BaseSettings):
    """The MCP server's settings (ALEXANDRIA_MCP_*).

    Where `--transport streamable-http` listens (stdio ignores that), and whether to serve page images.
    """

    model_config = settings_config("ALEXANDRIA_MCP_")

    host: str = "127.0.0.1"  # localhost only; a container sets 0.0.0.0 and publishes the port on localhost
    port: int = 8000
    # Other names clients reach it by, comma-separated in the environment, e.g. an authenticating proxy's.
    allowed_hosts: Annotated[tuple[str, ...], NoDecode] = ()
    # Serve `get_page_images`, which renders pages from the original files in the source. Needs the source settings
    # (ALEXANDRIA_SOURCE_KIND and that backend's), ideally with read-only credentials of the server's own.
    page_images: bool = False
    # Recently downloaded originals, so rendering one page of a large file doesn't download it every time.
    page_cache_dir: Path = Path.home() / ".cache" / "alexandria" / "originals"
    page_cache_max_bytes: NonNegativeInt = 1_000_000_000  # 0 turns the cache off

    @field_validator("allowed_hosts", mode="before")
    @classmethod
    def _split(cls, value: object) -> object:
        """Split the comma-separated environment value."""
        return tuple(host.strip() for host in value.split(",") if host.strip()) if isinstance(value, str) else value

    def transport_security(self) -> TransportSecuritySettings:
        """Reject requests for any other Host or Origin, so a web page can't reach the server by DNS rebinding.

        The SDK does this by itself only when `host` is a localhost address, which it isn't in a container.
        """
        hosts = (*LOCAL_HOSTS, *self.allowed_hosts)
        return TransportSecuritySettings(
            allowed_hosts=[pattern for host in hosts for pattern in (host, f"{host}:*")],
            allowed_origins=[
                pattern
                for host in hosts
                for scheme in ("http", "https")
                for pattern in (f"{scheme}://{host}", f"{scheme}://{host}:*")
            ],
        )

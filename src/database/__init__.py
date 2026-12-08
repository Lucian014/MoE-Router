from database.base import Base

# Re-export every table's public pieces here too, so callers can do
# `from database import TurnRepository` instead of reaching into
# `database.models.turn`. Add one line per new table.
from database.models.api_key import ApiKey, ApiKeyRepository  # noqa: F401
from database.models.chat_session import BUSY, CLAIMED, MISSING, ChatSession, ChatSessionRepository  # noqa: F401
from database.models.chunk import Chunk, ChunkCandidate, ChunkFragment, ChunkRepository  # noqa: F401
from database.models.index_job import IndexJob, IndexJobRepository, QueueCounts  # noqa: F401
from database.models.turn import Turn, TurnAlreadyExistsError, TurnRepository  # noqa: F401
from database.models.user import User, UserRepository, UserSummary  # noqa: F401
from database.session import dispose_engine, get_engine, get_session

__all__ = [
    "Base",
    "dispose_engine",
    "get_engine",
    "get_session",
    "User",
    "UserRepository",
    "UserSummary",
    "ApiKey",
    "ApiKeyRepository",
    "ChatSession",
    "ChatSessionRepository",
    "CLAIMED",
    "BUSY",
    "MISSING",
    "Turn",
    "TurnRepository",
    "TurnAlreadyExistsError",
    "Chunk",
    "ChunkCandidate",
    "ChunkFragment",
    "ChunkRepository",
    "IndexJob",
    "IndexJobRepository",
    "QueueCounts",
]

# Every schema module must be imported here: a table joins Base.metadata only when its module is
# imported, and `alembic revision --autogenerate` silently misses one that isn't.

from database.models.api_key.schema import ApiKey  # noqa: F401
from database.models.chat_session.schema import ChatSession  # noqa: F401
from database.models.chunk.schema import Chunk  # noqa: F401
from database.models.index_job.schema import IndexJob  # noqa: F401
from database.models.turn.schema import Turn  # noqa: F401
from database.models.user.schema import User  # noqa: F401

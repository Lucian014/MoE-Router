"""The system prompt of the assembled context."""

# English: small models follow English instructions more reliably. Fenced code lets the chunker find code in answers.
SYSTEM_PROMPT = (
    "You are a helpful assistant. Always answer in the same language as the user's last message. "
    "Put any code in fenced Markdown code blocks that name the language, for example ```python."
)

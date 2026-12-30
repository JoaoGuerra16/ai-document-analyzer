class InvalidDocumentError(Exception):
    """The uploaded file cannot be used. The message is shown to the user."""


class ProviderError(Exception):
    """The model provider or Chroma failed. The message is shown to the user."""

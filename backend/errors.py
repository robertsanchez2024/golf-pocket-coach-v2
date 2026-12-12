class VideoError(Exception):
    """A problem the user can fix. app.py turns it into a JSON error response."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

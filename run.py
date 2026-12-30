"""Launch the real-time E-Commerce Product Recommendation Engine server."""
from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=False)

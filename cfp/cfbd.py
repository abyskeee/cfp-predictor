"""A small CollegeFootballData (CFBD) API client with a local JSON cache.

Every response is saved under data/cache/ so repeated runs make no extra API
calls (the free tier has a monthly call limit). Responses for the current
season expire after a few hours so new results get picked up.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import requests

from cfp import config


def load_api_key():
    """Return the API key from the environment, or from a local .env file."""
    key = os.environ.get(config.CFBD_KEY_ENV, "").strip()
    if key:
        return key
    env_file = config.PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == config.CFBD_KEY_ENV and value.strip():
                return value.strip().strip('"').strip("'")
    return None


class CFBDClient:
    def __init__(self, api_key, cache_dir=config.CACHE_DIR, refresh=False):
        self.session = requests.Session()
        self.session.headers.update(
            {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        )
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh  # True = ignore the cache and re-download everything
        self.api_calls = 0

    def _cache_path(self, endpoint, params):
        # A readable file name plus a short hash, e.g. games_2024_regular_1a2b3c4d.json
        label = "_".join(str(v) for v in params.values())
        digest = hashlib.md5(json.dumps([endpoint, params], sort_keys=True).encode()).hexdigest()[:8]
        name = f"{endpoint.strip('/').replace('/', '-')}_{label}_{digest}.json"
        return self.cache_dir / name

    def _is_fresh(self, path, params):
        if self.refresh or not path.exists():
            return False
        if params.get("year") == config.CURRENT_SEASON or "year" not in params:
            age_hours = (time.time() - path.stat().st_mtime) / 3600
            return age_hours < config.CURRENT_SEASON_CACHE_HOURS
        return True  # finished seasons do not change

    def get(self, endpoint, **params):
        path = self._cache_path(endpoint, params)
        if self._is_fresh(path, params):
            return json.loads(path.read_text())

        url = config.CFBD_BASE_URL + endpoint
        for attempt in range(3):
            response = self.session.get(url, params=params, timeout=60)
            self.api_calls += 1
            if response.status_code == 429:  # rate limited: back off and retry
                time.sleep(5 * (attempt + 1))
                continue
            if response.status_code == 401:
                raise RuntimeError("CFBD rejected the API key (HTTP 401). Check CFBD_API_KEY.")
            response.raise_for_status()
            data = response.json()
            path.write_text(json.dumps(data))
            time.sleep(0.3)  # be polite to the API
            return data
        raise RuntimeError(f"CFBD kept rate-limiting {endpoint} {params}")

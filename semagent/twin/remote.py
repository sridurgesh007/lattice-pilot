"""The real Virtual SEM server, through the organisers' client, with patient retries on 429 and 503."""
from __future__ import annotations

import os
import time


def connect():
    """The real client when SEMTWIN_URL and SEMTWIN_KEY are set, otherwise None. The key is never logged."""
    url, key = os.environ.get("SEMTWIN_URL"), os.environ.get("SEMTWIN_KEY")
    if not url or not key:
        return None
    from semtwin import Client, TwinError

    class Patient(Client):
        def request(self, method, path, **kw):
            for attempt in range(8):
                try:
                    return super().request(method, path, **kw)
                except TwinError as e:
                    if not (e.status == 503 or (e.status == 429 and e.retry_after)) or attempt == 7:
                        raise
                    time.sleep(min(e.retry_after or 2.0, 60.0))

    return Patient(url, key, timeout=600.0)

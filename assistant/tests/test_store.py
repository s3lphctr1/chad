import tempfile
import threading
import unittest
from pathlib import Path

from assistant.connectors.store import JsonList


class StoreTest(unittest.TestCase):
    def test_update_no_lost_writes(self):  # the 30 s thread, the 15-min job and Chad's tools all write one file
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "reminders.json"

            def worker():
                for _ in range(40):
                    JsonList(path).update(lambda items: items + [1])

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(len(JsonList(path).load()), 160)

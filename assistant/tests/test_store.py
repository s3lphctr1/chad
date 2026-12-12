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

    def test_second_corrupt_file_keeps_first_backup(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "notes.json"
            for text in ("{first", "{second"):
                path.write_text(text)
                self.assertEqual(JsonList(path).load(), [])
            self.assertEqual(sorted(p.read_text() for p in Path(d).glob("notes.json.bad*")), ["{first", "{second"])

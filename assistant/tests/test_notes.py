import json
import os
import tempfile
import unittest
from pathlib import Path

from assistant.connectors import notes
from assistant.connectors.store import JsonList


def tools(home):
    return {t.name: t for t in notes.tools(home)}


class NotesTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name)
        self.t = tools(self.home)

    def tearDown(self):
        self.dir.cleanup()

    def save(self, text):
        return self.t["note_save"].run({"text": text})["saved"]

    def test_save_and_search(self):
        nid = self.save("My car is on level 3, spot C12")
        found = self.t["note_search"].run({"query": "car level"})["notes"]
        self.assertEqual([(n["id"], n["text"]) for n in found], [(nid, "My car is on level 3, spot C12")])

    def test_search_all_words_newest_first(self):
        self.save("Buy milk")
        b = self.save("Buy bread and MILK")
        c = self.save("milk the moment, buy later")
        self.save("Bread only")
        self.assertEqual([n["id"] for n in self.t["note_search"].run({"query": "buy milk"})["notes"]], [c, b, 1])
        newest = self.t["note_search"].run({"query": ""})["notes"]
        self.assertEqual(len(newest), 4)
        self.assertEqual(newest[0]["text"], "Bread only")

    def test_search_max_10(self):
        for i in range(15):
            self.save(f"note {i}")
        self.assertEqual(len(self.t["note_search"].run({"query": "note"})["notes"]), 10)

    def test_delete_needs_confirmation(self):
        nid = self.save("Gate code 4412")
        d = self.t["note_delete"]
        self.assertTrue(d.needs_confirmation)
        self.assertIn("Gate code 4412", d.preview({"id": nid}))
        self.assertEqual(d.run({"id": nid}), {"deleted": nid})
        self.assertEqual(self.t["note_search"].run({"query": "gate"})["notes"], [])
        self.assertIn("error", d.run({"id": 999}))

    def test_limits(self):
        self.assertIn("error", self.t["note_save"].run({"text": "x" * 2001}))
        self.assertIn("error", self.t["note_save"].run({"text": "   "}))
        JsonList(self.home / "notes.json").save([{"id": i, "text": "n", "created": ""} for i in range(1, 1001)])
        self.assertIn("error", self.t["note_save"].run({"text": "one too many"}))

    def test_delete_id_as_string(self):  # the model sometimes sends "1"
        self.save("milk")
        self.assertIn("milk", self.t["note_delete"].preview({"id": "1"}))
        self.assertEqual(self.t["note_delete"].run({"id": "1"}), {"deleted": 1})

    def test_corrupt_file_kept_and_empty(self):
        (self.home / "notes.json").write_text("{not json")
        self.assertEqual(self.t["note_search"].run({"query": ""})["notes"], [])
        self.assertEqual((self.home / "notes.json.bad").read_text(), "{not json")
        self.save("fresh start")
        self.assertEqual(len(json.loads((self.home / "notes.json").read_text())), 1)

    def test_file_0600(self):
        self.save("secret")
        if os.name != "nt":
            self.assertEqual(os.stat(self.home / "notes.json").st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()

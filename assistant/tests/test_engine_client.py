import os
import sys
import unittest

from assistant.engine_client import ContextFull, Engine

FAKE = [sys.executable, os.path.join(os.path.dirname(__file__), "fake_serve.py")]


class EngineClientTest(unittest.TestCase):
    def setUp(self):
        self.e = Engine(FAKE)

    def tearDown(self):
        self.e.close()

    def test_round_trip(self):
        self.assertEqual(self.e.ctx, 64)
        self.e.append([("hi", False), ("<|im_end|>", True)])
        pos = self.e.run()
        self.assertGreater(pos, 0)
        self.assertEqual(self.e.mark(), pos)
        pieces = []
        text, reason = self.e.generate(8, pieces.append)
        self.assertEqual((text, reason), ("Héllo", "stop"))
        self.assertEqual("".join(pieces), "Héllo")  # the split UTF-8 character arrives whole
        self.assertEqual(self.e.status(), (pos + 3, 64))
        self.assertEqual(self.e.restore(), pos)

    def test_garbage_reply_is_engine_error(self):
        from assistant.engine_client import EngineError
        with self.assertRaises(EngineError):
            self.e._ok("junk")

    def test_context_full_raises(self):
        self.e.append([("x" * 400, False)])
        with self.assertRaises(ContextFull):
            self.e.run()


class CloseTest(unittest.TestCase):
    def test_close_kills_engine_that_does_not_read(self):  # busy engines do not read stdin
        import sys
        import time
        e = Engine([sys.executable, "-c", "import sys,time; print('ready 100', flush=True); time.sleep(60)"])
        t = time.time()
        e.close(timeout=1)
        self.assertLess(time.time() - t, 5)
        self.assertIsNotNone(e.p.poll())

if __name__ == "__main__":
    unittest.main()

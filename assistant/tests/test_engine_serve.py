"""The real engine in --serve mode, on the phone. Runs from the PC through adb when GALAXY_ADB is set
(path to adb.exe), or in Termux when GALAXY points to the folder with the engine and model. Skipped otherwise."""
import os
import unittest

from assistant.engine_client import ContextFull, Engine, EngineError

MODEL = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"


def engine_cmd(*extra):
    if os.environ.get("GALAXY_ADB"):
        d = os.environ.get("GALAXY_PHONE_DIR", "/data/local/tmp/galaxy")
        return [os.environ["GALAXY_ADB"], "shell", "-T", f"cd {d} && ./engine --serve {MODEL} " + " ".join(extra)]
    if os.environ.get("GALAXY"):
        d = os.environ["GALAXY"]
        return [os.path.join(d, "engine"), "--serve", os.path.join(d, MODEL), *extra]
    return None


def phone_path(name):
    """A path on the phone for test files."""
    if os.environ.get("GALAXY_ADB"):
        return os.environ.get("GALAXY_PHONE_DIR", "/data/local/tmp/galaxy") + "/" + name
    return os.path.join(os.environ["GALAXY"], name)


def put_phone_file(name, data):
    if os.environ.get("GALAXY_ADB"):
        import subprocess
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(data)
        subprocess.run([os.environ["GALAXY_ADB"], "push", f.name, phone_path(name)], check=True, capture_output=True)
        os.unlink(f.name)
    else:
        with open(phone_path(name), "wb") as f:
            f.write(data)


SYSTEM = [("<|im_start|>system\n", True), ("You are a helpful assistant. Answer in one short sentence.", False),
          ("<|im_end|>\n", True)]
QUESTION = [("<|im_start|>user\n", True), ("Name a primary color.", False),
            ("<|im_end|>\n<|im_start|>assistant\n<think></think>", True)]
GREEDY = dict(temp=0, top_k=1, top_p=1, presence=0, seed=1)


@unittest.skipUnless(engine_cmd(), "no phone: set GALAXY_ADB or GALAXY")
class EngineStateFileTest(unittest.TestCase):
    def test_save_load_round_trip(self):
        path = phone_path("test.state")
        e = Engine(engine_cmd())
        try:
            e.append(SYSTEM)
            pos = e.run()
            self.assertEqual(int(e._ok(f"save {path}")[0]), pos)
            e.append(QUESTION)
            e.run()
            a, _ = e.generate(6, lambda p: None, **GREEDY)
        finally:
            e.close()
        e = Engine(engine_cmd())
        try:
            self.assertEqual(int(e._ok(f"load {path}")[0]), pos)
            e.append(QUESTION)
            e.run()
            b, _ = e.generate(6, lambda p: None, **GREEDY)
        finally:
            e.close()
        self.assertTrue(a)
        self.assertEqual(a, b)

    def test_load_refuses_other_build(self):  # a rebuilt engine must not trust an old state file
        import subprocess
        path = phone_path("build.state")
        e = Engine(engine_cmd())
        try:
            e.append(SYSTEM)
            e.run()
            e._ok(f"save {path}")
            if os.environ.get("GALAXY_ADB"):  # change one byte of the build id (offset 16, after magic, version, size)
                subprocess.run([os.environ["GALAXY_ADB"], "shell", f"printf X | dd of={path} bs=1 seek=16 conv=notrunc"],
                               check=True, capture_output=True)
            else:
                with open(path, "r+b") as f:
                    f.seek(16)
                    f.write(b"X")
            with self.assertRaises(EngineError) as cm:
                e._ok(f"load {path}")
            self.assertIn("stale", str(cm.exception))
        finally:
            e.close()

    def test_load_refuses_other_model(self):
        import struct
        put_phone_file("stale.state", b"GLXS" + struct.pack("<IQiiii", 1, 1, 248320, 40, 2048, 5))
        put_phone_file("junk.state", b"hello")
        e = Engine(engine_cmd())
        try:
            for name in ("stale.state", "junk.state"):
                with self.assertRaises(EngineError) as cm:
                    e._ok(f"load {phone_path(name)}")
                self.assertIn("stale", str(cm.exception))
            e.append(SYSTEM)
            self.assertGreater(e.run(), 0)  # still usable
        finally:
            e.close()


@unittest.skipUnless(engine_cmd(), "no phone: set GALAXY_ADB or GALAXY")
class EngineServeTest(unittest.TestCase):
    def test_session(self):
        e = Engine(engine_cmd())
        try:
            self.assertEqual(e.ctx, 2048)
            e.append([("<|im_start|>user\n", True), ("What is the capital of France? One word.", False),
                      ("<|im_end|>\n<|im_start|>assistant\n<think></think>", True)])
            pos = e.run()
            self.assertGreater(pos, 10)
            text, reason = e.generate(8, lambda p: None, temp=0, top_k=1, top_p=1, presence=0, seed=1)
            self.assertIn("Paris", text)
            self.assertIn(reason, ("stop", "length"))
            e.append([("<|im_end|>\n", True)])
            m = e.run()
            self.assertEqual(e.mark(), m)
            e.append([("<|im_start|>user\n", True), ("And Spain?", False), ("<|im_end|>\n<|im_start|>assistant\n<think></think>", True)])
            e.run()
            e.generate(4, lambda p: None, temp=0, top_k=1, top_p=1, presence=0, seed=1)
            self.assertEqual(e.restore(), m)
            self.assertEqual(e.status(), (m, 2048))
            with self.assertRaises(EngineError):
                e._ok("bogus")
        finally:
            e.close()

    def test_context_full(self):
        e = Engine(engine_cmd("-c", "64"))
        try:
            e.append([("word " * 100, False)])
            with self.assertRaises(ContextFull):
                e.run()
        finally:
            e.close()


if __name__ == "__main__":
    unittest.main()

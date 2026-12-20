import tempfile
import unittest
from pathlib import Path
from cbms2027.download_cinc import destination, fetch, PREFIX

class Body:
    def __enter__(self): return self
    def __exit__(self, *exc): pass
    def iter_chunks(self, chunk_size): yield b"abc"

class Client:
    def __init__(self): self.calls = 0
    def get_object(self, **kw):
        self.calls += 1
        return {"Body": Body()}

class DownloadTests(unittest.TestCase):
    def test_resume_and_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            key = PREFIX + "training/ptb/g1/X.mat"
            client = Client()
            file = destination(root, key)
            file.parent.mkdir(parents=True)
            file.write_bytes(b"a")  # interrupted previous download
            self.assertEqual(fetch(client, root, key, 3), "downloaded")
            self.assertEqual(file.read_bytes(), b"abc")
            self.assertEqual(fetch(client, root, key, 3), "existing")
            self.assertEqual(client.calls, 1)
            self.assertFalse(file.with_name(file.name + ".s3part").exists())

    def test_key_guard(self):
        for key in ["foreign/path", PREFIX + "../escape"]:
            with self.assertRaises(ValueError):
                destination(Path("/tmp"), key)

if __name__ == "__main__":
    unittest.main()

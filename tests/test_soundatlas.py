import csv, http.client, io, json, threading, unittest, wave
from http.server import HTTPServer
import numpy as np
from soundatlas.audio import ROOT, RATE, decode, features, logmel, compact
from soundatlas.infer import analyze, resources, scores
from soundatlas.server import Handler
from scripts.fetch import verify_grouping, git_blob


def wav(a, rate=16000, width=2, ch=1):
    bio = io.BytesIO()
    with wave.open(bio, "wb") as t:
        t.setnchannels(ch)
        t.setsampwidth(width)
        t.setframerate(rate)
        t.writeframes(a)
    return bio.getvalue()


class AudioTests(unittest.TestCase):
    def test_invalid_header(self):
        with self.assertRaises(ValueError):
            decode(b"no file")

    def test_silence(self):
        with self.assertRaisesRegex(ValueError, "silent"):
            decode(wav(bytes(32000)))

    def test_truncation(self):
        with self.assertRaisesRegex(ValueError, "Truncated"):
            decode(wav(bytes(32000))[:-8000])

    def test_length_bounds(self):
        with self.assertRaisesRegex(ValueError, "ten seconds"):
            decode(wav(bytes(2 * 16000 * 11)))

    def test_stereo_and_padding(self):
        v = np.arange(2000, dtype="<i2")
        a, d = decode(wav(np.repeat(v, 2).tobytes(), 8000, ch=2))
        self.assertEqual(a.shape, (5 * RATE,))
        self.assertEqual(d, 0.25)
        self.assertTrue(np.all(a[4000:] == 0))

    def test_24_bit(self):
        a, d = decode(wav(bytes([0, 0, 128]) * 1000, 8000, width=3))
        self.assertLess(a[10], -0.8)
        self.assertEqual(d, 0.125)

    def test_crop(self):
        n = 6 * RATE
        a = np.tile(np.array([2000, -2000], dtype="<i2"), n // 2)
        b = a.copy()
        b[5 * RATE :] = 100
        np.testing.assert_array_equal(
            decode(wav(a.tobytes()))[0], decode(wav(b.tobytes()))[0]
        )

    def test_real_example_export(self):
        m = json.loads((ROOT / "reports/metrics.json").read_text())
        r = analyze((ROOT / "assets/example.wav").read_bytes())
        self.assertEqual(len(r["ranked"]), 3)
        self.assertEqual(r["ranked"][0]["label"], m["example"]["predicted"])
        np.testing.assert_allclose(
            [k["score"] for k in r["ranked"]],
            [k[1] for k in m["example"]["top3"]],
            atol=1.5e-5,
        )
        self.assertEqual(np.asarray(r["pixels"]).shape, (48, 155))

    def test_features(self):
        a, _ = decode((ROOT / "assets/example.wav").read_bytes())
        p, _ = resources()
        d = logmel(a, p["mel"])
        self.assertEqual(features(d).shape, (80,))
        self.assertEqual(compact(d).shape, (48, 155))
        self.assertAlmostEqual(scores(d, p).sum(), 1, places=5)

    def test_folds_and_results(self):
        with (ROOT / "reports/out_of_fold.csv").open() as f:
            rows = list(csv.DictReader(f))
        verify_grouping([{"fold": r["fold"], "src_file": r["source"]} for r in rows])
        self.assertEqual(len({r["filename"] for r in rows}), 400)
        m = json.loads((ROOT / "reports/metrics.json").read_text())
        for kind in ("mfcc", "cnn"):
            conf = np.asarray(m[kind]["confusion_matrix"])
            self.assertEqual(conf.sum(), 400)
            np.testing.assert_array_equal(conf.sum(1), [40] * 10)
            self.assertAlmostEqual(
                np.mean([r["truth"] == r[kind] for r in rows]), m[kind]["accuracy"]
            )

    def test_source_relative_leakage_rejected(self):
        rows = [{"fold": "1", "src_file": "X"}, {"fold": "2", "src_file": "X"}]
        with self.assertRaisesRegex(ValueError, "spans folds"):
            verify_grouping(rows)

    def test_blob_hash(self):
        self.assertEqual(git_blob(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join()

    def call(self, path, method="GET", body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=4)
        try:
            c.request(method, path, body, headers or {})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def test_entry_point(self):
        self.assertIn(b"Mel spectrogram", self.call("/")[1])
        self.assertEqual(self.call("/health")[0], 200)

    def test_nonlocal_host(self):
        self.assertEqual(
            self.call("/api/example", headers={"Host": "external.invalid"})[0], 403
        )

    def test_upload(self):
        b = (ROOT / "assets/example.wav").read_bytes()
        code, resp = self.call("/api/analyze", "POST", b, {"Content-Type": "audio/wav"})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(resp), json.loads(self.call("/api/example")[1]))

    def test_failed_upload(self):
        self.assertEqual(
            self.call("/api/analyze", "POST", b"abc", {"Content-Type": "audio/wav"})[0],
            422,
        )
        self.assertEqual(self.call("/api/analyze", "POST", b"abc")[0], 415)

    def test_denied_cross_origin_and_unknown(self):
        self.assertEqual(
            self.call(
                "/api/analyze",
                "POST",
                b"abc",
                {"Content-Type": "audio/wav", "Origin": "https://bad.example"},
            )[0],
            403,
        )
        self.assertEqual(self.call("/.cache/esc10.csv")[0], 404)


if __name__ == "__main__":
    unittest.main()

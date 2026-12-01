"""Phone QR code: address, PNG output, and when to show it."""

import unittest

from src.phone import is_local_viewer, network_url, qr_png


class PhoneTests(unittest.TestCase):
    def test_qr_png(self):
        self.assertTrue(qr_png("http://192.168.1.20:8501").startswith(b"\x89PNG"))

    def test_network_url_shape(self):
        url = network_url(8501)
        if url is not None:
            self.assertRegex(url, r"^http://\d+\.\d+\.\d+\.\d+:8501$")

    def test_hidden_on_phones_and_remote_views(self):
        self.assertTrue(is_local_viewer("localhost:8501", "Mozilla/5.0 (Macintosh)"))
        self.assertFalse(is_local_viewer("localhost:8501", "Mozilla/5.0 (iPhone; Mobile)"))
        self.assertFalse(is_local_viewer("192.168.1.20:8501", "Mozilla/5.0 (Macintosh)"))


if __name__ == "__main__":
    unittest.main()

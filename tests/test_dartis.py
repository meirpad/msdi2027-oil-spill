import unittest

from src.prepare_dartis_lookalike import parse_no_oil_images


class DartisTest(unittest.TestCase):
    def test_parse_no_oil_uses_only_nw_and_nc(self):
        text = "\n".join(
            [
                "/* DATA DESCRIPTION:",
                "Image set (subset; oc : oil/coast; ow : oil/water; nc : no_oil/coast; nw : no_oil/water)\tIMAGE (jpg_file)\t...",
                "ow\tow-0001.jpg\tow-0001.xml",
                "nw\tnw-0001-00-000001.jpg\t",
                "nc\tnc-0001-00-000001.jpg\t",
                "oc\toc-0001.jpg\toc-0001.xml",
                "nw\tnw-0001-00-000001.jpg\t",
            ]
        )
        self.assertEqual(
            parse_no_oil_images(text),
            ["nc-0001-00-000001.jpg", "nw-0001-00-000001.jpg"],
        )


if __name__ == "__main__":
    unittest.main()

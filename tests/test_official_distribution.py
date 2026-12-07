"""Portable package checks: no external archives, predictions or decisions."""

import unittest

from gsdeploy.official import registry


class OfficialDistributionTests(unittest.TestCase):
    def test_current_pointers_match_package_manifest(self):
        manifest = registry.manifest()
        self.assertEqual(manifest["stage_I"]["algorithm"], "GS-KGS")
        self.assertEqual(manifest["stage_II"]["implementation"], "Path10-FastView")

    def test_all_bundled_sealed_files_are_present_and_unchanged(self):
        manifest = registry.manifest()
        # External scientific dependencies are checked by full verify in the
        # original environment; every bundled binding must work in a checkout.
        for name, expected in manifest["bindings"].items():
            if not name.startswith("gsdeploy/"):
                continue
            with self.subTest(path=name):
                path = registry.ROOT / name
                self.assertTrue(path.is_file(), "Missing distribution file: " + name)
                self.assertEqual(registry.sha(path), expected)

    def test_relocated_scientific_asts_match_original_snapshots(self):
        self.assertEqual(registry.audit_sources(), 37)


if __name__ == "__main__":
    unittest.main()

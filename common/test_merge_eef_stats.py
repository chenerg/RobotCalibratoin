import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .merge_eef_stats import CONTRACT, merge
else:
    from merge_eef_stats import CONTRACT, merge


class MergeEEFTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def stats(self, root, blocks, value, active, block=32):
        mask = [i in active for i in range(55)]
        totals = dict(episodes=1, frames=blocks + block, blocks=blocks,
                      available_blocks=blocks, skipped_invalid_blocks=0)
        data = {"provenance": dict(
            **CONTRACT, **totals, geometry={"actions_per_block": block}, method="exact",
            episode_window_index=None, roots=[dict(root=root, **totals)],
            sources=[dict(source=root, blocks=blocks, state_mask=mask, action_mask=mask)],
        )}
        for name, n in (("state", blocks), ("action", blocks * block)):
            values = [value if valid else 0 for valid in mask]
            data[name] = dict(count=[n], valid=mask, valid_counts=[n * valid for valid in mask],
                              mean=values, std=[0] * 55, min=values, max=values, q01=values, q99=values)
        path = self.directory / f"{root}.json"
        path.write_text(json.dumps(data))
        return path

    def test_weighted_moments_and_masks(self):
        a = self.stats("a", 1, 0, range(30))
        b = self.stats("b", 3, 1, [0, 14, 28, 30])
        result = merge([a, b])
        for name, steps in (("state", 1), ("action", 32)):
            part = result[name]
            self.assertEqual(part["valid"], [14 <= i < 30 for i in range(55)])
            self.assertEqual(part["valid_counts"][28:30], [4 * steps, steps])
            self.assertEqual(part["mean"][14], 0.75)
            self.assertAlmostEqual(part["std"][28], (3 / 16) ** 0.5)
            self.assertEqual(part["low"][17:21], [-1] * 4)
            self.assertEqual((part["q01"][28], part["q99"][28]), (0, 1))
            for key, vector in part.items():
                if key != "count":
                    self.assertFalse(any(vector[:14] + vector[30:]))
            for source in result["provenance"]["sources"]:
                mask = source[name + "_mask"]
                self.assertFalse(any(mask[:14] + mask[30:]))
        merged = self.directory / "merged.json"
        merged.write_text(json.dumps(result))
        self.assertEqual(merge([merged])["action"], result["action"])
        with self.assertRaisesRegex(ValueError, "Duplicate root"):
            merge([merged, b])

    def test_reject_incompatible_or_empty(self):
        a = self.stats("a", 1, 0, [14])
        b = self.stats("b", 1, 0, [14], block=16)
        with self.assertRaisesRegex(ValueError, "Incompatible geometry"):
            merge([a, b])
        with self.assertRaisesRegex(ValueError, "No valid EEF"):
            merge([self.stats("joints", 1, 1, range(14))])


if __name__ == "__main__":
    unittest.main()

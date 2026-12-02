import unittest
from cache_policy import retention_plan
from experiment import camera_yaw


class ControlTests(unittest.TestCase):
    def test_reversal_is_yaw_without_net_command(self):
        y = camera_yaw("return", 15)
        self.assertEqual(y, [0] + [-.1]*28 + [.1]*28)
        self.assertAlmostEqual(sum(y), 0)

    def test_fifo_and_anchor_keep_the_expected_blocks(self):
        y = camera_yaw("return", 15)
        self.assertEqual(retention_plan(y,15,"recent")[-1]["kept"], [3,4])
        self.assertEqual(retention_plan(y,15,"anchor")[-1]["kept"], [0,4])

    def test_future_commands_do_not_change_past_decisions(self):
        original = camera_yaw("return", 30)
        changed = original[:45] + [-x for x in original[45:]]
        for policy in ("action", "learned"):
            a = retention_plan(original,30,policy,[-1,-1])
            b = retention_plan(changed,30,policy,[-1,-1])
            self.assertEqual(a[:4],b[:4])
            for old,new in zip(a,a[1:]):
                self.assertLessEqual(len(new["kept"]),2)
                self.assertIn(new["kept"][0],old["kept"])
                self.assertEqual(new["kept"][-1],new["block"])


if __name__ == "__main__":
    unittest.main()

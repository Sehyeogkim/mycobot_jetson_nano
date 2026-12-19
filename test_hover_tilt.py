"""Offline plan checks for the observed wrist pose. No serial or HTTP calls."""
import unittest
from unittest.mock import Mock, patch

import hover_server as server


START = [15.2, -39.28, -22.67, -31.37, -0.61, 14.76]
POSE = [235.7, -2.1, 220.1, 176.92, -1.44, -89.5]
TARGET = [15.2, -39.28, -22.67, -26.0, -0.61, 14.76]


def fake_fk(joints):
    delta = joints[3] - START[3]
    x, y, z, rx, ry, rz = POSE
    return [x + 0.7 * delta, y + 0.18 * delta, z + 1.3 * delta,
            (rx + delta + 180) % 360 - 180, ry, rz]


class TiltPlanTests(unittest.TestCase):
    def setUp(self):
        self.arm = Mock()
        self.arm.get_angles.return_value = START.copy()
        self.arm.get_coords.return_value = POSE.copy()
        self.arm.get_gripper_value.return_value = 94
        self.arm.is_moving.return_value = 0
        self.arm.get_error_information.return_value = 0
        self.arm.get_reference_frame.return_value = 0
        self.arm.get_end_type.return_value = 0
        self.arm.angles_to_coords.side_effect = fake_fk
        for context in (patch.multiple(server, arm=self.arm, pending=None, create=True),
                        patch.object(server.base, 'arm', self.arm, create=True)):
            context.start()
            self.addCleanup(context.stop)

    def tearDown(self):
        self.arm.send_angles.assert_not_called()
        self.arm.send_coords.assert_not_called()
        self.arm.stop.assert_not_called()

    def reject(self, target):
        with self.assertRaises(ValueError):
            server.plan({'tilt_joints': target.copy()})
        self.assertIsNone(server.pending)

    def test_small_rising_tilt_crosses_roll_wrap(self):
        plan = server.plan({'tilt_joints': TARGET.copy()})
        self.assertEqual(plan['joints'], TARGET)
        for actual, expected in zip(plan['target'], fake_fk(TARGET)):
            self.assertAlmostEqual(actual, expected, places=3)
        self.assertLess(plan['target'][3], -170)
        self.assertGreater(plan['target'][2], POSE[2])

    def test_invalid_joint_changes(self):
        for joint, value in [(3, START[3] + 15), (3, START[3] - 1),
                             (2, START[2] + 5)]:
            with self.subTest(joint=joint + 1, value=value):
                target = TARGET.copy()
                target[joint] = value
                self.reject(target)

    def test_descending_path_inside_height_bounds(self):
        def descending(joints):
            pose = fake_fk(joints)
            pose[2] = POSE[2] - (joints[3] - START[3])
            return pose

        self.arm.angles_to_coords.side_effect = descending
        self.reject(TARGET)

    def test_radius_exceeded_only_between_safe_endpoints(self):
        def outside(joints):
            pose = fake_fk(joints)
            if START[3] < joints[3] < TARGET[3]:
                pose[0] = 251
            return pose

        self.arm.angles_to_coords.side_effect = outside
        self.reject(TARGET)


if __name__ == '__main__':
    unittest.main()

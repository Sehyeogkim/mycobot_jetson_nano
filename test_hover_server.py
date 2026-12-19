"""Offline checks of /step using in-memory HTTP streams and a fake arm."""
import io
import json
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import hover_server as server


PAIR = '20000101-000000-000001'
BEFORE = dict(angles=[20, -23, -51, -19, 0, 20],
              coords=[217, 13, 218, -180, 0, -90],
              gripper=94, moving=0, error=0)
AFTER = dict(BEFORE, angles=[19, -31, -40, -19, 0, 19],
             coords=[231, 12, 220, -180, 0, -90])


class HoverLogTests(unittest.TestCase):
    def post_step(self, samples, status):
        arm = Mock()
        arm.get_reference_frame.return_value = arm.get_end_type.return_value = 0
        arm.send_angles.return_value = 1
        for method, key in [('get_angles', 'angles'), ('get_coords', 'coords'),
                            ('get_gripper_value', 'gripper'), ('is_moving', 'moving'),
                            ('get_error_information', 'error')]:
            getattr(arm, method).side_effect = [s[key] for s in [BEFORE] + samples]

        preview = dict(before=BEFORE, joints=AFTER['angles'], target=AFTER['coords'],
                       ticket='test', created=time.monotonic())
        body = json.dumps(dict(ticket='test', pair=PAIR)).encode()
        handler = server.Handler.__new__(server.Handler)
        handler.path = '/step'
        handler.headers = {'Content-Length': str(len(body))}
        handler.rfile, handler.wfile = io.BytesIO(body), io.BytesIO()
        handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
        with patch.multiple(server, create=True, arm=arm, enabled=True, seen=set(),
                            pending=preview), patch.object(server.base, 'arm', arm, create=True), \
                patch.object(server.time, 'sleep'), redirect_stdout(io.StringIO()) as log:
            handler.do_POST()
            self.assertIsNone(server.pending)
            self.assertIn(PAIR, server.seen)

        handler.send_response.assert_called_once_with(status)
        arm.send_angles.assert_called_once()
        response = json.loads(handler.wfile.getvalue())
        entry = json.loads(log.getvalue().splitlines()[-1])
        self.assertEqual(entry['path'], '/step')
        self.assertEqual(entry['data'], response)
        self.assertEqual(response['pair'], PAIR)
        self.assertEqual(response['target'], AFTER['coords'])
        return response, arm

    def test_motion_fault_stops_and_records_the_triggering_sample(self):
        for changes, conditions in [
            (dict(moving=-1), ['moving']),
            (dict(error=32), ['error']),
            (dict(gripper=88), ['gripper']),
            (dict(gripper=101), ['gripper']),
            (dict(gripper=None), ['gripper']),
            (dict(moving=None, error=7, gripper=0), ['moving', 'error', 'gripper']),
        ]:
            with self.subTest(changes=changes):
                fault = dict(AFTER, **changes)
                response, arm = self.post_step([dict(BEFORE, moving=1), fault], 422)
                arm.stop.assert_called_once_with()
                self.assertEqual(response['refused'], 'motion fault')
                self.assertEqual(response['conditions'], conditions)
                self.assertEqual(response['state'], fault)

    def test_valid_movement_and_gripper_limits(self):
        samples = [dict(BEFORE, moving=1, gripper=89)] + [dict(AFTER, gripper=100)] * 4
        response, arm = self.post_step(samples, 200)
        arm.stop.assert_not_called()
        self.assertEqual(response['after'], samples[-1])
        self.assertNotIn('refused', response)


if __name__ == '__main__':
    unittest.main()

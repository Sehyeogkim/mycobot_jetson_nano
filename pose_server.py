"""Jetson pose test server. Run through SSH, bound only to Jetson loopback.

Dry-run by default. One reviewed shoulder or Cartesian test per invocation.
All units are mm and degrees. The caller must inspect the referenced pair.
"""
import argparse
import json
import math
import re
import time
from http.server import HTTPServer, BaseHTTPRequestHandler


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def six(values):
    check(isinstance(values, list) and len(values) == 6 and
          all(math.isfinite(x) for x in values), 'invalid pose')
    return values


def state():
    return dict(angles=six(arm.get_angles()), coords=six(arm.get_coords()),
                gripper=arm.get_gripper_value(), moving=arm.is_moving(),
                error=arm.get_error_information())


def shoulder_plan():
    s = state()
    check(s['moving'] == 0 and s['error'] == 0 and 90 <= s['gripper'] <= 100,
          'arm busy, error or gripper changed')
    check(max(abs(x-y) for x,y in zip(s['angles'],[6.5,0,-0.26,2.46,-6.85,3.42])) < 1,
          'not at observed initial pose')
    check(max(abs(x-y) for x,y in zip(s['coords'],[50.3,-63.5,422.5,-87.8,3.7,-90.2])) < 2,
          'unexpected initial coordinates')
    joints = s['angles'][:]
    joints[1] = -7.5
    target = six(arm.angles_to_coords(joints))
    return dict(before=s, target=target, joints=joints)


def xyz_plan():
    s = state()
    check(s['moving'] == 0 and s['error'] == 0 and 90 <= s['gripper'] <= 100,
          'arm busy, fault or gripper changed')
    check(arm.get_reference_frame() == 0 and arm.get_end_type() == 0,
          'requires base frame and flange')
    start = s['angles']
    check(max(abs(a-b) for a,b in zip(start,[6.5,-7.38,-0.26,2.46,-5.88,3.42])) < 1,
          'unexpected starting angles')
    check(max(abs(a-b) for a,b in zip(s['coords'],[86.1,-58.7,414.7,-95.16,2.88,-89.66])) < 2,
          'unexpected starting pose')
    target = [106.0,-56.4,407.0,-100.5,2.3,-89.9]
    joints = six(arm.solve_inv_kinematics(target, start))
    check(max(abs(a-b) for a,b in zip(start,joints)) < 8, 'large IK change')
    # Check the expected joint-interpolated arc before issuing a Cartesian command.
    for fraction in (0.25,0.5,0.75,1.0):
        pose = six(arm.angles_to_coords([a+(b-a)*fraction for a,b in zip(start,joints)]))
        x,y,z = pose[:3]
        check(100 <= math.hypot(x,y) <= 130 and 400 <= z <= 420 and
              82 <= x <= 110 and -63 <= y <= -52, 'outside test region')
    check(max(abs(a-b) for a,b in zip(pose,target)) < 1, 'IK mismatch')
    check(arm.get_error_information() == 0 and arm.is_moving() == 0, 'arm unavailable')
    return dict(before=s, target=target, joints=joints)


def plan():
    return xyz_plan() if xyz else shoulder_plan()


def execute(pair):
    global consumed
    check(enabled and not consumed, 'dry run or already executed')
    check(re.fullmatch(r'\d{8}-\d{6}-\d{6}', pair), 'missing reviewed camera pair')
    result = plan()
    x,y,z = result['target'][:3]
    check(100 <= math.hypot(x,y) <= 130 and 400 <= z <= 420 and
          75 <= x <= (110 if xyz else 98) and -72 <= y <= -51, 'prediction outside test region')
    consumed = True
    result['reviewed_pair'] = pair
    try:
        if xyz:
            # Near extension use joint interpolation, not straight-line IK.
            result['ack'] = arm.send_coords(result['target'], 15, 0)
        else:
            result['ack'] = arm.send_angle(2, result['joints'][1], 15)
        time.sleep(0.22)
        deadline = time.monotonic() + 5
        stable = 0
        while time.monotonic() < deadline:
            s = state()
            check(s['moving'] in (0,1) and s['error'] == 0, 'motion or link fault')
            if xyz:
                check(all(min(a,b)-3 < v < max(a,b)+3 for a,b,v in
                          zip(result['before']['angles'],result['joints'],s['angles'])),
                      'unexpected joint change')
                check(398 <= s['coords'][2] <= 420, 'unexpected flange height')
                ok = max(abs(v-t) for v,t in zip(s['coords'][:3],result['target'][:3])) < 6
            else:
                check(-10 < s['angles'][1] < 2 and
                      all(abs(s['angles'][i]-result['joints'][i]) < 2 for i in [0,2,3,4,5]),
                      'unexpected joint change')
                ok = abs(s['angles'][1]+7.5) < 2
            stable = stable+1 if s['moving'] == 0 and ok else 0
            if stable >= 3:
                result['after'] = s
                return result
            time.sleep(0.12)
        raise ValueError('did not settle')
    except BaseException:
        arm.stop()
        raise


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.handle_api('GET')

    def do_POST(self):
        self.handle_api('POST')

    def handle_api(self, method):
        status = 200
        try:
            if (method, self.path) == ('GET','/state'):
                data = state()
            elif (method, self.path) == ('GET','/plan'):
                data = plan()
            elif (method, self.path) == ('POST','/step'):
                data = execute(self.headers.get('X-Reviewed-Pair', ''))
            else:
                raise ValueError('unknown request')
        except Exception as exc:
            data = {'refused':str(exc)}
            status = 422
        body = json.dumps(data).encode()
        print(time.time(), method, self.path, data, flush=True)
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    from pymycobot import MyCobot280
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-one-step', action='store_true')
    parser.add_argument('--xyz', action='store_true')
    args = parser.parse_args()
    enabled, xyz = args.allow_one_step, args.xyz
    consumed = False
    with HTTPServer(('127.0.0.1',8801), Handler) as server:
        arm = MyCobot280('/dev/ttyTHS1',1000000)
        server.serve_forever()

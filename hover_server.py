"""Single reviewed hover step at a time on Jetson loopback. No grasp endpoint."""
import argparse
import json
import math
import re
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pose_server as base
from pose_server import check, six, state

# Camera pair 20261219-142637-302605. Only interpolate toward a high observation pose.
HOME_TEST = [6.5, -9.05, -5.71, 2.46, -5.71, 3.6]
OBSERVE = [185, 5, 235, -180, 0, -90]
pending = None
seen = set()


def delta(a, b):
    return max(abs(x-y) for x, y in zip(a,b))


class MotionFault(ValueError):
    def __init__(self, conditions, sample, pair, target):
        super().__init__('motion fault')
        self.details = dict(conditions=conditions, state=sample, pair=pair,
                            target=target, sampled_at=time.time())


def failed_conditions(s):
    failures = []
    if s['moving'] not in (0, 1):
        failures.append('moving')
    if s['error'] != 0:
        failures.append('error')
    grip = s['gripper']
    if not isinstance(grip, (int, float)) or not 89 <= grip <= 100:
        failures.append('gripper')
    return failures


def valid(s):
    check(s['moving'] == 0 and not failed_conditions(s),
          'not stationary, open and healthy')
    check(arm.get_reference_frame() == 0 and arm.get_end_type() == 0, 'frame changed')


def envelope(p):
    x,y,z = p[:3]
    check(100 <= math.hypot(x,y) <= 250 and -85 <= y <= 55 and x > 100 and
          202 <= z <= 418, 'outside high hover envelope')


def tilt_preview(start, joint):
    # Reviewed high approach from pair 20261219-145015-992484.
    # J4 tilts forward. Allow small corrections for measured joint offsets.
    limits = [(7, 19), (-40, -32), (-26, -18), (-33, 11), (-3, 3), (10, 20)]
    for q in (start, joint):
        check(all(lo <= v <= hi for v, (lo,hi) in zip(q, limits)), 'outside tilt corridor')
    changes = [b-a for a,b in zip(start,joint)]
    check(0 <= changes[3] <= 6 and
          all(abs(d) <= bound for d,bound in zip(changes,[3,3,2,6,2,2])),
          'invalid tilt increment')


def plan(data):
    global pending
    pending = None
    s = state()
    valid(s)
    start = s['angles']
    envelope(s['coords'])
    tilt = 'tilt_joints' in data
    if tilt:
        check(len(data)==1, 'ambiguous tilt request')
        joint = six(data['tilt_joints'])
        tilt_preview(start, joint)
    elif 'stage' in data:
        stage = data['stage']
        check(type(stage) is int and 1 <= stage <= 5, 'bad stage')
        end = six(arm.solve_inv_kinematics(OBSERVE,HOME_TEST))
        check(delta(end,[22,-3,-72,-15,0,22]) < 12, 'unexpected IK branch')
        def waypoint(i):
            return [round(a+(b-a)*i/5,2) for a,b in zip(HOME_TEST,end)]
        check(delta(start,waypoint(stage-1)) < 3, 'not at previous waypoint')
        joint = waypoint(stage)
    else:
        goal = six(data['pose'])
        check(140 <= goal[0] <= 235 and abs(goal[1]) <= 45 and 215 <= goal[2] <= 245
              and goal[3:]==[-180,0,-90], 'outside observation region')
        check(math.dist(s['coords'][:3],goal[:3]) <= 32, 'correction too far')
        joint = six(arm.solve_inv_kinematics(goal,start))
    check(delta(joint,start) <= 16, 'excessive joint step')
    check(all(a<=q<=b for q,(a,b) in zip(joint,[(0,45),(-40,35),(-115,0),(-55,20),(-15,15),(-10,55)])),
          'joint outside corridor')
    path = []
    for f in [0.0,0.25,0.5,0.75,1.0]:
        p = six(arm.angles_to_coords([a+(b-a)*f for a,b in zip(start,joint)]))
        envelope(p)
        path.append(p)
    check(delta(path[0],s['coords']) < 2, 'FK mismatch')
    if tilt:
        for point in path:
            check(225 <= point[0] and abs(point[1]) <= 30 and
                  215 <= point[2] <= 298 and math.hypot(*point[:2]) <= 248,
                  'outside tilt workspace')
            check(point[2] >= path[0][2] - 0.2, 'tilt would descend')
        check(math.dist(path[0][:3],path[-1][:3]) <= 19, 'tilt too far')
    elif 'stage' not in data or stage == 5:
        goal = OBSERVE if 'stage' in data else goal
        check(delta(goal[:3],path[-1][:3]) < 1 and
              all(abs((a-b+180)%360-180)<1 for a,b in zip(goal[3:],path[-1][3:])), 'IK mismatch')
    check(arm.get_error_information()==0, 'planning fault')
    pending = dict(before=s, joints=joint, target=path[-1], mid=path[2],
                   ticket=secrets.token_hex(8), created=time.monotonic())
    if tilt:
        pending['tilt'] = True
    return pending


def step(data):
    global pending
    p,pending = pending,None
    check(enabled and p and p['ticket']==data.get('ticket') and time.monotonic()-p['created']<60,
          'preview missing, dry run or expired')
    pair=data['pair']
    check(re.fullmatch(r'\d{8}-\d{6}-\d{6}',pair) and pair not in seen, 'invalid pair')
    seen.add(pair)
    s=state()
    valid(s)
    check(delta(s['angles'],p['before']['angles']) < 0.8 and
          delta(s['coords'],p['before']['coords']) < 2, 'start changed')
    p['pair']=pair
    try:
        p['ack']=arm.send_angles(p['joints'],10 if p.get('tilt') else 15)
        deadline=time.monotonic()+7
        time.sleep(.25)
        stable=0
        prev=s['angles']
        while time.monotonic()<deadline:
            s=state()
            failures = failed_conditions(s)
            if failures:
                raise MotionFault(failures, s, pair, p['target'])
            envelope(s['coords'])
            if p.get('tilt'):
                check(s['coords'][2] >= p['before']['coords'][2]-4 and
                      abs(s['coords'][1]) <= 34, 'unexpected tilt path')
            check(all(min(a,b)-3 <= v <= max(a,b)+3 for a,b,v in
                      zip(p['before']['angles'],p['joints'],s['angles'])), 'unexpected motion')
            ok=(s['moving']==0 and delta(s['angles'],p['joints'])<3
                and delta(prev,s['angles'])<.3)
            stable=stable+1 if ok else 0
            if stable>=3:
                return dict(pair=pair, target=p['target'], after=s)
            prev=s['angles']
            time.sleep(.1)
        raise ValueError('not settled')
    except BaseException as exc:
        try:
            arm.stop()
        except Exception as stop_error:
            if not isinstance(exc, MotionFault):
                raise
            exc.details['stop_error'] = repr(stop_error)
        raise


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.respond(lambda: state() if self.path=='/state' else {})
    def do_POST(self):
        def request():
            n=int(self.headers['Content-Length'])
            check(0<n<512,'invalid body')
            return {'/plan':plan, '/step':step}[self.path](json.loads(self.rfile.read(n)))
        self.respond(request)
    def respond(self,fn):
        try:
            data=fn()
            status=200
        except Exception as exc:
            status=422
            data={'refused':str(exc)}
            if isinstance(exc, MotionFault):
                data.update(exc.details)
        print(json.dumps(dict(t=time.time(),path=self.path,data=data), default=repr),flush=True)
        body=json.dumps(data, default=repr).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__=='__main__':
    from pymycobot import MyCobot280
    parser=argparse.ArgumentParser()
    parser.add_argument('--enable-reviewed-steps',action='store_true')
    enabled=parser.parse_args().enable_reviewed_steps
    with HTTPServer(('127.0.0.1',8801),Handler) as server:
        arm=base.arm=MyCobot280('/dev/ttyTHS1',1000000)
        server.serve_forever()

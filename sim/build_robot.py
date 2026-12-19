"""URDF (mycobot_ros noetic, mycobot_280_jn_adaptive_gripper_parallel) -> sim/robot.xml (MJCF).

- mesh paths -> assets/*.stl (see convert_meshes.py)
- gripper linkage joints become fixed (open pose); the 6 arm joints stay revolute
- adds a 'flange' site (pymycobot get_coords reference) and a 'tcp' site between the fingertips
"""
import pathlib, re, mujoco

here = pathlib.Path(__file__).parent
urdf = (here / "mycobot_280_jn_adaptive_gripper.urdf").read_text()
urdf = urdf.replace('<?xml version="1.1"?>', '<?xml version="1.0"?>')
urdf = re.sub(r'package://mycobot_description/urdf/mycobot_280_jn/(\w+)\.dae', r'\1.stl', urdf)
# freeze the gripper linkage (it is a closed chain with <mimic>, which MJCF import ignores)
urdf = re.sub(r'(<joint name="(gripper_controller|gripper_\w+)" type=")revolute', r'\1fixed', urdf)
urdf = urdf.replace("<robot ", "<robot ", 1).replace(
    '<xacro:property name="width" value=".2" />',
    '<mujoco><compiler meshdir="assets" balanceinertia="true" discardvisual="false" fusestatic="false"/></mujoco>')
tmp = here / "_tmp.urdf"; tmp.write_text(urdf)
m = mujoco.MjModel.from_xml_path(str(tmp)); tmp.unlink()
mujoco.mj_saveLastXML(str(here / "robot_raw.xml"), m)
print("bodies:", [m.body(i).name for i in range(m.nbody)])
print("joints:", [m.joint(i).name for i in range(m.njnt)])

'''
convert urdf to mjcf
'''

from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import mujoco


REPO_ROOT = Path(__file__).resolve().parent.parent
URDF_PKG = REPO_ROOT / "urdf"
XACRO_PATH = URDF_PKG / "urdf" / "arm6dof.urdf.xacro"
OUT_XML = Path(__file__).resolve().parent / "assets" / "arm.xml"

ARM_ACTUATORS = [
    ("joint1", (-3.14, 3.14), 250.0, 25.0, 80.0),
    ("joint2", (-1.00, 1.25), 280.0, 28.0, 90.0),
    ("joint3", (-3.00, 0.35), 250.0, 25.0, 80.0),
    ("joint4", (-3.14, 3.14), 180.0, 18.0, 50.0),
    ("joint5", (-1.80, 1.80), 180.0, 18.0, 50.0),
]

GRIPPER_ACTUATORS = [
    ("gripper_joint_left", (0.0, 0.025), 25.0, 5.0, 4.0),
    ("gripper_joint_right", (0.0, 0.025), 25.0, 5.0, 4.0),
]


def prepare_urdf() -> tuple[str, Path]:
    urdf_raw = subprocess.check_output(["xacro", str(XACRO_PATH)], text=True)
    root = ET.fromstring(urdf_raw)

    for tag in ("gazebo", "ros2_control", "transmission"):
        for elem in list(root.findall(tag)):
            root.remove(elem)

    mesh_dir = URDF_PKG / "meshes"
    for mesh in root.iter("mesh"):
        fname = mesh.attrib.get("filename", "")
        if fname.startswith("package://arm6dof_description/"):
            rel = fname.replace("package://arm6dof_description/", "")
            resolved = (URDF_PKG / rel).resolve()
            mesh.attrib["filename"] = str(resolved)
            mesh_dir = resolved.parent
        elif fname.startswith("file://"):
            resolved = Path(fname.replace("file://", "")).resolve()
            mesh.attrib["filename"] = str(resolved)
            mesh_dir = resolved.parent

    mujoco_tag = ET.Element("mujoco")
    ET.SubElement(
        mujoco_tag,
        "compiler",
        {
            "meshdir": str(mesh_dir),
            "balanceinertia": "true",
            "discardvisual": "false",
            "fusestatic": "false",
            "strippath": "true",
        },
    )
    root.insert(0, mujoco_tag)
    return ET.tostring(root, encoding="unicode"), mesh_dir


def add_core_elements(xml_path: Path, mesh_dir: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    root.attrib["model"] = "arm6dof"

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.attrib["meshdir"] = str(mesh_dir)
    compiler.attrib["angle"] = "radian"

    opt = root.find("option")
    if opt is not None:
        root.remove(opt)
    opt = ET.Element(
        "option",
        {
            "integrator": "implicitfast",
            "timestep": "0.002",
            "cone": "pyramidal",
            "impratio": "5",
            "noslip_iterations": "2",
        },
    )
    root.insert(1, opt)

    default = root.find("default")
    if default is None:
        default = ET.Element("default")
        root.insert(2, default)
    ET.SubElement(default, "joint", {"damping": "1.2", "armature": "0.05"})

    for joint in root.iter("joint"):
        if "gripper_joint" in joint.attrib.get("name", ""):
            joint.attrib["armature"] = "0.08"
            joint.attrib["damping"] = "2.0"

    ee_body = next((b for b in root.iter("body") if b.attrib.get("name") == "ee_link"), None)
    if ee_body is not None:
        ET.SubElement(ee_body, "site", {"name": "ee_site", "pos": "0 0 0", "size": "0.006", "rgba": "1 0.2 0.2 1"})
    else:
        link6 = next((b for b in root.iter("body") if b.attrib.get("name") == "link6"), None)
        if link6 is None:
            raise RuntimeError("Could not find ee_link or link6 body in exported MJCF.")
        ET.SubElement(link6, "site", {"name": "ee_site", "pos": "0 0 -0.05", "size": "0.006", "rgba": "1 0.2 0.2 1"})

    act_elem = root.find("actuator")
    if act_elem is not None:
        root.remove(act_elem)
    act_elem = ET.SubElement(root, "actuator")

    for jname, (lo, hi), kp, kv, fmax in ARM_ACTUATORS + GRIPPER_ACTUATORS:
        ET.SubElement(
            act_elem,
            "position",
            {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": str(kp),
                "kv": str(kv),
                "ctrlrange": f"{lo} {hi}",
                "forcerange": f"{-fmax} {fmax}",
            },
        )

    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def install_clean_gripper_pads(xml_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)

    ee_id = model.site("ee_site").id
    p_ee = data.site_xpos[ee_id].copy()
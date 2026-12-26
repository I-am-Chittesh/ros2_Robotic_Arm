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
SCENE_XML = Path(__file__).resolve().parent / "assets" / "scene.xml"

ARM_ACTUATORS = [
    ("joint1", (-3.14, 3.14), 250.0, 25.0, 80.0),
    ("joint2", (-1.00, 1.25), 280.0, 28.0, 90.0),
    ("joint3", (-3.00, 0.35), 250.0, 25.0, 80.0),
    ("joint4", (-3.14, 3.14), 180.0, 18.0, 50.0),
    ("joint5", (-1.80, 1.80), 180.0, 18.0, 50.0),
]

GRIPPER_ACTUATORS = [
    ("gripper_joint_left", (0.0, 0.025), 200.0, 15.0, 4.0),
    ("gripper_joint_right", (0.0, 0.025), 200.0, 15.0, 4.0),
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
            "impratio": "10",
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
        ET.SubElement(ee_body, "site", {"name": "ee_site", "pos": "0 0 0", "size": "0.005", "rgba": "1 0.2 0.2 0.8"})
    else:
        link6 = next((b for b in root.iter("body") if b.attrib.get("name") == "link6"), None)
        if link6 is None:
            raise RuntimeError("Could not find ee_link or link6 body in exported MJCF.")
        ET.SubElement(link6, "site", {"name": "ee_site", "pos": "0 0 -0.05", "size": "0.005", "rgba": "1 0.2 0.2 0.8"})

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


def install_pads_and_wrist_cam(xml_path: Path) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)

    ee_id = model.site("ee_site").id
    p_ee = data.site_xpos[ee_id].copy()
    R_ee = data.site_xmat[ee_id].reshape(3, 3).copy()

    jaw_verts = {}
    for bname in ("gripper_link_left", "gripper_link_right"):
        bid = model.body(bname).id
        pts = []
        for gid in range(model.ngeom):
            if (
                model.geom_bodyid[gid] == bid
                and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
            ):
                mid = model.geom_dataid[gid]
                adr = model.mesh_vertadr[mid]
                num = model.mesh_vertnum[mid]
                v_loc = model.mesh_vert[adr : adr + num]
                R_g = data.geom_xmat[gid].reshape(3, 3)
                p_g = data.geom_xpos[gid]
                v_world = v_loc @ R_g.T + p_g
                pts.append((v_world - p_ee) @ R_ee)
        jaw_verts[bname] = np.vstack(pts)

    all_v = np.vstack(list(jaw_verts.values()))
    z_max, z_min = float(all_v[:, 2].max()), float(all_v[:, 2].min())
    hz = 0.011
    if abs(z_max) >= abs(z_min):
        z_dir = 1.0
        z_pad = z_max - hz
        tip_slice = lambda v: v[v[:, 2] > z_max - 0.024]
    else:
        z_dir = -1.0
        z_pad = z_min + hz
        tip_slice = lambda v: v[v[:, 2] < z_min + 0.024]

    tips = {b: tip_slice(v) for b, v in jaw_verts.items()}
    left_is_pos = tips["gripper_link_left"][:, 0].mean() >= tips["gripper_link_right"][:, 0].mean()

    hx = 0.004
    pad_specs = {}
    for bname, tv in tips.items():
        is_pos = (bname == "gripper_link_left") == left_is_pos
        x_center = float(tv[:, 0].min()) + hx if is_pos else float(tv[:, 0].max()) - hx
        y_center = 0.5 * float(tv[:, 1].min() + tv[:, 1].max())
        hy = float(np.clip(0.5 * (tv[:, 1].max() - tv[:, 1].min()), 0.008, 0.012))

        p_pad_ee = np.array([x_center, y_center, z_pad], dtype=float)
        p_pad_world = p_ee + R_ee @ p_pad_ee

        bid = model.body(bname).id
        p_body = data.xpos[bid]
        R_body = data.xmat[bid].reshape(3, 3)

        p_pad_body = R_body.T @ (p_pad_world - p_body)
        R_pad_body = R_body.T @ R_ee
        quat = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(quat, R_pad_body.flatten())
        pad_specs[bname] = (p_pad_body, quat, np.array([hx, hy, hz]))

    tree = ET.parse(xml_path)
    root = tree.getroot()

    for geom in root.iter("geom"):
        geom.attrib["contype"] = "0"
        geom.attrib["conaffinity"] = "0"
        geom.attrib["group"] = "2"

    for bname, pad_name in (("gripper_link_left", "pad_left"), ("gripper_link_right", "pad_right")):
        body = next(b for b in root.iter("body") if b.attrib.get("name") == bname)
        pos, quat, size = pad_specs[bname]
        ET.SubElement(
            body,
            "geom",
            {
                "name": pad_name,
                "type": "box",
                "pos": f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}",
                "quat": f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}",
                "size": f"{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}",
                "contype": "2",
                "conaffinity": "4",
                "friction": "1.5 0.01 0.002",
                "condim": "3",
                "solimp": "0.85 0.95 0.003",
                "solref": "0.025 1",
                "rgba": "0.15 0.16 0.18 0.30",
            },
        )

    cam_body_name = "ee_link" if any(b.attrib.get("name") == "ee_link" for b in root.iter("body")) else "link6"
    cam_body = next(b for b in root.iter("body") if b.attrib.get("name") == cam_body_name)
    cbid = model.body(cam_body_name).id
    p_cb = data.xpos[cbid]
    R_cb = data.xmat[cbid].reshape(3, 3)

    y_sign = 1.0 if R_ee[2, 1] >= 0.0 else -1.0
    p_cam_ee = np.array([0.0, y_sign * 0.036, -0.006 * z_dir], dtype=float)
    p_look_ee = np.array([0.0, 0.0, 0.24 * z_dir], dtype=float)
    fwd_ee = p_look_ee - p_cam_ee
    fwd_ee /= np.linalg.norm(fwd_ee)

    z_cam_ee = -fwd_ee
    up_hint = np.array([0.0, y_sign, 0.0], dtype=float)
    x_cam_ee = np.cross(up_hint, z_cam_ee)
    x_cam_ee /= np.linalg.norm(x_cam_ee)
    y_cam_ee = np.cross(z_cam_ee, x_cam_ee)
    R_cam_ee = np.column_stack([x_cam_ee, y_cam_ee, z_cam_ee])

    def to_body(p_local: np.ndarray, R_local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_w = p_ee + R_ee @ p_local
        R_w = R_ee @ R_local
        p_b = R_cb.T @ (p_w - p_cb)
        R_b = R_cb.T @ R_w
        q = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(q, R_b.flatten())
        return p_b, q

    p_mount_b, q_mount_b = to_body(np.array([0.0, y_sign * 0.022, -0.008 * z_dir]), np.eye(3))
    p_box_b, q_box_b = to_body(p_cam_ee, R_cam_ee)
    p_lens_b, q_lens_b = to_body(p_cam_ee + fwd_ee * 0.008, R_cam_ee)
    p_opt_b, q_opt_b = to_body(p_cam_ee + fwd_ee * 0.011, R_cam_ee)

    ET.SubElement(
        cam_body,
        "geom",
        {
            "name": "wrist_cam_mount",
            "type": "box",
            "pos": f"{p_mount_b[0]:.6f} {p_mount_b[1]:.6f} {p_mount_b[2]:.6f}",
            "quat": f"{q_mount_b[0]:.6f} {q_mount_b[1]:.6f} {q_mount_b[2]:.6f} {q_mount_b[3]:.6f}",
            "size": "0.008 0.012 0.005",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.18 0.20 0.23 1",
        },
    )
    ET.SubElement(
        cam_body,
        "geom",
        {
            "name": "wrist_cam_body",
            "type": "box",
            "pos": f"{p_box_b[0]:.6f} {p_box_b[1]:.6f} {p_box_b[2]:.6f}",
            "quat": f"{q_box_b[0]:.6f} {q_box_b[1]:.6f} {q_box_b[2]:.6f} {q_box_b[3]:.6f}",
            "size": "0.021 0.007 0.007",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.10 0.12 0.15 1",
        },
    )
    ET.SubElement(
        cam_body,
        "geom",
        {
            "name": "wrist_cam_lens",
            "type": "cylinder",
            "pos": f"{p_lens_b[0]:.6f} {p_lens_b[1]:.6f} {p_lens_b[2]:.6f}",
            "quat": f"{q_lens_b[0]:.6f} {q_lens_b[1]:.6f} {q_lens_b[2]:.6f} {q_lens_b[3]:.6f}",
            "size": "0.0045 0.002",
            "contype": "0",
            "conaffinity": "0",
            "rgba": "0.05 0.55 0.85 1",
        },
    )
    ET.SubElement(
        cam_body,
        "camera",
        {
            "name": "wrist_cam",
            "pos": f"{p_opt_b[0]:.6f} {p_opt_b[1]:.6f} {p_opt_b[2]:.6f}",
            "quat": f"{q_opt_b[0]:.6f} {q_opt_b[1]:.6f} {q_opt_b[2]:.6f} {q_opt_b[3]:.6f}",
            "fovy": "62",
        },
    )

    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="utf-8", xml_declaration=True)


def get_base_z_min(xml_path: Path) -> float:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    mujoco.mj_forward(model, data)

    j1_body = int(model.jnt_bodyid[model.joint("joint1").id])
    moving = set()
    for bid in range(model.nbody):
        cur = bid
        while cur > 0:
            if cur == j1_body:
                moving.add(bid)
                break
            cur = int(model.body_parentid[cur])

    z_vals = []
    for gid in range(model.ngeom):
        bid = int(model.geom_bodyid[gid])
        if bid in moving:
            continue
        gtype = int(model.geom_type[gid])
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[gid])
            adr = int(model.mesh_vertadr[mid])
            num = int(model.mesh_vertnum[mid])
            v_loc = model.mesh_vert[adr : adr + num]
            R_g = data.geom_xmat[gid].reshape(3, 3)
            p_g = data.geom_xpos[gid]
            v_world = v_loc @ R_g.T + p_g
            z_vals.append(float(v_world[:, 2].min()))
        elif gtype in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER):
            hz = float(model.geom_size[gid, 2 if gtype == mujoco.mjtGeom.mjGEOM_BOX else 1])
            z_vals.append(float(data.geom_xpos[gid, 2] - hz))

    return min(z_vals) if z_vals else 0.0


def align_scene_to_base(scene_path: Path, z_base: float) -> None:
    if not scene_path.exists():
        return
    tree = ET.parse(scene_path)
    root = tree.getroot()

    for body in root.iter("body"):
        name = body.attrib.get("name", "")
        if name == "workbench":
            body.attrib["pos"] = f"0 0 {z_base:.6f}"
        elif name.startswith("cube_"):
            parts = body.attrib.get("pos", "0.16 0.16 0.012").split()
            body.attrib["pos"] = f"{parts[0]} {parts[1]} {z_base + 0.012:.6f}"

    for geom in root.iter("geom"):
        if geom.attrib.get("name") == "floor":
            geom.attrib["pos"] = f"0 0 {z_base - 0.74:.6f}"

    ET.indent(tree, space="  ")
    tree.write(scene_path, encoding="utf-8", xml_declaration=True)
    print(f"[con_mjcf] Aligned workbench flush to base_link bottom Z = {z_base * 1000.0:.2f} mm")


def verify_against_custom_kin(xml_path: Path) -> None:
    from custom_kin.fk import compute_fk

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5"]
    qpos_ids = [model.joint(name).qposadr[0] for name in joint_names]
    site_id = model.site("ee_site").id

    test_poses = [
        np.zeros(5),
        np.array([0.6, -0.3, -0.4, 0.8, 0.4]),
        np.array([-1.2, 0.5, -1.1, -0.7, -0.6]),
    ]

    print(f"\nLoaded {xml_path.name}: njnt={model.njnt}, nu={model.nu}, nbody={model.nbody}, ncam={model.ncam}")
    for q in test_poses:
        data.qpos[:] = 0.0
        for idx, val in zip(qpos_ids, q):
            data.qpos[idx] = val
        mujoco.mj_forward(model, data)
        p_mj = data.site_xpos[site_id]
        p_ck = compute_fk(q)[:3, 3]
        err_mm = float(np.linalg.norm(p_mj - p_ck) * 1000.0)
        print(f"  q={np.round(q, 2).tolist()} -> MuJoCo={np.round(p_mj, 5).tolist()} | custom_kin={np.round(p_ck, 5).tolist()} | err={err_mm:.4f} mm")


def main() -> None:
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    urdf_str, mesh_dir = prepare_urdf()

    with tempfile.NamedTemporaryFile(mode="w", suffix=".urdf", delete=False) as tmp:
        tmp.write(urdf_str)
        tmp_path = Path(tmp.name)

    try:
        model = mujoco.MjModel.from_xml_path(str(tmp_path))
        mujoco.mj_saveLastXML(str(OUT_XML), model)
    finally:
        tmp_path.unlink(missing_ok=True)

    add_core_elements(OUT_XML, mesh_dir)
    install_pads_and_wrist_cam(OUT_XML)
    z_base = get_base_z_min(OUT_XML)
    align_scene_to_base(SCENE_XML, z_base)
    verify_against_custom_kin(OUT_XML)
    print(f"\nSaved clean MJCF with pads + wrist_cam -> {OUT_XML}")


if __name__ == "__main__":
    main()
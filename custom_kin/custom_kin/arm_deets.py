"""Exact kinematic chain parameters extracted from arm6dof.urdf.xacro."""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class JointSpec:
    name: str
    joint_type: str  # "revolute" or "fixed"
    xyz: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    axis: Optional[Tuple[float, float, float]] = None
    limits: Optional[Tuple[float, float]] = None


# Kinematic chain from base_link -> ee_link (world_to_base is identity)
KINEMATIC_CHAIN = (
    JointSpec(
        name="joint1",
        joint_type="revolute",
        xyz=(0.0, 0.0, 0.0),
        rpy=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, -1.0),
        limits=(-3.14, 3.14),
    ),
    JointSpec(
        name="joint2",
        joint_type="revolute",
        xyz=(0.0, 0.0, 0.2132),
        rpy=(0.0, 0.0, 0.0),
        axis=(0.0, 1.0, 0.0),
        limits=(-1.0, 1.25),
    ),
    JointSpec(
        name="joint3",
        joint_type="revolute",
        xyz=(-0.00023188, 0.0, 0.13393),
        rpy=(-1.5691, 0.0, -1.5708),
        axis=(-1.0, 0.0, 0.0),
        limits=(-3.0, 0.35),
    ),
    JointSpec(
        name="joint4",
        joint_type="revolute",
        xyz=(0.0, 0.00053147, 0.079002),
        rpy=(0.0017313, 0.0, -3.1416),
        axis=(0.0, 0.0, -1.0),
        limits=(-3.14, 3.14),
    ),
    JointSpec(
        name="joint5",
        joint_type="revolute",
        xyz=(0.00017864, 0.0, 0.10849),
        rpy=(0.070191, 0.0005572, 0.0),
        axis=(0.99997, 0.0079446, 0.0),
        limits=(-1.8, 1.8),
    ),
    JointSpec(
        name="joint6",
        joint_type="fixed",
        xyz=(0.00053066, 0.00075418, 0.14673),
        rpy=(0.0, 0.0, -2.7828e-05),
    ),
    JointSpec(
        name="link6_to_ee",
        joint_type="fixed",
        xyz=(0.0, 0.0, -0.05),
        rpy=(0.0, 0.0, 0.0),
    ),
)

ACTIVE_JOINTS = tuple(j.name for j in KINEMATIC_CHAIN if j.joint_type == "revolute")
NUM_DOF = len(ACTIVE_JOINTS)

JOINT_LOWER_LIMITS = np.array(
    [j.limits[0] for j in KINEMATIC_CHAIN if j.joint_type == "revolute"], dtype=float
)
JOINT_UPPER_LIMITS = np.array(
    [j.limits[1] for j in KINEMATIC_CHAIN if j.joint_type == "revolute"], dtype=float
)

BASE_FRAME = "base_link"
EE_FRAME = "ee_link"

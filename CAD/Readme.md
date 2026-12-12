# CAD(Solidworks)
```
All the part files were designed in MMMGS
```
## Directory Structure

All part and subassembly references are currently stored in a flat directory so SOLIDWORKS resolves links locally without external path dependencies.

```text
CAD/
├── Final_Assembly.SLDASM           # Top-level full robotic arm assembly
│
├── Elbow_Assembly.SLDASM           # Elbow joint & linkage subassembly
├── Wrist_Assembly.SLDASM           # Wrist joint subassembly
├── Gripper_Assembly.SLDASM         # End-effector gripper subassembly
├── nema17wshaft.SLDASM             # NEMA 17 motor & output shaft subassembly
│
├── BaseHousing.SLDPRT              # Stationary base housing
├── BaseJoint.SLDPRT                # Rotating base joint structure
├── 8mm Bearing.SLDPRT              # 8 mm bore bearing hardware
├── 32teeth5mmoutputshaft.SLDPRT    # 32-tooth pulley/gear for 5 mm shaft
├── Coupling 5 to 8 mm.SLDPRT       # 5 mm to 8 mm shaft coupler
│
├── Elbow.SLDPRT                    # Main elbow body
├── Elbow_arm_leftslot.SLDPRT       # Elbow arm link (left slot)
├── Elbow_arm_rightslot.SLDPRT      # Elbow arm link (right slot)
├── PivotArm.SLDPRT                 # Pivoting arm linkage
├── Coupler_Rod.SLDPRT              # Mechanical linkage coupler rod

├── attention_rod.SLDPRT            # Primary tension/tie rod
├── attention_rod_small.SLDPRT      # Secondary short tension/tie rod
├── attention_rod_wrist.SLDPRT      # Wrist tension/tie rod
│
├── Wrist.SLDPRT                    # Main wrist housing
├── WristJointLeft.SLDPRT           # Left wrist joint bracket
├── WristJointRight.SLDPRT          # Right wrist joint bracket
│
├── Gripper1.SLDPRT                 # Gripper jaw / finger 1
├── Gripper2.SLDPRT                 # Gripper jaw / finger 2
├── LeftA.SLDPRT                    # Bar link
├── LeftB.SLDPRT                    # Bar link
├── GripperBottomPlate.SLDPRT       # Gripper base / bottom plate
└── GripperTopPlate.SLDPRT          # Gripper cover / top plate
```
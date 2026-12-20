# Humanoid Hand Simulation (Unitree G1 Dex3-1)

Personal project. The left Dex3-1 hand of the Unitree G1 is simulated in MuJoCo and controlled through the same DDS topics as the real hand. The aim is a traceable chain from use cases to requirements, architecture, verification plan, tests and report.

> The G1 EDU used in this project has rigid hands. The Dex3-1 exists here only as a model, so all results describe the simulation, not a real hand.

## Documents (German, PDF)

| No. | Document | Content |
|---|---|---|
| 1 | Overview | Scope, architecture, data flow |
| 2 | Requirements and test cases | 74 test cases, traceable to requirements |
| 3 | Parameter file | Model and control parameters with sources and assumptions |
| 4 | Scene and test results | Lifting test with a cylinder, results, open points |

## Architecture

A Python bridge connects DDS control programs and the MuJoCo model of the hand. The control program sends the same messages as it would to the real hand.

```mermaid
flowchart LR
    C["Control program<br/>(Unitree example, own tests)"]
    B["Python bridge<br/>torque law, limits, timeout"]
    M["MuJoCo<br/>Dex3-1 model and scene"]
    C -- "HandCmd_ (7 x MotorCmd_)<br/>rt/dex3/left|right/cmd" --> B
    B -- "HandState_ (7 x MotorState_)<br/>200 Hz" --> C
    B -- "joint torques" --> M
    M -- "joint positions and velocities" --> B
```

- Command topic `rt/dex3/<side>/cmd`, state topics `rt/lf/dex3/<side>/state` and `rt/dex3/<side>/state`
- 7 motors per hand, torque law with position and velocity feedback, clipped to the actuator limits
- State published at 200 Hz
- The bridge only runs on the local loopback interface

## Status

Of 74 test cases: 13 passed, 6 partly passed, 4 failed, 3 documented. The remaining test cases have not been executed yet.

Lifting test with a cylinder: at the real hand torque of 0.49 Nm, lifting fails at about 2.0 to 2.25 kg. Setting the cylinder down and releasing it fails at 1.5 kg with the standard opening (thumb target 0°): the hand is free only up to 0.75 kg, or 1.25 kg with the best of 60 tested combinations of object position, closing and opening order. A measurement series on the thumb shows the cause: while holding, the cylinder pushes the thumb joint to −22 to −30°, far past the open position, so opening to 0° moves the thumb against the cylinder. With the thumb target set to −40° while opening, the hand is free at 1.5 kg and 0.49 Nm in the simulation (reference position from −20°). Extra thumb torque or a higher gain does not help. Whether a real Dex3-1 allows this opening target is unknown. Position changes of 1 cm and a friction coefficient of 0.3 also lead to failures.

## Limits

- Friction coefficient, joint damping and armature are assumptions, not measurements.
- The hold mechanism in the scene (extra inertia on the held degrees of freedom, no-slip iterations) is a modelling aid with no counterpart in the real hand.
- Right hand, other object shapes and diameters, and longer hold times are not tested.

## Folder content

- `docs/`: the four documents (PDF)
- `src/`: the bridge (`g1_dex3_bruecke.py`), the scene (`g1_dex3_szene.py`), the test programs (`g1_dex3_test_szene.py`, `g1_dex3_test.py`) and the thumb series (`g1_dex3_stufe3c.py`)
- `results/`: raw data and logs of the test series (`stufe3/`: first series, `stufe3b/`: re-test of setting the object down, `stufe3c/`: thumb series while opening)

## Running the code

The scripts need MuJoCo, the Unitree Python SDK (`unitree_sdk2py`) and the robot model `g1_29dof_with_hand.xml` from the Unitree model repository. The default model path in `g1_dex3_bruecke.py` is `~/unitree_ros_models/robots/g1_description/g1_29dof_with_hand.xml` and has to be adapted to the local setup. The comments at the top of each script list the start commands. The documents and script comments are in German.

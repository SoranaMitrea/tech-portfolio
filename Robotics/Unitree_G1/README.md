# Unitree G1 EDU: Commissioning, System Integration and Voice Dialogue

Personal project on commissioning and integrating a Unitree G1 EDU humanoid robot (23 DoF), nicknamed "Rocky". The goal is a voice-controlled, sensor-aware robot that recognizes people, talks to them, performs gestures and navigates to goals in a LiDAR map – with cleanly documented interfaces and traceable measurements.

## Overview

| Area | Implementation |
|---|---|
| Network and communication | CycloneDDS via unitree_sdk2 (C++) for control and voice; ROS 2 (rclpy) only for the LiDAR driver and the SLAM pose |
| Interface registry | 128 DDS topics documented in the style of a DBC file, plus all non-DDS paths |
| Voice dialogue | Recognized text from the robot, local language model, speech output and arm gestures |
| Face recognition | Detection and re-identification with consent, greeting by name |
| Personal profiles | SQLite, loaded only for the confirmed person in the image |
| LiDAR | Livox MID-360 connected directly to the development PC, mounting orientation corrected via IMU |
| Navigation | Goals in the LiDAR map sent from a local browser page; localization via the Unitree SLAM service |
| Safety checks | Before each goal: allowed operating state, pose at most 3 s old, distance limit, dry run by default |
| Room map | Semantic room map from the Livox MID-360, visualized in Foxglove Studio |

## System Architecture

```mermaid
flowchart LR
    L["Development PC<br/>Ubuntu 22.04, RTX 5070<br/>Ollama, face recognition"]
    MC["Motion Controller<br/>joints, microphone, speaker"]
    J["Jetson Orin NX<br/>Ubuntu 20.04<br/>RealSense D435i"]
    LI["Livox MID-360<br/>LiDAR"]
    L <-- "Ethernet, DDS" --> MC
    L <-- "Ethernet, SSH" --> J
    L <-- "Ethernet, UDP" --> LI
```

Detailed view with all components, connection types and DDS topics:

![Hardware and communication paths of the Unitree G1 EDU](docs/G1_architecture.png)

All computers are on the robot's internal network and connected via Ethernet. DDS requires a direct connection within the same network segment; over a routed Wi-Fi network, the development PC cannot discover the Motion Controller.
A mobile router (GL.iNet Mudi 7) connected to the robot by cable puts the laptop on the same network segment via Wi-Fi (192.168.123.x).

## Voice Dialogue

1. The robot recognizes spoken language on board and sends the text via DDS.
2. A C++ program sends the text with context to a local language model (Ollama, qwen3.5:9b).
3. The response is sent to the robot as speech output; matching arm gestures run via the SDK's arm service.
4. Interruptions are detected, so the robot stops mid-sentence when someone speaks.

Additional features: greeting recognized people by name, a birthday routine and prepared "shows" combining speech, gestures and dance. The measured response time from the end of a question to the start of the answer is 2.4 to 2.7 seconds.

Key design point: the language model only produces text. Whether a movement follows is decided by fixed logic in the C++ program, not by the model.

## Navigation and Safety Checks

1. A map of the room is recorded with the Unitree SLAM service; named goals are defined in the map.
2. A local browser page sends localization and navigation goals; the current pose is read via ROS 2 (`/slam_info`).
3. Before every goal, the sender checks the operating state (fsm_id 500, 501 or 801), a pose age of at most 3 s and a distance of at most 3 m (test limit; absolute limit 10 m).
4. Dry run is the default; a goal is only sent after explicit confirmation. The page runs locally only and asks for a new password at every start.

Key design point: as with the voice dialogue, the safety checks are fixed logic in the sender, not a decision of a model.

## Consent-Based Face Recognition

- Detection and re-identification with YuNet and SFace (OpenCV), camera image via Wi-Fi.
- New people are only enrolled after explicit consent ("getting to know you" flow).
- Profiles with name, interests and notes are stored locally in SQLite and loaded only for the one confirmed person in the image.
- No face data or profiles are stored in this repository.

## Measure, Don't Assume: Examples

- **LiDAR mounted upside down:** The point cloud looked plausible. Only the sensor's IMU data revealed the mounting orientation. Corrected with a roll correction in the driver configuration.
- **LiDAR rate:** 10 Hz directly at the development PC instead of about 3 Hz via the Motion Controller.
- **Jetson camera:** A long-suspected camera fault turned out to be a connector, found only by checking the hardware.
- **Comparable measurements:** Values are only comparable if operating mode and system state are the same, e.g. damping mode vs. active, or freshly started vs. long-running.

## Documentation

Each topic has its own technical document, including commissioning, network and sensor data, camera integration, direct LiDAR access, voice dialogue and face re-identification. The signal registry separates measured from assumed information.

## Contents of this folder

| File | Content |
|---|---|
| [docs/G1_architecture.png](docs/G1_architecture.png) | Hardware and communication paths |
| [docs/signal_registry_excerpt.md](docs/signal_registry_excerpt.md) | Verified DDS topics with measured rates |
| [docs/commissioning_checklist.md](docs/commissioning_checklist.md) | Connecting the development PC, CycloneDDS setup, lessons learned |
| [examples/read_state.cpp](examples/read_state.cpp) | Read-only example: IMU and arm joint values |
| [examples/cyclonedds_g1.xml](examples/cyclonedds_g1.xml) | CycloneDDS configuration |
| [hand-simulation/](hand-simulation/) | Simulation of the Dex3-1 hand in MuJoCo: requirements, test cases, results |
| [architecture/adr/](architecture/adr/) | Architecture Decision Records |
| [architecture/02_communication_paths.md](architecture/02_communication_paths.md) | Communication paths, Mermaid diagram |
| [architecture/](architecture/) | Architecture layer, files numbered in reading order: 01 system decomposition, 02 communication paths, decision records (adr/), 03 safety standards overview, 04 FMEA |
## Tools

C++ · Python · Unitree SDK2 · CycloneDDS · Linux (Ubuntu) · NVIDIA Jetson · Ollama · OpenCV · SQLite · Foxglove Studio · Livox SDK2 · ROS 2 (rclpy) · Livox ROS 2 Driver

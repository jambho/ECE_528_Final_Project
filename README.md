# ECE 528 Tracker: Vision-Guided Robot Arm

**Person tracking with YOLOv8, a CAN bus and closed-loop stepper drivers**

ECE 528/L Robotics and Embedded Systems · Fall 2026
Jamal Bhola · Final project, presented December 10, 2026

A webcam on the end of an Arctos robot arm finds a person, and the arm turns to keep that person centered in the picture. 


---

## Contents

1. [Project overview](#1-project-overview)
2. [Quick start](#2-quick-start)
3. [System block diagram](#3-system-block-diagram)
4. [System architecture](#4-system-architecture)
5. [Design choices](#5-design-choices)
6. [Interfaces and peripherals](#6-interfaces-and-peripherals)
7. [From image to CAN commands](#7-from-image-to-can-commands)
8. [Software design of `ECE_528_Tracker.py`](#8-software-design-of-ece_528_trackerpy)
9. [Verification and testing](#9-verification-and-testing)
10. [Demonstration](#10-demonstration)
11. [Conclusion](#11-conclusion)
12. [Limitations and future work](#12-limitations-and-future-work)

---

## 1. Project overview

### Problem statement

- Keep a person centered in the view of a camera mounted on the arm, automatically, while they move around.
- Demonstrate the full robotics loop: **sense** (computer vision) → **decide** (control) → **act** (CAN bus and motors).
- Run on industrial-style hardware: a CAN bus, closed-loop steppers and 150 : 1 gearboxes.

### Devices used

| Device | Role |
|---|---|
| Logitech C920 USB webcam | Mounted on the end of the arm |
| Host PC | Runs Python, YOLOv8n and python-can |
| MKS CANable V2.0 | USB-to-CAN adapter |
| 3 × MKS closed-loop servo drivers | SERVO57D (X, Y) and SERVO42D (Z), each with an N32L403 MCU |
| Arctos arm | NEMA 23 / 17 steppers, belt and cycloidal gears |
| 24 V, 15 A power supply | Powers the drivers and cooling fans |

The course is built around the MSP432, but this project uses a different set of devices. A neural-network detector needs far more memory and compute than a microcontroller has, so a PC runs the vision. Each MKS driver has its own microcontroller that runs its motor, so the fast, timing-critical work still happens on embedded hardware.

---

## 2. Quick start

### Files in this folder

| File | Purpose |
|---|---|
| `ECE_528_Tracker.py` | The tracking program |
| `yolov8n.pt` | YOLOv8 nano weights (person detector) |
| `arm_limits.json` | Calibrated soft limits for each joint, in degrees |
| `requirements.txt` | Python packages |
| `images/` | Diagrams from the presentation, used in this report |

### Install

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```
python ECE_528_Tracker.py                 # dry run: no arm, CAN frames are printed instead of sent
python ECE_528_Tracker.py --port COM8     # real arm through the CANable
python ECE_528_Tracker.py --camera 1      # use a different webcam (default is 0)
```

- Close any other program that uses the CANable (such as Arctos Studio) first. Only one program can hold the port.
- Windows numbers cameras in the order it finds them. If the window shows the wrong camera, try `--camera 1`.
- If `arm_limits.json` is missing, or a joint's CAN ID doesn't match, that joint gets soft limits of ±15° around where it is at startup.

### Controls

| Key | Action |
|---|---|
| SPACE | Start or pause tracking |
| M | Enter or leave manual control |
| Arrow keys | Jog the arm 1° per press (manual mode only) |
| Q / ESC | Quit |

The program starts **PAUSED**. The window shows every detected person in grey, the target in green with a red aim dot, a crosshair at the center, the current state, and the three joint angles.

---

## 3. System block diagram

![High-level block diagram](images/01_block_diagram.png)

Colors used throughout: **purple** is vision, **teal** is control, **orange** is CAN, **red** is power and **gray** is mechanical.

The camera feeds the CV program, which finds the person. Command generation turns that into motion commands. The CANable puts them on the CAN bus, the servo drivers run the motors, the motors turn the gearboxes, and the gearboxes move the joints.

The CAN link is two-way: move commands go down, and the drivers send their encoder readings back up. Because the camera rides on the arm, moving the joints changes the next picture. That closes the loop.

---

## 4. System architecture

![Datapath: outer vision loop on the PC and inner loop in each driver](images/02_system_architecture.png)

The system has two loops, one inside the other.

**Outer loop (host PC, about 9–15 fps).** Once per camera frame:

1. `camera.read()` gets a 640 × 480 frame.
2. `find_people()` runs YOLOv8n and keeps people with confidence ≥ 0.5.
3. `pick_target()` and `smooth()` choose the largest person and smooth the aim point (EMA).
4. The `StateMachine` decides what to do: PAUSED, TRACKING or MANUAL.
5. `track_person()` turns the angle error into a joint speed.
6. `Arm.drive()` sends `0xF5` CAN frames.

Move commands go out at most 10 times a second (≤ 10 Hz), so the drivers aren't flooded. A separate **listen thread** receives the CAN replies (`0x31`) and stores the joint angles. If any driver is silent for **0.5 s**, no more moves are sent.

**Inner loop (each driver).** The driver's own microcontroller reads the motor encoder (16 384 counts per motor turn) and corrects the position, much faster than the PC could.

---

## 5. Design choices

| Choice | Why |
|---|---|
| Host PC instead of the MSP432 | YOLOv8n's weights are about 6 MB and it needs a PC-class CPU. The MSP432 has 64 KB of SRAM at 48 MHz. |
| CAN bus, not step/dir | Two shared wires reach every driver, and the link is two-way, so the PC can read the encoders back. |
| Closed-loop servo drivers | The encoder catches missed steps, so steps are never silently lost. The driver's MCU runs the fast loop; the PC only sends targets. |
| Cycloidal reducers (Y, Z) | 150 : 1 in a compact, printable package with low backlash and high torque. |
| USB webcam on the arm | Eye-in-hand: image error maps straight to joint motion, so no camera calibration or inverse kinematics is needed. |
| Absolute moves with a look-ahead | Smooth, continuous motion, and the arm stops by itself if the program freezes (see [section 7](#look-ahead-the-carrot-on-a-stick)). |

---

## 6. Interfaces and peripherals

### a) CAN bus

![CAN bus topology](images/03_can_bus_topology.png)

CAN is a two-wire differential bus (CAN-high and CAN-low) with a 120 Ω terminating resistor at each end to stop reflections. Every driver hangs off the same pair and has its own 11-bit ID:

| Joint | Axis | CAN ID | Driver |
|---|---|---|---|
| Base (pan) | X | 1 | SERVO57D |
| Shoulder (tilt) | Y | 2 | SERVO57D |
| Elbow (tilt) | Z | 3 | SERVO42D |
| Wrist | A / B / C | — | not commanded |

The bus runs at 500 kbit/s. The PC reaches it through the CANable with python-can's `slcan` interface.

#### A real frame

This frame comes from the program's dry run. It moves the elbow (Z, ID 3) to +10.0° at 6 °/s:

![CAN frame breakdown](images/04_can_frame_breakdown.png)

| Bytes | Field | Value |
|---|---|---|
| `F5` | Command | Absolute move |
| `00 96` | Speed (u16) | 150 RPM |
| `C8` | Acceleration | 200 |
| `FE F5 55` | Target (int24) | −68 267 counts (negative because this driver's coordinates are mirrored) |
| `9E` | Checksum | `(ID + every byte) & 0xFF` |

The driver recomputes the checksum and ignores any frame that doesn't match, which catches corrupted data.

Commands used by the tracker:

| Command | Meaning |
|---|---|
| `0x31` | Read encoder (the reply carries a 48-bit position) |
| `0xF5` | Absolute move: speed, acceleration, target |
| `0xF5` with speed 0 | Stop |

During setup the drivers were also configured with `0x82` (work mode), `0x83` (current), `0x92` (set zero) and `0x39` (read position error).

### b) Closed-loop motor drivers

![Closed-loop driver](images/05_closed_loop_driver.png)

- **Open loop:** the driver sends step pulses blind. With too much load, steps are skipped, the position drifts, and nothing notices.
- **Closed loop (MKS):** an encoder on the motor shaft reports the true position. The driver's MCU compares it with the target and adjusts the coil current until the error is gone: **measure, compare, correct, all the time.** The PC can also read the true position back over CAN.

Driver settings:

- Work mode **SR_vFOC**: closed loop, commanded over CAN
- 16 microsteps, interpolation on
- 16 384 encoder counts per motor revolution
- Current: 1200 mA on Z with 50 % hold; 1500 mA on X and Y
- Acceleration byte: each 1 RPM change takes (256 − acc) × 50 µs
- A healthy driver holds within about ±0.01°

### c) Gearing and unit conversion

![Cycloidal drive](images/06_cycloidal_drive.png)

The shoulder and elbow use cycloidal drives. The motor spins an eccentric shaft, which makes a lobed disc wobble inside a ring of fixed pins. There is one more pin than lobes, so each motor turn moves the disc back by one lobe. The reduction therefore equals the number of lobes, and the output turns the opposite way. The drive is compact, has high torque and has very little backlash.

In the code, each joint has one gear ratio, `G`:

![Gear conversion table](images/07_gear_conversion_table.png)

```
counts  = round(θ_joint × G × 16384 / 360) × coord_sign   → wrapped to 24 bits for 0xF5
RPM     = ω_joint [°/s] ÷ 360 × 60 × G
θ_joint = encoder count ÷ (16384 × G / 360)
```

| Joint | Reduction | Ratio | Sign in code | Counts per ° |
|---|---|---|---|---|
| X base (pan), ID 1 | Belt | 13.5 : 1 | `direction` −1 | 614.4 |
| Y shoulder (tilt), ID 2 | Cycloidal | 150 : 1 | `direction` −1 | 6826.7 |
| Z elbow (tilt), ID 3 | Cycloidal | 150 : 1 | `coord_sign` −1 | 6826.7 |

**Example:** Z to +10° → 10 × 6826.7 = 68 267 counts → × (−1) → `FE F5 55`, the same frame as above.

The two sign flags fix different things. `direction` decides which way of turning the joint moves the camera right or down in the image. `coord_sign` corrects one driver board (the replacement Z driver) whose move coordinates are the mirror image of its encoder reading. Both were set by testing on the real arm.

### d) Wiring

![Connection diagram](images/08_connection_diagram.png)

The PC has two USB connections: the webcam on the arm, and the CANable. The CAN bus daisy-chains to the three drivers and is terminated at both ends. Each driver powers its own stepper through four motor wires (A±, B±). A 24 V, 15 A supply feeds the drivers and the cooling fans. Hall-effect endstops connect to the X and Y drivers' limit inputs; the Z endstop isn't wired yet.

### Pin and component table

| Component | Interface / pins | Connected to | Notes |
|---|---|---|---|
| Host PC (Windows) | USB × 2 | C920, CANable | Python 3, YOLOv8n |
| Logitech C920 webcam | USB (UVC) | Host PC | 640 × 480, ≈ 70° HFOV, on the arm |
| MKS CANable V2.0 | USB ↔ CANH, CANL, GND | Host PC, CAN bus | slcan firmware, COM8, 500 kbit/s |
| CAN bus | CANH / CANL pair | All drivers (daisy chain) | 120 Ω at each end, 11-bit IDs |
| SERVO57D, X (ID 1) | CAN, 24 V, A± B±, endstop | NEMA 23, base | 13.5 : 1 belt, hall endstop |
| SERVO57D, Y (ID 2) | CAN, 24 V, A± B±, endstop | NEMA 23, shoulder | 150 : 1 cycloidal, hall endstop |
| SERVO42D, Z (ID 3) | CAN, 24 V, A± B± | NEMA 17, elbow | 1200 mA, SR_vFOC, no endstop yet |
| 24 V, 15 A PSU | V+ / GND | Drivers, fans | Motor power rail |
| Cooling fans | 24 V | PSU rail | Cool the motor drivers and voltage converter |

**Peripherals used:** the PC's two USB host ports; the CAN controller and transceiver on the CANable; and in each driver, its CAN port, encoder input, PWM H-bridges and limit-switch input.

---

## 7.Generating CAN commands

![Computer vision to motion pipeline](images/10_cv_to_motion_pipeline.png)

| Step | What happens | In the code |
|---|---|---|
| 1. Detect | YOLOv8n on the PC's CPU; COCO class 0 "person"; confidence ≥ 0.5 | `find_people` |
| 2. Pick target | Largest box, which is usually the closest person | `pick_target` |
| 3. Aim point | Box center horizontally, 30 % down from the top (head and shoulders) | `aim_point` |
| 4. Smooth | EMA: 0.4 × new + 0.6 × old, so jittery boxes don't shake the arm | `smooth` |
| 5. Pixel → angle | f = 320 / tan 35° ≈ 457 px; e = atan(pixels / f) (70° field of view) | `angle_error` |
| 6. P-control | ω = 1.2 × (\|e\| − deadband); deadband 1.0° pan, 1.5° tilt | `control_speed` |
| 7. Split + look-ahead | Tilt ω goes ½ to the shoulder and ½ to the elbow; θ = θ_now + ω × 0.5 s, clamped to the soft limits | `to_joints`, `Arm.drive`, `Arm.move_joint` |
| 8. CAN frame | Counts and RPM (section 6c) → `0xF5` to ID 1 (pan) and IDs 2 + 3 (tilt) | `Arm.send` |

The deadband stops the arm from creeping around the center. Because the controller subtracts the deadband, the speed starts at zero at the deadband edge, so the arm eases in and out instead of jumping.

No inverse kinematics is needed. Left/right error drives the base and up/down error is split evenly between the shoulder and the elbow, so together they tilt the camera by the full amount.

### Look-ahead:

An `0xF5` command means "go to this position at this speed". If every target were only a short distance away, each joint would speed up, slow down and stop before the next command arrived, giving jerky stop-and-go motion.

Instead, each target is placed **half a second of travel ahead** of the joint (`speed × 0.5 s`). A new command arrives every 0.1 s, long before the joint gets close, so it keeps moving smoothly at the commanded speed. The driver's acceleration setting ramps between speeds. As a side effect, if the program ever freezes, each joint only travels to its last target (at most 5° for the base) and stops by itself.


## 8. Software design of `ECE_528_Tracker.py`

The program is a single Python file of about 400 lines. Its goal is to keep a person centered in the camera, and it breaks that problem into four parts:

| Part | Job | Code |
|---|---|---|
| 1. See | Grab a frame and find the people in it | `find_people`, `pick_target` |
| 2. Decide | Work out which mode is active and what it should do | `StateMachine`, `TRANSITIONS` |
| 3. Act | Turn pixel error into arm motion | `track_person`, `jog_arm`, `Arm` |
| 4. Show | Draw the camera view and the status | `draw` |

### Startup



| Step | Call | What it does |
|---|---|---|
| 1 | `Arm(port)` | Connects to the arm, reads the joint angles and loads the soft limits |
| 2 | `YOLO(MODEL_FILE)` | Loads the person detector |
| 3 | `open_camera()` | Opens the webcam |
| 4 | `StateMachine(arm)` | Creates the state machine, starting in PAUSED |

### Frame loop

Then it runs the same steps for every camera frame:

| Step | Call | What it does |
|---|---|---|
| 1 | `camera.read()` | Gets a frame |
| 2 | `arm.update()` | Asks the drivers for fresh angles |
| 3 | `find_people()` | Finds every person box in the frame |
| 4 | `pick_target()` | Picks the largest person |
| 5 | `read_keys()` | Reads which keys were pressed |
| 6 | `fsm.handle(event)` | Lets SPACE or M change the state |
| 7 | `fsm.update()` | Does what the current state does: `track_person()` in TRACKING, `jog_arm()` in MANUAL, nothing in PAUSED |
| 8 | `draw()` | Draws the overlay on the frame |
| 9 | `cv2.imshow()` | Shows the frame |

When the loop ends (Q, ESC, closing the window, or Ctrl+C), a `finally` block stops the arm, closes the CAN bus and releases the camera.

### State machine

| State | What the arm does | Color on screen |
|---|---|---|
| `PAUSED` | Holds still | orange |
| `TRACKING` | Moves to center the largest person; stops when no one is in view | green |
| `MANUAL` | Moves only when an arrow key is pressed | blue |

All transitions are in one table, `TRANSITIONS`, which maps `(state, event)` to the next state:

| From \ Event | `space` | `m` |
|---|---|---|
| PAUSED | TRACKING | MANUAL |
| TRACKING | PAUSED | MANUAL |
| MANUAL | TRACKING | PAUSED |

**Every transition stops the arm first**, so a move started in one mode never carries over into the next.

### Main parts

| Part | Responsibility |
|---|---|
| `Joint` | Settings for one motor: CAN ID, gear ratio, speed cap, acceleration, `direction`, `coord_sign`, soft limits |
| `Arm` | MKS CAN protocol: checksum, sending frames, the background `listen` thread, reading encoders, loading `arm_limits.json`, `drive` (tracking), `jog` (manual), `move_joint`, `stop`. With no `--port` it runs as a dry run and prints each frame. |
| `to_joints` | Turns image-direction commands (`pan`, `tilt`) into joint commands, splitting tilt between shoulder and elbow |
| `StateMachine` | Holds the current state and runs its behavior each frame |
| Vision functions | `find_people`, `pick_target`, `aim_point` |
| Control functions | `angle_error`, `smooth`, `control_speed`, `track_person`, `jog_arm` |
| UI functions | `read_keys`, `open_camera`, `draw`, `main` |

### Tuning constants

| Name | Value | Meaning |
|---|---|---|
| `CAMERA_FOV` | 70.0 | Horizontal field of view of the C920, in degrees |
| `SPEED_GAIN` | 1.2 | Joint speed (°/s) per degree of error past the deadband |
| `PAN_DEADBAND` | 1.0 | Pan error (°) that is ignored |
| `TILT_DEADBAND` | 1.5 | Tilt error (°) that is ignored; wider because the top of the box jumps around more |
| `SMOOTHING` | 0.4 | Weight of each new aim point in the EMA |
| `LOOKAHEAD` | 0.5 | Seconds of travel between the joint and its target while tracking |
| `SEND_INTERVAL` | 0.1 | Shortest time between commands, in seconds |
| `JOG_STEP` / `JOG_SPEED` | 1.0 / 5.0 | Degrees per arrow-key press, and jog speed in °/s |
| `SHOULDER_SHARE` | 0.5 | Fraction of each up/down command given to the shoulder; the elbow gets the rest |

### Safety

- Every move is clamped to the soft limits in `arm_limits.json`. A joint that starts outside its limits can move back toward the range but never farther out.
- Speed is capped per joint (10 °/s base, 6 °/s shoulder and elbow), and each target is at most 0.5 s of travel away.
- No moves are sent if any driver hasn't replied in 0.5 s (link watchdog). The window shows "ARM NOT RESPONDING".
- The arm stops on every state change, when the person is lost, and on exit.

---

## 9. Verification and testing


### Hardware testing

- **CAN bring-up:** find the CANable's port, then a read-only check in which every driver must answer the `0x31` encoder request before anything moves. `ECE_528_Tracker.py` repeats this at startup: if any joint doesn't answer within 2 s, it exits with a message to check the power, port and wiring.
- **Encoder check:** jog each joint and check that the reported angle changes by the right amount and in the right direction.
- **Driver health:** reading the position error with `0x39` at rest exposed a bad elbow driver that buzzed constantly (±0.1°). After it was replaced, the new driver held ±0.01°.
- **Sign conventions:** the replacement Z driver mirrors its coordinates, so the code gained the `coord_sign = −1` flag for that joint.

### Software testing

- **Dry run:** without `--port`, the program prints every CAN frame it would send, based on the image. This was used to check the bytes and checksums by hand; the frames in this report come from it.
- **Soft-limit calibration:** each joint was jogged to each end of its safe range, and the results were saved to `arm_limits.json`, which this program loads.
- **Detection speed:** 8.6–15 fps measured on the laptop CPU.
- **Full system:** a wrong-way / out-of-limit watchdog was used during development, and the hall endstops stop the X and Y motors at their hardware limits.



## 10. Conclusion

### Accomplished

- Real-time person tracking: YOLOv8n on the PC drives the X, Y and Z joints over CAN.
- The MKS CAN protocol written from the manual: move, read encoder, zero, checksum.
- Gear-aware unit conversion for belt and cycloidal joints, with calibrated soft limits.
- Layered safety: soft limits, speed caps, a link watchdog, and a stop on every mode change.

### Challenges and lessons

| Challenge | Lesson |
|---|---|
| The Z driver buzzed, then dropped off the bus | Measure the position error and replace bad hardware: measure a driver before you trust it |
| The replacement driver mirrored its coordinates | Never assume sign conventions; test with small moves |
| Stop-and-go motion between commands | A look-ahead target keeps the joints moving smoothly: fix jerky motion in how the motors are commanded, not only by tuning gains |
| Jittery YOLO boxes shook the arm | EMA smoothing plus a deadband |

---

## 12. Limitations and future work

`ECE_528_Tracker.py` is the streamlined version of the tracker. It deliberately leaves out several features:

| Not included | Effect |
|---|---|
| Face aiming, face recognition, hand gestures | The tracker aims at the upper body of the largest person |
| Locking on to one person | If a larger person walks in, the tracker switches to them |
| Search sweep when the target is lost | The arm stops and waits |
| Predictive lead | The arm lags a little behind fast movement |
Other possible next steps:

- Wire the Z (elbow) hall endstop.
- Command the A, B and C wrist joints, which are on the bus but not used yet.

# Abstract (English) — 2026-10-29, matches `abstract_ko.md` 2nd draft

**Title**
Stage-End Arrival Correction for Open-Loop Base Motion of Imitation-Learned Mobile Manipulation Policies

**Abstract**
Imitation-learned policies such as ACT and VLA models are increasingly extended from arm manipulation to control of the mobile base as well. These policies, however, output only base velocity commands and never check how far the base actually moved: they run open-loop. While the arm has a low-level controller that tracks the commanded joint positions, the base has no such correction layer, so a navigation segment ends with residual over-rotation or over- or under-shoot rather than a precise stop at the target pose. On a real caster-supported differential-drive base we observed a control-rate mismatch between demonstration recording and execution, command latency, and caster effects that make the same command yield different rotations depending on the preceding motion; small rotation commands often spin the wheels without turning the body, so wheel odometry alone cannot observe this error.

We add an algorithmic layer inside the policy execution loop that leaves motion execution to the learned policy and closes only the arrival error at the end of a navigation stage. An arrival gate first detects, per axis, the moment the integrated wheel odometry enters the end-point band of the demonstrations (mean ± 1σ), cuts the policy's base command, and hands base control to a corrector from that tick on (the arm stays under the policy). The target pose is defined by a single RGB-D reference image captured at the target. Because feature-based registration fails at the stop position in our laboratory scene of a white desk and plain walls, we segment the task object, a tube rack, by its height above the desk plane and its darkness, and estimate the remaining rotation error from the direction of the rack's bottom edge in the image projected onto the desk plane. The correction repeats a rotation stopped by wheel-odometry count followed by re-measurement at rest, which avoids caster-induced body lag and low-speed instability, and stops when the error is within a 1° tolerance or grows with a sign flip.

We applied the layer to the first navigation stage, about 90° of rotation and 1.6 m of travel, of an 11-stage laboratory task on a Trossen Mobile AI platform in 21 real-robot trials. The heading error at the policy's own stop averaged 5.80° (2.21–9.83°) and was never within 1°; after correction it averaged 0.55° (max 1.13°), with 20 of 21 trials within 1°. Correction took a median of 3 rotations and 7.0 s. This shows that a simple correction layer raises the stage-end arrival accuracy of an imitation-learned policy without retraining it.

**Keywords**: mobile manipulation, imitation learning, ACT, open-loop control, arrival correction, RGB-D pose estimation

---
Sources and caveats: see the memo in `abstract_ko.md` (heading error is measured by the same cam_high rack estimate used for correction; no independent measurement yet; forward error measured but not closed).

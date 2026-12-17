# Two-minute video script

About 310 spoken words, which is two minutes at a calm pace. Each block names the picture to show. Figures are in `figures/`; other pictures are already in the repository.

| Time | Show | Say |
|---|---|---|
| 0:00 to 0:15 | A real meteorite scan next to its published structure with "R = ?" marked (`figures/dataset_overview.png` on `main`, or a frame from field 02) | "An atomic force microscope with a carbon monoxide tip can image a single molecule from a meteorite. The carbon rings are easy to see. The small side groups are not, and they decide what the molecule is. That is challenge 1.4." |
| 0:15 to 0:35 | Pipeline: scan, simulate candidates, fit, rank, difference map, confidence | "We do not read atoms off the picture. We propose candidates, simulate what the microscope would see for each one, fit pose and tip height, and keep what explains the data. We built the whole chain: registered real stacks, 23,800 simulated stacks, a 192-molecule library, and a confidence that is tested on known molecules." |
| 0:35 to 0:55 | Peter's `results/real_validation.png` | "On real scans this finds the core, and it finds halogens on 30 of 30 frames. But for small groups it fails: carbonyl against ether is at chance. Swapping a side group changes the whole-image match by one percent, less than the uncertainty of our own 3D models." |
| 0:55 to 1:10 | `fig5_relaxation_real_controls.png` | "We tested the obvious fix, relaxing each molecule on the metal surface. On fifteen known molecules the match did not move. The score was the problem, not the geometry." |
| 1:10 to 1:35 | `fig1_accuracy.png`, then `fig3_height_value.png` | "So we score the side group locally, at its own site, across all tip heights. Trained on 21,000 matched simulations, a small network names eight side groups at 95 percent on ring systems it has never seen. The height stack alone is worth fourteen points: each group has its own curve of signal against height." |
| 1:35 to 1:50 | `fig4_height_fingerprint.png`, then `fig6_real_h2pc_controls.png` | "Close to the molecule, the signal orders the groups by how far they stick out. Farther away, by their size. And a first check on real scans: on a known molecule with no side groups, the model calls 87 percent of the bare sites correctly in the close frames, and every confident call is right." |
| 1:50 to 2:00 | One line of text: "Core: yes. Halogen: yes. Side groups: 95 % in simulation, first real control passed, real side groups next. Unknown fields: undecided, and we say so." | "We report what we can defend. Cores and halogens on real data, side groups in simulation with calibrated abstention, and for the unknown meteorite molecules an honest 'undecided'. Thank you." |

Notes for recording:
- Say "in simulation" every time the 95 percent is mentioned.
- The real-scan sentence describes a negative control (a molecule without side groups). Do not shorten it to "87 percent on real data".
- Keep text on slides at 24 points or larger so it is readable in the video.

# Autonomous Vehicle Perception

A continuously evolving collection of computer vision experiments, implementations, and learning resources focused on autonomous vehicle perception.

This repository documents my hands-on journey of learning and experimenting with computer vision techniques used in autonomous driving. It starts with basic vehicle detection and tracking and gradually moves towards more advanced perception tasks.

Rather than presenting this as a finished system, I intend to keep it as an honest record of what I build, test, learn, improve, and sometimes get wrong along the way.

## Current Focus

My current experiments mainly focus on:

- Vehicle detection using YOLO.
- Multi-object tracking and vehicle identity preservation.
- Vehicle counting and trajectory visualization.
- Vehicle speed estimation using perspective transformation.
- Handling occlusion and ID switches.
- Improving speed estimation stability using Kalman filtering.
- Comparing different tracking algorithms.

## Tech Stack

| Technology         | Purpose                                          |
| ------------------ | ------------------------------------------------ |
| Python             | Core programming language                        |
| OpenCV             | Image and video processing                       |
| YOLO (Ultralytics) | Object detection                                 |
| ByteTrack          | Multi-object tracking                            |
| BoT-SORT           | Multi-object tracking with appearance-based ReID |
| Kalman Filter      | Motion prediction and estimation smoothing       |
| Supervision        | Tracking and computer vision utilities           |
| NumPy              | Numerical operations                             |

## Repository Structure

```text
Autonomous-Vehicle-Perception/
│
├── car_counter.py
├── car_motionTracker.py
├── car_motionTracker2.py
├── velocity.py
├── velocity_v2.py
├── velocity_v3.py
├── demo.py
├── demo2.py
├── sort.py
├── custom_botsort.yaml
├── yolo_webcam.py
│
└── README.md
```

The scripts are individual experiments and implementations. They may use different approaches to explore the same or related perception problems.

## Experiments and Progress

### 1. Vehicle Detection and Tracking

Started with vehicle detection and multi-object tracking using YOLO, OpenCV, and tracking algorithms.

Explored:

- Detecting vehicles in video footage.
- Assigning and maintaining tracking IDs.
- Visualizing vehicle trajectories.
- Counting vehicles using a virtual counting line.
- Understanding tracking failures and ID switches.

### 2. Vehicle Speed Estimation

Extended the tracking pipeline to estimate vehicle speed using perspective transformation and displacement over time.

The experiments gradually evolved through different tracking and estimation approaches.

| Script           | Approach                               | Main focus                                                  |
| ---------------- | -------------------------------------- | ----------------------------------------------------------- |
| `velocity.py`    | YOLO + ByteTrack                       | Initial speed estimation using perspective transformation   |
| `velocity_v2.py` | YOLO + ByteTrack + Kalman Filter       | Improving motion estimation and reducing noisy speed values |
| `velocity_v3.py` | YOLO + BoT-SORT + ReID + Kalman Filter | Exploring better identity preservation during occlusion     |

Each version builds on the previous experiment. The goal is to understand how different components affect tracking consistency and speed estimation.

**Note:** The current speed estimates are experimental. Reliable real-world speed measurements require proper camera calibration, road-plane measurements, and validation against known vehicle speeds.

## What's Next?

This repository will continue to grow as I explore more areas of autonomous vehicle perception.

Some of the areas I want to work on:

- [ ] Improve vehicle tracking and reduce ID switches.
- [ ] Validate speed estimation with calibrated road measurements.
- [ ] Lane detection and road segmentation.
- [ ] Vehicle distance estimation.
- [ ] Monocular depth estimation.
- [ ] 3D scene understanding and reconstruction.
- [ ] Bird's-Eye View (BEV) representation.
- [ ] Visual Odometry and SLAM.
- [ ] Integrating different perception modules into a more complete pipeline.

These are learning goals, not features that are already implemented.

## Learning Resources

Some of the tools and projects I use or explore:

- [Ultralytics Documentation](https://docs.ultralytics.com/)
- [Roboflow Supervision](https://supervision.roboflow.com/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT)

## About This Repository

This is a personal learning and experimentation repository. I will keep updating it as I explore new algorithms, implement different approaches, compare results, and improve my understanding of autonomous vehicle perception.

The objective is not just to make things work, but to understand why they work, where they fail, and how they can be improved.

**From basic detection to advanced perception — one experiment at a time.**

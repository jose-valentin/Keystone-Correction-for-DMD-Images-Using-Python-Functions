# Keystone correction for DMD projector images

Python and OpenCV code for a university research project (UPRM, course Undergraduate research project at UPRM, advised by Dr. Venkataramani Kumar).
The goal is to find a projected image (or a page) in a camera photo, find its four corners, and
straighten it with a perspective transform. This is the keystone distortion problem for DMD
(Digital Micromirror Device) projectors.

This is a work in progress. Right now the code finds the four corners and straightens the
shape. Finding the projector angles (yaw, pitch) from the corners is the next step.

## Download the Windows dashboard

Go to the [Releases page](https://github.com/jose-valentin/Keystone-Correction-for-DMD-Images-Using-Python-Functions/releases) and download `KeystoneDashboard.exe`. No Python needed. Windows may show a SmartScreen warning because the exe is not signed: click More info, then Run anyway.

Note: the v0.1 exe on the Releases page was built before the new detector was added to the dashboard, so it only has the page finder. Build it yourself to get the projected frame option.

To build it yourself, install Python from python.org and run `build_exe.bat`. The exe ends up in the `dist` folder.

## What is in here

| File | What it does |
| --- | --- |
| `find_page_simple.py` | The corner finder. Tries many brightness cutoffs on each color channel, keeps every 4 sided shape, and picks the one closest to square. |
| `correct_keystone.py` | Corner ordering, perspective transform, and helpers for matching corners to the true ones. |
| `demo_simple.py` | One photo in, a picture out with the found corners and the straightened result. |
| `sim.py` | Simulated projector test. Makes a distorted "photo" with known corners and checks the finder. |
| `find_page.py` | An earlier, more complex finder (kept for comparison). |
| `test_find_page.py` | Tests on 200 synthetic scenes. |
| `evaluate_smartdoc.py` | Tests on real photos from the SmartDoc dataset. |
| `make_figures.py` | Helpers that draw the steps of the finder. |
| `dashboard.py` | Simple Windows window (Tkinter). Open a photo, see the found screen and the straightened result, save the pictures. The Find choice picks the new projected frame detector (`projection_corners.py`, markers or white frame) or the original page finder. |
| `analysis.py` | The functions behind the dashboard (no window code). |
| `make_calibration_image.py` | Makes the plain white calibration frame with colored corner squares to project and photograph. |
| `projection_corners.py` | The newer detector. Marker mode (four ArUco markers) and no-marker mode (white calibration frame). Settings are tuned on a development split, see below. |
| `marker_frame.png` | The marker frame to project for marker mode. |
| `camera_calibration/` | Phone lens calibration with a ChArUco board (`calibrate_camera.py`), the result (`camera_calibration.json`) and a before and after picture. |
| `simulation_tests/` | Scripts, results and examples of the simulated tests. The scripts have file paths from the computer they were run on, so edit the paths before running them. They also need the video699 recordings as backgrounds. |

## How to run

```
pip install -r requirements.txt
python3 sim.py
python3 test_find_page.py
python3 demo_simple.py <photo> out.png
```

`sim.py` needs no photos. On the simulated projector frame the found corners are within about
1.5 pixels of the true ones.

## Results so far

- Synthetic scenes (200, 1920 by 1080, not real photos): the rectangle score finder found the
  corners within 10 px in 188 of 200. A plain Otsu threshold baseline got 11 of 200.
- Real photos (SmartDoc 2015 Challenge 1, a subset of 752 photos): `find_page_simple.py` found
  the corners within 10 px of the true ones in 505 of 752 (67.2%).

The finder is not reliable on every photo yet.

## Simulated projection tests

No real projector was available during the semester, so the newer detector was tested on
simulated images. Each image is a real lecture room photo (from the video699 recordings) with the
original screen smoothed out and a projected pattern warped in, with a simple light model, blur,
grain and JPEG compression. The true corners are known exactly. A result counts as correct when
the worst corner is within 2% of the screen diagonal.

- Basic test (150 images, three light levels): marker mode 149 of 150, white frame (no markers) 148 of 150.
- Tuning: the settings were chosen on one half of the recordings and checked once on the other half
  (100 images per row). For example, 130 px wide projections with the white frame went from 0 correct
  and 82 wrong to 100 correct and 0 wrong. Screens cut off by the photo edge now give no answer
  instead of a wrong one.
- Weak spots that remain: very small projections (60 to 90 px wide) and strong keystone with markers.

These are simulations only. Neither mode has been tested on a real projection yet, and the wall
yaw and pitch are not estimated.

## Datasets

The photos are not in this repo. SmartDoc 2015 Challenge 1 (Burie, Chazalon, Coustaty,
Eskenazi, Luqman, Mehri, Nayef, Ogier, Prum, Rusinol) is licensed CC BY 4.0. Download it from
the ICDAR 2015 SmartDoc challenge page and point `evaluate_smartdoc.py` at the folder.

## Sources

Where an idea comes from a public source it is named at the top of the file, and each file says
whether the code was ported directly or adapted with changes.

- OpenCV `squares.py` sample: https://github.com/opencv/opencv/blob/4.x/samples/python/squares.py
- PyImageSearch four point transform: https://pyimagesearch.com/2014/08/25/4-point-opencv-getperspective-transform-example/

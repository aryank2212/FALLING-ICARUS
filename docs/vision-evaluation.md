# Camera evaluation

Measured 2026-12-24. Sections 1 to 3 use real photos, section 4 is a simulation. They answer different questions and
must not be added up. No photo taken by a SKYWATCH node has been evaluated yet.

Reproduce: `skywatch vision-eval --photos /tmp/photos` (downloads about 400 MB, delete the folder afterwards) and
`python -m skywatch.eval.camera_bench 201 202 203 204 205 206 207 208 209`.

**Data and licences.** Open Images V7, test split: annotations by Google LLC, CC BY 4.0; images listed as CC BY 2.0.
Nothing from it is stored in this repository. RF-DETR Nano code and weights are Apache-2.0 (the XL and 2XL models are
not, and cannot be selected). YuNet is MIT. RF-DETR was trained on COCO, which also comes from Flickr, so a few photos may
be known to it.

## 1. Finding aircraft in real photos

Photos reduced to 640 px and compressed like a node's. RF-DETR Nano, threshold 0.4.

| photo shows | photos | reported as aircraft | reported as bird |
|---|---|---|---|
| airplane | 150 | **98.0%** | 0% |
| helicopter | 80 | **42.5%** | 0% |
| bird | 120 | 0% | 95.8% |
| none of these | 150 | 0.7% | 4.7% |

Most of these aircraft are large in the picture. Overhead they are not, hence section 2. Drones were not tested.

## 2. How small may an aircraft be? (real aircraft, artificial distance)

Twelve real airplane photos with plain sky around the aircraft, shrunk onto a 1280 x 720 sky of the same colour, at three
random places each (36 pictures per row). A clean sky is the easy case.

| aircraft width | whole frame only | with tiles (used) |
|---|---|---|
| 6 px | 0% | 28% |
| 10 px | 0% | **72%** |
| 16 px | 6% | **94%** |
| 24 px | 36% | 100% |
| 36 px | 83% | 97% |
| 56 px | 86% | 100% |

Around 10 px it is close to a coin toss: with a harder paste edge, at a spot between tiles, 5 of 12 were found (11 of 12 at 16 px).

What that means for a camera with a 66 degree lens and 1920 px across: an airliner (35 m) is 16 px wide at 3.2 km and 10 px
at 5.2 km; a light aircraft (11 m) at 1.0 km and 1.6 km. A narrower lens reaches proportionally further.

Time on 4 CPU cores: 0.4 s for 640 x 360, 1.5 s for 1280 x 720, 3.6 s for 1920 x 1080.

## 3. Blurring faces in real photos

712 labelled faces in 400 photos. A face counts as covered when at least 60% of its box is blurred. The settings were
chosen on 300 photos of the validation split. Two candidate settings were scored on the test split and the one with less
unnecessary blur was kept.

| | before | now |
|---|---|---|
| faces covered | 88.3% | **94.8%** |
| photos with every face covered | 82.8% | **92.2%** |
| area blurred outside labelled faces | 9.2% | 13.9% |
| the same, in 150 photos without labelled faces, aircraft or birds | 1.1% | 5.5% |

What changed: a half-size pass finds faces that fill the picture, the score limits are lower, and two detections of one
face are joined instead of dropping one. The price is more unnecessary blur. About one face in twenty is still missed.

## 4. Does a camera improve matching? (simulation)

Nine synthetic scenarios (seeds 201 to 209) with simulated cameras: 1246 sounds, 789 of them from aircraft with ADS-B and
97 from aircraft without. The simulated detector follows section 2, the pointing is 2 degrees off and 40% of
frames are in cloud, unless stated otherwise.

| | right aircraft named (of 789) | flagged unknown correctly (of 97) | source in view | frames with an aircraft found |
|---|---|---|---|---|
| sound only | 675 | 68 | | |
| fixed camera, random direction | 674 | 69 | 98 | 73 |
| always aimed near the source (not realistic) | 679 | 71 | 865 | 196 |
| the same, always overcast | 674 | 68 | 857 | 23 |
| the same, knocked 25 degrees askew | 674 | 69 | 434 | 130 |

**A fixed phone camera does not measurably improve overall matching.** The source is in view about one time in nine, and then
usually too far away to be found. Bad cameras do no measurable harm either. The camera is useful as a check on a single
event: an aircraft seen where ADS-B says it should be, or one seen where ADS-B has nothing.

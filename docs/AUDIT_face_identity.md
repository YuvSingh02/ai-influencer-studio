# Face identity audit (Dec 10, 2026)

Tool: `v3/face_audit.py`. Score = SFace cosine (OpenCV) between each image's face and Mira's original reference faces
(design G + v1 dataset). **≥ 0.363 = same person**, ≥ 0.50 = strong match.

| Set | Images with a face | Mean | Min | Same person | Within-set consistency |
|---|---|---|---|---|---|
| v1 training set | 37 | 0.56 | 0.43 | 100 % | 0.59 |
| v2 training set | 40 | 0.49 | 0.45 | 100 % | 0.55 |
| v3 training set (dataset_v3b) | 67 | 0.33 | 0.21 | 24 % | 0.55 |
| Carousel post1 (old town) | 6 | 0.27 | 0.15 | 0 % | 0.37 |
| Carousel post2 (cliff beach) | 4 | 0.27 | 0.23 | 0 % | 0.48 |
| Carousel post3 (garden) | 4 | 0.26 | 0.19 | 0 % | 0.51 |
| Carousel post4 (sunset) | 5 | 0.30 | 0.23 | 0 % | 0.56 |
| v4 catalog try-on (FASHN) | 20 | 0.26 | 0.12 | 5 % | 0.52 |
| v4 catalog serum | 3 | 0.32 | 0.30 | 0 % | 0.73 |
| GRWM reel v1 / v2 frames | 12 / 12 | 0.20 / 0.24 | -0.04 / 0.16 | 0 % | 0.63 / 0.76 |

## What happened
- v1 and v2 hold Mira's identity (0.49–0.56).
- The v3 dataset was generated with the v2 LoRA at 0.85 plus new emotion, full-length and body prompts. Those prompts pulled the face away: only 24 % of the v3 training photos pass as Mira. The v3 LoRA learned that drifted face.
- Outputs are consistent with each other (0.37–0.76 within a set) and with the v3 set (0.42–0.56), but not with the original Mira.

## Lesson
Score every generated training photo against the **original** reference faces and reject anything below 0.40 before training. The v3 `select` step ranked by score but did not enforce a minimum.

## Fix test 1: redraw the face with another LoRA (8 photos, mean score vs Mira)
| Face pass | Mean |
|---|---|
| none (as delivered) | 0.26 |
| v2 LoRA, denoise 0.35 | 0.29 |
| v2 LoRA, denoise 0.50 | 0.31 |
| v3 LoRA, denoise 0.50 | 0.30 |
Not enough: still below 0.363 on most photos. A face pass cannot replace a correct identity in the LoRA.

## Fix plan (v3.1)
Rebuild the dataset with identity locked: v2's 40 photos (all pass) + new emotion / full-body photos made with the v2 LoRA at full strength and a v2 face pass, **keeping only photos ≥ 0.40 vs Mira**, then retrain and re-run the audit before making content.

## Real-location test (shelved)
| Version | Face gate | Background | Verdict |
|---|---|---|---|
| Edit model places her in the photo | 0/1 | repainted / invented | failed |
| Cut out + paste + harmonise | 1/3 pass | 100 % real, sharp | looks pasted (studio light) |
| + relight with edit model, restore background | 3/3 pass (0.49 / 0.45 / 0.47) | 100 % real, sharp | still looks composited; owner: shelve |

## v3.1 checkpoint gate
| Step | Mean vs approved | >= 0.45 | >= 0.47 |
|---|---|---|---|
| 1000 | 0.425 | 3/8 | 0/8 |
| 1500 | 0.415 | 2/8 | 2/8 |
| 2000 | 0.457 | 5/8 | 3/8 |

Rule (mean >= 0.47 and 6/8 >= 0.47) not met at 2000 -> v3.1 not used; content uses the v2 recipe + gate (mean 0.472).

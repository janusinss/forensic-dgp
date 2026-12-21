# Forensic DGP — IMPLEMENTATION

Local experimental face restoration, reviewed input preparation, video face capture, and optional covering removal. Generated facial detail is an estimate; these models are not qualified for identifying people.

## Windows installer 0.3.8

Download the offline Windows installer. It includes Python, packages (`onnxruntime` included), all 10 verified models (restoration V3.4, Completion R2, upgraded ResUNetV2 V3.1 SWA covering detector, and the 5 Auto Mode ONNX models), and the bundled visible-context Filipino codebook prior (`filipino_codebook_prior_v1.npz`). Choose the folder for the full app during setup. Updates preserve saved records and prior model files. [Download page](https://forensic-dgp.pages.dev/) · [v0.3.8 release and checksum](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.8)

### What changed in 0.3.8

- **Max-Clarity Restoration & Auto Mode Pipeline (`runtime.py`, `model_worker.py`, `app.py`, `skin_tone_policy.py`, `quality.py`, `automatic_preparation.py`, `face_alignment_r1.py`, `v34_probe.py`, `cast_dehaze.py`, `scanline_cleanup.py`, `capture_worker.py`)**: Cuts single-shot CPU worker latency by `32.7%` (`17.90s → 12.05s`) via verified `verify_weights=False` single-shot opt-out while keeping `restore_canvas(..., verify_weights=True)` safe by default; adds Mask-First Sandwich pre-screening (`p50 ≥ 400 px`, `mean ≥ 0.78`, `prob ≥ 0.40`), BiSeNet semantic skin anchoring, distance-decayed full-context feathering, fail-closed `face_alpha_mask.png` verification (`lstat` regular-file + NTFS reparse-point guard + SHA-256), roll-aligned companion exclude masks, exact non-square `unpad_mask_to_native()`, `eDifFIQA-T` + ringing rollback guards, `lcd_moire_scanlines` preview/restore parity, `/face/restoration/status` binary-state safety, and `21/21` foreground capture ranking.
- **Covering Detector & Completion Clarity Refinements (`automatic_covering.py`, `completion_runtime.py`, `completion_api.py`, `static/completion.js`)**: Keeps empirically superior **V3.1 SWA + CodeFormer V3.4 + Completion R2** bit-exact (holding Kaggle K1 V3.3, K2 Big-LaMa R3, and K3 V3.5 candidates after strict gate evaluation); rescues hard clear-glasses + dark-mask bridges (`noncctv_06` `6,374 → 7,057 px`, `FIQA 0.3524 → 0.3807`) and `masked_05` (`Q 49 → 81`, `seam 2.05 → 1.27`), suppresses sub-220 px low-confidence specks (`0/37` clean-face FP), improves paired completion quality (`Q 69.63 → 74.75`, `seam 1.361 → 1.249`, `waxy 1.069 → 1.035`, `outside_mask_diff == 0`), recomputes post-projection `crop_shim` visibility, and verified **`20/20`** unseen frontal CCTV + non-CCTV faces live in Chromium with `0` console/page/HTTP errors.

### What changed in 0.3.7

- **Upgraded Covering Detector V3.1 SWA (`covering_detector_segmenter_v1.pth`, `covering_detector.py`, `completion_assets.py`, `completion_assets.json`, `COMPLETION_MODEL_CARD.md`)**: Promotes the Kaggle `2× T4` `ResUNetV2-w24` SWA checkpoint (`6.37 MiB`, `58.1 ms` CPU median, `0/37` negative false positives across `v3_validation`, `v3_test`, `20/20` review zips, and `4/4` hard-negative controls; `v3_test` Macro IoU `0.7408 → 0.8339` `+9.3 pp`, `v3_validation` `0.7591 → 0.7883` `+2.9 pp`, `masked_04` `0% → 71.1%`, `masked_05` `26.0% → 51.6%`) alongside dark-shadow & chromatic-cloth gate fixes in `automatic_covering.py`.
- **Empirical Step 1 & Step 5 Mask Completion Reliability Fixes (`completion_runtime.py`, `automatic_covering.py`, `capture_worker.py`, `completion_api.py`)**: Fixes high-riding symmetric lower-face mask alignment grazing an unmasked eyelid from falsely entering unilateral mode (eliminating lower-face grey checkerboard artifacts on patterned bandanas and false `missing_or_asymmetric_eye` vetoes), upgrades `refine_manual_mask` and `_refine_mask_p3` with eye-safe hole filling (`_fill_small_mask_holes` preserving clear-eye lens interiors inside eyeglasses rims while filling enclosed monochrome N95 voids), eliminates `#808080` matte halos in `full_background_result` when starting from isolated inputs, and adds YuNet foreground face recovery & score adoption in `capture_worker.py` so OpenCV 4.13 SCRFD never misses heavily occluded foreground subjects behind small background bystanders (verified across 10 held-out frontal masked faces: `10/10` foreground faces staged, `9/9` reconstructable faces completed with `0` vetoes and mean `Q=70.2`, `1/1` sunglasses+KN95 hard control accurately blocked at `79.2%`, and Manual Paint Parity matching Auto `Q=82`).

### What changed in 0.3.6

- **Universal Face Structure & Full-Background Review (`model_worker.py`, `app.py`, `scanline_cleanup.py`, `implementation.js`, `restoration_reference.js`)**: Replaces uncropped `2d106det.onnx` primary alignment with `SCRFD-2.5GF` + `YuNet` consensus + `1.5×` bbox-cropped `2d106det`, pre-warp `~observed` replicate fill, `16 px` feathered inverse paste, and a 3/4-yaw vertical Sim(2) guard; defaults Step 4 Review to **Show Full Background** (`Visible Face Only` toggle) with Full-BG GT metrics and cryptographic Step 5 full-context admission (`outside_mask_changed_bytes == 0`); fixes the aperiodic vertical-streak HTTP 500 crash (`spacing_native_pixels` + fail-closed JSON `invoke()`).
- **Restoration `Auto` 30-Handler Upgrade (`automatic_preparation.py`, `cast_dehaze.py`, `motion_blur.py`, `jpeg_deblocking.py`, `color_bleeding.py`, `v34_probe.py`)**: Preserves all 30 handlers (11 pixelation/mosaic + 2 spatial patch + 17 non-mosaic solvers) while fixing dark-cast/colored-haze/glare veils, motion-deblur `alpha_clean` bypass, period-coupled fine-mosaic sigma, hex-mosaic `Cr/Cb` chroma smoothing, `FBCNN_MAX_SIDE=768`, floral-headwear & staircase-aliasing guards, and `min_abs_roll=15°` alignment parity (`0` clean-portrait regressions).
- **ResUNetV2 Covering Detector, Filipino k-NN Prior v2 & Step 5 Completion `Auto` (`covering_detector.py`, `automatic_covering.py`, `completion_runtime.py`, `completion_api.py`, `completion.js`)**: Promotes the Kaggle `2× T4` trained `ResUNetV2` detector (`6.37 MiB`, `0/20` review-zip FP, `0/4` SS1–4 FP) with complementary Option 1 + `ResUNetV2` union, Lab eye-fringe snapping, and Pass-2 sunglasses-wing guard (`v3_validation` Macro IoU `0.7401 → 0.7683`, `covered_05` `0.478 → 0.871`); bundles visible-context Filipino k-NN Codebook Prior v2 + Screened Mixed Dirichlet-Neumann Poisson Illumination Mirror while keeping frozen CodeFormer V3.4 and Completion R2 weights bit-exact; adds standalone `#completion-propose` `Auto-detect` with Undo, busy-nav locks, 422 recovery into `completion-paint`, and orange mask overlay on confirm.

### What changed in 0.3.5

- **Resilient In-App Updater Overhaul (`updater.py`, `app.py`, `updater.js`, `updater.css`)**: Replaces blocking in-app updates with a 13-state single-flight `UpdateManager` supporting ETag/`304` + 300s TTL manifest caching, HTTP 206 `Range`/`If-Range` resumable downloads into private `%LOCALAPPDATA%\DGP\updater` storage, live SSE progress/speed/ETA streaming (`/app/update/events`), cooperative cancellation retaining partial bytes, verified cache reuse, and disk-space preflight.
- **Desktop Installer Handoff & Integrity Fixes**: Fixes Windows PowerShell 5.1 `/DIR=` space-splitting via JSON handoff config + Win32 `Quote-Win32Arg`, gracefully signals `ForensicDGP.exe --request-close` and waits for server PID + `Local\ForensicDGP-Desktop` mutex release before silent Inno Setup, preserves `{app}\release.json` (`commit` & `files`), captures `/LOG=` failure excerpts (`last_install_result.json`), retains verified installers on error for 0-byte retry, and eliminates fake version bumps / `SIGTERM` exit in non-desktop mode.
- **Security Hardening & Update Center UI**: Enforces hop-by-hop redirect SSRF/downgrade protection, loopback `Host` + `Origin`/`Sec-Fetch-Site` CSRF (`403`), `application/json` (`415`), `413` streaming body cap, `429` SSE cap, pre-execution SHA-256 TOCTOU re-verification, and strict CSP (`0` inline styles) alongside a zero-overlap in-flow Update Center `<dialog>`, `instance_id` restart/reconnect handshake, active-work busy guard (Picture + Video queue), 24h snooze/skip persistence, and WAI-ARIA keyboard menu.

### What changed in 0.3.4

- **Auto Mode vNext — Detection, Quality Gate & Video Burst**: SCRFD-2.5GF multi-pass face detector (`det_2.5g.onnx`), eDifFIQA-T face quality scorer (`ediffiqa_tiny_jun2024.onnx`), Step 2 upright roll alignment, and multi-frame video temporal burst fusion (`video_burst.py`).
- **Auto Mode vNext — Restoration Prep & V3.4 Fast-Path**: Directional motion-blur Wiener deconvolution (`motion_blur.py`), V3.4 residual fast-path (`v34_probe.py`) skipping redundant branches for `4.69x` median Step 2 speedup (`0` clean-portrait FP), and calibrated blur/cast/debanding refinements.
- **Auto Mode vNext — Occlusion Segmentation & Progressive Completion**: BiSeNet-R18 QDQ INT8 (`bisenet_resnet18_qdq_int8.onnx`), OFIQ FaceOcclusion QDQ INT8 (`ofiq_face_occlusion_qdq_int8.onnx`), and 2d106det 106-point face-hull clipping (`2d106det.onnx`) with adaptive seam feathering, Lab shading transfer, and 1–3 pass progressive Completion R2.
- **Full Offline ONNX + `onnxruntime` Packaging**: Pins `onnxruntime==1.29.0` and all 5 Auto Mode ONNX models (`onnx_assets.json`, `onnx_install.py`) directly inside the offline Windows installer payload with exact SHA-256 verification.

### What changed in 0.3.3

- **Step 2 Uniform Auto Blur overhaul (Policy A1 + A2)**: All 10 Step 2 pixelation/mosaic routes plus `face_gaussian` now apply calibrated uniform whole-crop Gaussian smoothing across `100%` of the selected crop sent to frozen CodeFormer V3.4 (`derived-native.png`, `uniform_crop_smoothing=True`) while retaining full-frame localization provenance (`full-image-pixelation-mask.png`, `full-image-smoothed.png`), eliminating missed eye/brow mosaic holes and sharp hair-surround domain mismatch (`automatic_preparation.py`, `app.py`, `implementation.js?v=50`, `implementation.html`).
- **Surround-matched degraded face patches & hardened `protect_auto`**: Keeps conditioned degraded face patches bit-exact inside the face mask while surround-matching sharp exteriors (`surround_matched_after_conditioning=True`), reuses the single 8x8-aligned FBCNN output in `mixed_jpeg_mosaic`, and hardens `blur_match.py` to soften narrow sharp exterior ruler-tick strips without re-blurring already-matched tiles, while preserving `0` false-positive blur on clean portraits and non-blur JPEG/noise/cast/scanline inputs.

### What changed in 0.3.2

- **Restoring Auto Mode (Steps 1–3) overhaul**: Hardens automatic crop framing, artifact detection, and multi-stage preparation routing across Picture and Video flows (`automatic_preparation.py`, `capture_api.py`, `capture_worker.py`, `cast_dehaze.py`, `macroblock_deblocking.py`, `noise_denoise.py`, `scanline_cleanup.py`, `deringing.py`, `antialiasing.py`, `color_bleeding.py`, `irregular_mosaic.py`, `perspective_mosaic.py`, `softened_grid.py`, `tiny_grid.py`, `app.py`, `implementation.js`).
- **Face Mask & Completion Auto Mode (Steps 4–5) overhaul**: Upgrades automatic face-covering detection, guided mask review, and completion workflow handoff (`automatic_covering.py`, `completion_api.py`, `completion_runtime.py`, `completion.js`, `implementation.html`, `test_completion_ui_flow.cjs`).
- **65-sample real-world internet stress suite & CPU reliability**: Validated against a 65-sample real-world stress suite with OpenBLAS and cold-start CPU reliability fixes while keeping Frozen CodeFormer V3.4 and Completion R2 weights bit-exact and untouched.

### What changed in 0.3.1

- **Smart Auto Blur overhaul & Auto button routing fixes**: Upgrades automatic face-blur detection and surrounding-blur matching (`blur_match.py`, `automatic_preparation.py`, `scanline_cleanup.py`) and fixes Auto button routing, crop handling, and preparation UI reporting across Picture and Video flows (`app.py`, `capture_worker.py`, `implementation.js`, `implementation.html`).

### What changed in 0.3.0

- **Degraded face-patch restoration (Step 2)**: Fixes false DCT stripping of coarse mosaic, posterized, and block-noise face patches; adds masked multi-pixel block-noise smoothing, wide-scale posterized chroma-blotch homogenization, exterior-referenced shadow/haze veil removal, and straight-row mid-forehead paste-seam detection while preserving `>=512px` JPEG DCT and clean-color privacy mosaics.
- **Calibrated Step 1 auto-crop (`AUTO_CROP_MARGIN_RATIO = 0.32`)**: Preserves full head crown and natural FFHQ proportions across Picture and Video Step 1 auto-crops (`-15%` calibrated framing) without shrinking coarse mosaics.
- **Hardened Auto button**: Eliminates warm clean-portrait color-cast and Q95+ `macroblock_hevc` false positives (`CAST_D_MIN = 26.5`, `dc <= 10` guard), catches heavy milky haze veils, enables FBCNN up to `768px` for heavy JPEGs (`dc >= 45`), and adds explicit Auto UI summary labels (`implementation.js?v=47`, `capture.js?v=21`).
- **Pre-Conditioned Frozen CodeFormer V3.4 (`preconditioned_v34_codeformer`)**: Promotes the winning single-pass V3.4 restoration model (frozen official `codeformer.pth` + `8.65 MiB` `v34_precond_modules.npz`, 859 frozen tensors total, ~`6.46s` CPU per crop) with adaptive fidelity `w_pred`, photometric correction, NAFNet pre-conditioning, MaskedAdaIN, and bit-exact neutral-128 preservation.

## Developer batch installation

1. Download [install.bat](https://raw.githubusercontent.com/janusinss/forensic-dgp/IMPLEMENTATION/install.bat) into an empty folder. Save the actual file, not the GitHub HTML page.
2. Run `install.bat`. No Git, existing Python, administrator access, or complete repository download is required.
3. Run the `start.bat` created beside it. Keep the application terminal open; press Ctrl+C to stop.

The installer resolves the latest **IMPLEMENTATION** commit once and downloads that exact version. It prints the installed revision. The managed app lives under `%LOCALAPPDATA%\DGP\app`; an existing unrelated source checkout is not overwritten. If a different `start.bat` already exists beside the download, it is preserved; use the launcher path printed by setup.

Requirements: 64-bit Windows, internet access for setup, at least 2.5 GiB available RAM for processing, and sufficient disk space for Python dependencies, approximately 720 MiB of model files, retained app versions and your saved records. A GPU is not required.

## Update and installation behavior

Close the managed app and rerun `install.bat` to install the current published UI, flow and fixes. `start.bat` starts the last successfully installed version without an online update check. The installer cannot retrieve unpublished local edits.

- Source files are checked against the exact GitHub commit tree; model files retain their complete size/SHA-256 checks. This trusts GitHub HTTPS and the repository; it is not a separately signed release.
- New code is staged in a separate version directory. The active-version pointer changes only after dependency, asset and application import checks pass. The prior version and saved records remain available if setup fails.
- Dependencies use the pinned uv installer, its package cache and CPU-only PyTorch. An unchanged dependency fingerprint reuses its environment across UI-only updates. A changed dependency manifest creates a separate environment. The isolated capture runtime skips package installation when its exact versions and detector pass verification.
- Verified model files are shared across app versions rather than downloaded for every update. Mismatched models or edited managed source files are refused and preserved for inspection.
- A shared managed-app lock prevents concurrent setup or updating a running managed app. Setup does not kill processes or occupied ports. Previous versions and failed staging files are retained; no automatic evidence deletion occurs.

Package installation is pinned at the direct-dependency level; transitive dependencies are not a complete hash-locked supply chain. First setup needs the network. Repeated setup may still need it to check the branch or obtain missing packages; launching an already installed app is local.

## Input and review

Choose **Picture** to upload one PNG/JPEG face image, or **Video** for an uploaded clip, webcam or LAN RTSP camera. A chosen video file opens automatically. Native playback controls support Space play/pause and a separate 0.25×–4× speed selector.

Picture scans the upload with YuNet and selects **Face 1** when a crop is available. Faces are numbered from left to right. **Picture crop** lets you preview another detected face or keep the full picture. When no face is detected, you can use the full picture or upload a close-up. Before/After metrics refer to the chosen crop. The review ZIP retains the original upload and crop coordinates.

Freeze a frame to scan it locally. The numbered boxes mark the detected faces in the original frame. Selecting a box gives you a slightly wider crop that you can adjust before review. You can also drag on the preview or press Enter to create a manual crop. Arrow keys move it, and Shift+arrow keys resize it. **Full frame crop** returns to the entire frame while keeping the selection. **Use this face** sends the selected rectangular crop directly to Settings.

The capture scanner bundles the MIT-licensed YuNet 2023mar model from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). It scans the selected frame when frozen. Small, blurred, or obstructed faces can still require a manual crop.

Switching Picture/Video or leaving Capture pauses an opened local video while preserving its source, position, speed, and crop selection. **Resume video** continues from the frozen frame. Explicit Stop, file/source replacement, and page unload release it. Leaving capture releases live webcam and RTSP sources.

After uploading a picture, select **Continue**. Settings lists **Auto**, **Manual**, and **Off** in that order. **Auto** is selected by default. It checks the full picture or frozen frame for strong horizontal scanlines, then for pixelation. For scanlines, Auto suppresses the repeating frequency and applies masked ELA comb cleanup and left-edge chroma suppression without blurring crisp background texture. For pixelation, it maps the block regions, fills narrow gaps supported by repeated edges, and compares 2.5, 3.0, and 3.5 px of smoothing using remaining block edges and retained detail. It uses 3.0 px when there is too little evidence to choose another strength. Where the full-source check does not modify the selected crop, Auto can check the face for block patterns or use Protect + Auto-match when the face is measurably blurrier than its surroundings. Otherwise it restores the crop directly.

Auto runs the restoration model once per crop. The result shows the preparation used. Full-source scanline cleanup or pixelation smoothing also offers a separate full-size prepared PNG. These experimental routes improve the appearance of some inputs. Detection, region boundaries, and the chosen strength are estimates. **Manual** lets Picture users bypass preparation or mark regions. **Off** returns the resized original.

If the regional scan finds no supported grid, Auto tests rotation corrections from −33° to +33° in 3° steps. It can refine promising angles by 1°. It maps a supported mask back to the original image and applies 3.0 px smoothing within that mask. This experimental fallback covers some tilted mosaics in pictures and frozen frames.

For pictures and frozen frames where the existing grid mask covers less than 8% of the source, Auto can test for a perspective-warped mosaic. It requires agreement across overlapping windows on two nonorthogonal seam directions, flat cell interiors, and sufficient colour variation. Auto uses the perspective mask when it covers at least 4% of the source and more than doubles the existing coverage. The mask and smoothing stay in source coordinates.

Auto also looks for a concentration of small, bounded, nearly flat cells with a diverse palette. This irregular mosaic route uses the same coverage checks and can locate some nonrectangular pixelation patterns. Where both tests qualify, Auto uses the larger supported mask.

When a rectangular or tilted grid and a separate irregular region both qualify, Auto preserves the first preparation and adds smoothing only inside the supported irregular region outside it. The review archive contains the combined mask and the added irregular-region mask.

When horizontal scanlines and a supported rectangular mosaic coexist, Auto checks whether the scanline pattern can be explained by a shared row offset. If correction removes the scanline signal, Auto reassesses the mosaic and chooses the lightest local smoothing that reduces its grid score while retaining at least 85% of the measured detail signal. Scanline-only inputs continue through the existing scanline preparation.

If neither grid scan finds a region, Auto can flag repeating softened seams. When that mask overlaps the selected crop and no other preparation applies, Auto runs direct restoration. The evidence ZIP includes the suspected mask. This avoids additional Gaussian smoothing when the grid edges are already soft.

For a native crop between 32 and 47 px on both axes, Auto can smooth a strong grid when overlapping windows agree on the block spacing. The evidence ZIP retains the crop mask. This route uses the same 3.0 px reference-scale strength as the rotation fallback and scales it to the native crop.

For a heavily quantized JPEG with strong native 8 px seams on both axes, Auto can use the RGB FBCNN deblocker before V2. The prepared image is available in the result. This route uses native crops from 96 to 384 px and requires the pinned `fbcnn_color.pth` in the implementation model directory. The worker verifies the checkpoint and the result must reduce the seam signal on both axes. Inputs outside those conditions use the other Auto routes. The [authors' release](https://github.com/jiaxi-jiang/FBCNN/releases/tag/v1.0) provides the checkpoint.

On Picture uploads with a strongly supported 4 px mosaic and independent 8 px JPEG seams outside it, Auto can use 1 px smoothing in the mosaic and a 35% FBCNN blend elsewhere. It applies FBCNN at the full JPEG's native origin before extracting the selected crop. Auto uses the combined result when the exterior seam signal falls by at least 20% on both axes and the mean non-seam edge signal retains at least 90% of its original value. Other cases continue through the existing preparation routes. V2 runs once for the selected crop.

For non-flat 8 × 8 or 16 × 16 DCT macroblocking across PNG uploads, EXIF-rotated or low-DC JPEGs, frozen video/webcam/RTSP crops, out-of-range dimensions, or small localized DCT patches, Auto disambiguates genuine DCT blocks from flat privacy mosaics (`is_dct_macroblocking_patch`) and routes the selected crop to adaptive macroblock deblocking (`macroblock_fbcnn` with pinned `fbcnn_color.pth` for 8 × 8 blocks on 96–384 px crops, or `macroblock_hevc` boundary deblocking for 16 × 16 hierarchical grids and out-of-range sizes) with `macroblock-mask.png` saved in the evidence archive.

When no privacy mosaic, softened mosaic, or `protect_auto` blur protection applies, Auto evaluates photometric/noise and spatial refiners sequentially in fixed order: native YCrCb Immerkær noise denoising (`noise_denoise`, `noise-denoise-mask.png`) and tightened color-cast / dark-channel haze correction (`color_cast_balance`, `haze_dehaze`, `cast_dehaze`, `cast-dehaze-mask.png`) before macroblock deblocking, followed by per-crop spatial comb cleanup (`spatial_comb`, `spatial-comb-cleaned.png`, skipped when full-frame `scanline_cleanup` already ran), edge deringing (`edge_deringing`, `deringing-halo-mask.png`), quantized gradient debanding with sub-LSB Bayer 8 × 8 dither (`gradient_debanding`, `debanding-mask.png`), structure-tensor tangent anti-aliasing (`tangent_antialiasing`, `antialiasing-edge-mask.png`), and luma-guided Cr/Cb chroma debleeding (`chroma_debleeding`, `color-bleeding-mask.png`). Each stage updates the crop only if its artifact and detail-retention gates pass; applying two or more stages emits `compound_artifact_preparation` with ordered `stages`/`applied_stages` and `stage_reports` in `automatic-decision.json` and `processing.json`.

In reviewed preparation, green-only **Auto-match surrounding blur** measures reliable edges across the full upload, including protected areas, and adds blur to sharper areas outside green. With this matching option off or blue marks present, **Manual blur strength** sets the radius. Green takes priority. Select **Continue** on the preparation preview to use it for restoration. Generated appearance can change.

After freezing a video, webcam, or RTSP frame, select one face or click **Add all** for up to 12 faces. **Use this face** or **Use these faces** opens Settings directly. Settings shows the selected crops and one shared **Auto**, **Manual**, or **Off** choice, with **Auto** selected by default. Video **Auto** reuses preparation of the verified frozen frame across the selected crops and offers one shared full-frame PNG when full-frame preparation is applied. Video capture skips manual preparation. In Restore, the app processes the selected faces in order, one at a time.

In Restore, choose a numbered face button to see that face’s **Before** and **After** images. Each image has **Download PNG** and **Enlarge** controls. When review files are requested, **Download ZIP** appears beside the After image. Edge variation and estimated noise appear below the pair. Add a clean 256 × 256 PNG or JPEG for that face if it matches the pose and crop. The app compares the resized original and result to the supplied reference using MAE and PSNR over the observed crop area. Without a reference, the panel displays **Ground truth unavailable**. Switching faces keeps each reference and its scores with the corresponding result.

Optional removal review uses **Trained CodeFormer Completion R2** after the picture result, including when restoration was Off. Paint only the covering orange, inspect it, confirm the two statements and generate. Pixels outside the reviewed area are copied exactly from the supplied prepared/restored canvas; an empty selection skips completion. Hidden features remain guesses. Preserve the original, masks and review ZIP when assessing a result.

R2 has its own `codeformer_completion_r2.pth` file. Updating preserves existing R1 files and saved records. Missing or changed R2 weights refuse completion instead of silently using R1. Restoration and the optional covering detector are unchanged; the guided editor continues to use manual covering selection.

## Launch and troubleshooting

`start.bat --port 0` selects an available loopback port. `--no-browser` prints the URL without opening a tab. If a port is occupied, setup/start reports it instead of opening another app's UI.

| Problem | Recovery |
| --- | --- |
| Old interface after update | Stop the older app, rerun the new installer, then run the managed launcher printed by setup. Compare its printed commit. |
| Setup or network failure | Read the error and rerun setup. The active pointer is not promoted on failure. |
| Model or managed code differs | Keep the reported file. Move only the identified mismatched version/file aside for inspection before retrying. |
| Capture session is full | Stop and restart the app; saved capture records remain on disk. |
| Browser permission or RTSP failure | Use a local video file or explicitly reconnect the camera. Do not put camera credentials in the URL. |

Managed models are in `%LOCALAPPDATA%\DGP\app\data\models`. Saved request records are in `data\scratch\implementation_requests`, `data\scratch\completion_requests` and `data\scratch\capture_requests`. Downloaded ZIPs contain image data. Existing source-checkout records are left where they were; updates do not import or delete them automatically.

## Developers and existing source checkouts

The default installer always installs/updates the managed app. To work on an extracted or Git checkout deliberately:

```powershell
git pull --ff-only origin IMPLEMENTATION
.\install.bat --source --no-pause
.\start.bat --source
```

Save local source changes before pulling. The source path keeps its own environment record and checkout-local models/records. `start.bat --source --verify-only` checks that installation without starting a server. Standalone users need a newly downloaded installer once to get this updater; an older batch file cannot update itself automatically.

Python asset verification remains available through `implementation.setup_models --verify-only` and `implementation.completion_install --verify-only` with the installation's Python. Completion assets can be staged from exact verified local files using `--local-r2` and `--local-detector`; consult the module's `--help`. Keep historical R1 files as R1; renaming another checkpoint does not pass the exact R2 size, file hash and logical-state checks.

## Model information and licenses

See [MODEL_CARD.md](MODEL_CARD.md) and [COMPLETION_MODEL_CARD.md](COMPLETION_MODEL_CARD.md) for fingerprints, provenance and limits. The app uses adaptations of S-Lab CodeFormer under **non-commercial terms**. Retain the [restoration license](third_party/codeformer/LICENSE), [restoration notices](third_party/codeformer/NOTICE.md), [completion license](third_party/codeformer_completion/LICENSE) and [completion notices](third_party/codeformer_completion/NOTICE.md). Training datasets are not distributed.

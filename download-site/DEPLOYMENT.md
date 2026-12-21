# Cloudflare Pages deployment

## Current 0.3.8 offline preview

Published December 21, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment a1500e1c](https://a1500e1c.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.8)
references `ForensicDGP_Setup-0.3.8.exe` from build source
`ed27d67a2c173fc260f3886967f1548e7d7ba55b` (`1,375,906,563` bytes, SHA-256
`a7da0c895425a0a91295039cc926ccaa933fa0ad75c093dcea2c8437112765e7`). GitHub confirmed
`Content-Range: bytes 0-15/1375906563` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release delivers the **Max-Clarity 3-Model & Auto Mode** pipeline upgrades while
keeping empirically superior frozen **CodeFormer V3.4**, **Covering Detector V3.1
SWA** (`0/37` clean-face FP), and **Completion R2** bit-exact (holding Kaggle K1
V3.3, K2 Big-LaMa R3, and K3 V3.5 candidates after strict gate evaluation):
`-32.7%` faster CPU restoration worker (`17.90s -> 12.05s`) via verified
single-shot opt-out, Mask-First Sandwich pre-screening (`p50 >= 400 px`,
`mean >= 0.78`, `prob >= 0.40`), BiSeNet semantic skin anchoring, distance-decayed
full-context feathering, fail-closed `face_alpha_mask.png` validation (`lstat`
regular-file + NTFS reparse-point check + SHA-256) and `exclude_mask` header
validation prior to raster decode, roll-aligned companion exclude masks, exact
non-square `unpad_mask_to_native()`, `eDifFIQA-T` + ringing rollback guards,
`lcd_moire_scanlines` preview/restore parity, `/face/restoration/status`
binary-state safety, clear-glasses + dark-mask bridge rescue (`noncctv_06`
`6,374 -> 7,057 px`, `FIQA 0.3524 -> 0.3807`), `masked_05` rescue (`Q 49 -> 81`,
`seam 2.05 -> 1.27`), sub-220 px speck suppression, paired completion clarity
gains (`Q 69.63 -> 74.75`, `seam 1.361 -> 1.249`, `waxy 1.069 -> 1.035`,
`outside_mask_diff == 0`), and post-projection `crop_shim` visibility
recomputation—verified across 24/24 harness suites, Cold-Context Skeptic APPROVE,
and 20/20 unseen frontal CCTV + non-CCTV faces live in Chromium (`0` console,
page, or HTTP errors). All 19 site tests, `tsc --noEmit`, Vite production build,
and live endpoint checks (`release.json`, `.sha256`, and responsive Playwright
audit) passed cleanly. Published versions remain immutable: future updates must
use a new version, build, and release rather than replacing `0.3.8`.

## Historical 0.3.7 offline preview

Published December 21, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment c1be094e](https://c1be094e.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.7)
references `ForensicDGP_Setup-0.3.7.exe` from build source
`c2554e99a982a238cdf9edaa3623e5749ec110ce` (`1,375,853,748` bytes, SHA-256
`d0c361c33ea00451f479a33e53a195c78224d6a0e7e5c714692cbb5af16d614d`). GitHub confirmed
`Content-Range: bytes 0-15/1375853748` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release upgrades the offline Covering Detector to **V3.1 SWA** (`ResUNetV2-w24`,
`6.37 MiB`, `58.13 ms` CPU median, `0/37` negative false positives across
`v3_val`/`v3_test`/`review_zips`/`ss14`, `v3_test` Macro IoU `0.8339` vs `0.7408`
`+9.3 pp`, `v3_val` `0.7883` vs `0.7591` `+2.9 pp`, `masked_03=69.5%`,
`masked_04=71.1%`, `masked_05=51.6%`) and ships four empirical Step 1–5
completion fixes verified across 10 held-out frontal masked faces (`9/9`
reconstructable faces completed with `0/9` vetoes, `0` HTTP 422 failures, mean
quality `Q=70.2` vs `56.1` before, `1/1` sunglasses+KN95 hard control accurately
blocked at `79.2%`, and Manual Paint Parity matching Auto at `Q=82` with zero
neural calls on `/refine-mask`): symmetric high-bandana eye-graze guard + single
validated `x_mid` eliminating unilateral outside-jawline grey spill in
`completion_runtime.py`; eye-opening-preserving `_fill_small_mask_holes` +
lower-face void fill (`fill_lower_void`), tightened Gate 5 lower eye-box bound,
and `learned_v2`-supported `is_chromatic_cloth_face` in `automatic_covering.py`;
YuNet-verified SCRFD score adoption and foreground masked-face merge in
`capture_worker.py` (`10/10` foreground faces staged, `0` crop-review fallbacks);
and `#808080` matte exterior restoration on `full_background_result` in
`completion_api.py`, while keeping frozen CodeFormer V3.4 and Completion R2
weights bit-exact. All 19 site tests, `tsc --noEmit`, Vite production build, and
live Playwright audits across 375px, 768px, and 1280px passed with zero overflow,
console, network, or accessibility errors. Published versions remain immutable:
future updates must use a new version, build, and release rather than replacing
`0.3.7`.

## Historical 0.3.6 offline preview

Published December 17, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment a9b0ff32](https://a9b0ff32.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.6)
references `ForensicDGP_Setup-0.3.6.exe` from build source
`bf8fd5010136cc10d265d8af613258cde580f377` (`1,375,663,632` bytes, SHA-256
`1d8c226cf05636818a1f4322ec51579b19dc2f76290f69aad3a9b3e92110db22`). GitHub confirmed
`Content-Range: bytes 0-15/1375663632` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships the universal face-structure & full-background review overhaul
(`SCRFD-2.5GF` + `YuNet` + `1.5×` bbox-cropped `2d106det` alignment with pre-warp
replicate fill, `16 px` feathered inverse paste, and 3/4-yaw vertical Sim(2) guard;
Full-Background Step 4 default & Full-BG GT metrics; cryptographic Step 5
full-context admission with `outside_mask_changed_bytes == 0`; aperiodic
vertical-streak HTTP 500 crash fix), the 30-handler Restoration `Auto` upgrade
(11 pixelation/mosaic + 2 spatial patch + 17 non-mosaic solvers preserved;
dark-cast/colored-haze/glare, motion-deblur `alpha_clean`, period-coupled
fine-mosaic, hex-mosaic `Cr/Cb`, `FBCNN_MAX_SIDE=768`, floral-headwear,
staircase-aliasing, and `min_abs_roll=15°` fixes with `0` clean-portrait
regressions), and the upgraded Step 5 Completion `Auto` + `ResUNetV2` detector
(`6.37 MiB`, `0/20` review-zip FP, `0/4` SS1–4 FP) paired with the bundled
visible-context Filipino k-NN Codebook Prior v2 (`filipino_codebook_prior_v1.npz`),
Screened Mixed Dirichlet-Neumann Poisson Illumination Mirror, Pass-2
sunglasses-wing guard, and standalone `#completion-propose` `Auto-detect` with
Undo while keeping frozen CodeFormer V3.4 and Completion R2 weights bit-exact.
All 19 site tests, `tsc --noEmit`, Vite production build, and live Playwright
audits across 375px, 768px, and 1280px passed with zero overflow, console,
network, or accessibility errors. Published versions remain immutable: future
updates must use a new version, build, and release rather than replacing `0.3.6`.

## Historical 0.3.5 offline preview

Published December 14, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment fe59c2af](https://fe59c2af.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.5)
references `ForensicDGP_Setup-0.3.5.exe` from build source
`5b1ca7addbd0fd219fb75d1723040ed1c636b709` (`1,370,614,859` bytes, SHA-256
`18282c6425264fe5c7d6f9094ee991d7bb03b04494a1289d487670d37313524e`). GitHub confirmed
`Content-Range: bytes 0-15/1370614859` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships the resilient in-app updater overhaul (13-state single-flight
`UpdateManager`, ETag/`304` + 300s TTL manifest cache, resumable HTTP 206
downloads into private `%LOCALAPPDATA%\DGP\updater` storage, live SSE
progress/speed/ETA streaming, Win32-quoted PowerShell `/DIR=` & `/LOG=` desktop
handoff with `ForensicDGP.exe --request-close` + mutex wait and preserved
`{app}\release.json`, hop-by-hop redirect SSRF/downgrade and loopback-Host CSRF
hardening, zero-overlap Update Center `<dialog>`, `instance_id` restart/reconnect
handshake, and Picture + Video queue active-work guards) while keeping all
restoration, capture, completion, and frozen V3.4/R2 pipelines intact (empirically
verified Steps 1–5 live for image and video). All 19 site tests, `tsc --noEmit`,
Vite production build, and live Playwright audits across 375px, 768px, and 1280px
passed with zero overflow, console, network, or accessibility errors. Published
versions remain immutable: future updates must use a new version, build, and
release rather than replacing `0.3.5`.

## Historical 0.3.4 offline preview

Published November 27, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment a742cfd2](https://a742cfd2.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.4)
references `ForensicDGP_Setup-0.3.4.exe` from build source
`91899c4c8a7432e0a4f8e3cc8775c2d2c12d332d` (`1,370,551,949` bytes, SHA-256
`39dd8c3f3629c830744b3685bea6cb23d94f1d01ac3556e80514a7722ca1fa68`). GitHub confirmed
`Content-Range: bytes 0-15/1370551949` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships Auto Mode vNext (SCRFD-2.5GF multi-pass face detection, eDifFIQA-T
quality gating, upright roll alignment, video temporal burst fusion, directional
motion-blur Wiener deconvolution, V3.4 residual fast-path for 4.69× median Step 2
speedup with 0 clean-portrait false positives, plus offline-bundled BiSeNet-R18 QDQ
INT8 + OFIQ FaceOcclusion QDQ INT8 + 2d106det 106-point face-hull clipping and
progressive 1–3 pass Completion R2) paired with Pre-Conditioned Frozen CodeFormer
V3.4. All 19 site tests, `tsc --noEmit`, Vite production build, and live Playwright
audits across 375px, 768px, and 1280px passed with zero overflow, console, network,
or accessibility errors. Published versions remain immutable: future updates must
use a new version, build, and release rather than replacing `0.3.4`.

## Historical 0.3.3 offline preview

Published November 26, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 59ce3935](https://59ce3935.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.3)
references `ForensicDGP_Setup-0.3.3.exe` from build source
`007ac078e57cc2af8639ccfe1413f6f5d48b8523` (`1,322,986,527` bytes, SHA-256
`63c18df5017e586450a338f99e8b85c134921f9d93125bb0dd78aa118fde447d`). GitHub confirmed
`Content-Range: bytes 0-15/1322986527` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships the Step 2 Uniform Auto Blur overhaul (Policy A1 + A2: 100% uniform
whole-crop Gaussian smoothing across all 10 Step 2 pixelation/mosaic routes plus
`face_gaussian` while preserving full-frame localization provenance, surround-matched
exteriors around bit-exact conditioned degraded face patches, single-pass 8x8-aligned
FBCNN reuse on `mixed_jpeg_mosaic`, and hardened `protect_auto` surround matching on
narrow sharp exterior strips without re-blurring already-matched tiles) paired with
Pre-Conditioned Frozen CodeFormer V3.4 and Completion R2. All 19 site tests,
`tsc --noEmit`, Vite production build, and live Playwright audits across 375px,
768px, and 1280px passed with zero overflow, console, network, or accessibility
errors. Published versions remain immutable: future updates must use a new version,
build, and release rather than replacing `0.3.3`.

## Historical 0.3.2 offline preview

Published November 25, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 2810c075](https://2810c075.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.2)
references `ForensicDGP_Setup-0.3.2.exe` from build source
`c4c0156e5054167a5610fa79d7e073ceaef16ba2` (`1,322,979,230` bytes, SHA-256
`4bef36834eb8a96e10cae5888c276a92aa988658eb99e21ef47a4e0ecc9a9ca9`). GitHub confirmed
`Content-Range: bytes 0-15/1322979230` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships the Dual Auto Mode Overhaul (Step 1 smart foreground face selection &
ghost-crop elimination, Step 2 Voronoi/coarse mosaic & crowd privacy-blur matching
with clean-portrait do-no-harm guards and faster CPU execution, and Steps 4–5
one-click BiSeNet + XSeg covering removal with zero unoccluded/beard false positives
and seamless Lab skin-tone blending) paired with Pre-Conditioned Frozen CodeFormer
V3.4 and Completion R2. All 19 site tests, `tsc --noEmit`, Vite production build,
and live Playwright audits across 375px, 768px, and 1280px passed with zero
overflow, console, network, or accessibility errors. Published versions remain
immutable: future updates must use a new version, build, and release rather than
replacing `0.3.2`.

## Historical 0.3.1 offline preview

Published November 23, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment fa61361e](https://fa61361e.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.1)
references `ForensicDGP_Setup-0.3.1.exe` from build source
`717f62d3821c5394a39155db5b17e485f0b2c4dd` (`1,322,950,572` bytes, SHA-256
`fc75a083dfe9e792cc0fcf44105f4f8c3dcdee7fa6c8e6fee402477bc3c8787d`). GitHub confirmed
`Content-Range: bytes 0-15/1322950572` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships the Smart Auto Blur overhaul (adaptive heavy/partial localized blur
matching up to `12px`, mugshot height-chart & comb guards, Auto Blur composition
after non-mosaic stages, blur-island fallback & relaxed heavy-blur face detection)
while preserving Pre-Conditioned Frozen CodeFormer V3.4, Step 1 calibrated `-15%`
auto-crop, Step 2 degraded face-patch restoration, and BiSeNet + XSeg ONNX
occlusion segmentation (Completion R2). All 19 site tests, `tsc --noEmit`, and
Vite production build passed. Published versions remain immutable: future updates
must use a new version, build, and release rather than replacing `0.3.1`.

## Historical 0.3.0 offline preview

Published November 23, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment c006b03b](https://c006b03b.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.3.0)
references `ForensicDGP_Setup-0.3.0.exe` from build source
`3375f8c8e0d0f291d594671a5c4fb1a0bec7454f` (`1,322,940,834` bytes, SHA-256
`c42dfdd5efef2cf98ab9180ef005e29b8a30370fd2ca0e9e43a6e2e509f6cc67`). GitHub confirmed
`Content-Range: bytes 0-15/1322940834` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release promotes Pre-Conditioned Frozen CodeFormer V3.4 (`preconditioned_v34_codeformer`,
frozen official `codeformer.pth` + `8.65 MiB` zero-pickle `v34_precond_modules.npz`,
`~2.9×` faster CPU inference at `~6.46s/crop`, zero post-decoder blur/confetti/glare,
bit-exact neutral-128 preservation) while retaining `0.2.14` Step 1 calibrated
`-15%` auto-crop, Step 2 degraded face-patch restoration, hardened Auto button
routing, and BiSeNet + XSeg ONNX occlusion segmentation (Completion R2). All 19
site tests, `tsc --noEmit`, and Vite production build passed. Published versions
remain immutable: future updates must use a new version, build, and release rather
than replacing `0.3.0`.

## Historical 0.2.14 offline preview

Published November 22, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment be20c866](https://be20c866.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.14)
references `ForensicDGP_Setup-0.2.14.exe` from build source
`f9eb937ca6fe0bc31009e148e792a7ab2c79632f` (`1,314,137,477` bytes, SHA-256
`061c07519528adb88f40821b886ac77f2f3068a28bc392ac3849e67e6dc9c625`). GitHub confirmed
`Content-Range: bytes 0-15/1314137477` (`HTTP 206`) and exact `.sha256` match, and
Windows Defender (`MpCmdRun.exe -Scan -ScanType 3`) reported zero threats. This
release ships Step 2 degraded face-patch restoration (fixing false DCT stripping of
coarse mosaic/posterized/block-noise patches, adding masked block-noise smoothing,
posterized chroma-blotch homogenization, exterior-referenced shadow/haze veil removal,
and mid-forehead paste-seam detection while preserving `>=512px` JPEG DCT and
clean-color privacy mosaics), calibrated `-15%` Step 1 auto-crop (`AUTO_CROP_MARGIN_RATIO = 0.32`),
and a hardened Auto button (`CAST_D_MIN = 26.5`, `dc <= 10` macroblock guard,
FBCNN up to `768px` for heavy JPEGs, and explicit Auto UI summaries). All 19 site
tests, `tsc --noEmit`, Vite production build, and live Playwright audits across
375px, 768px, and 1280px passed with zero overflow, console, or network errors.
Published versions remain immutable: future updates must use a new version, build,
and release rather than replacing `0.2.14`.

## Historical 0.2.13 offline preview

Published November 18, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 7c6919b3](https://7c6919b3.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.13)
references `ForensicDGP_Setup-0.2.13.exe` from build source
`5d9652fecc8333dbc4094ac86305c1e6e12aab60` (`1,314,126,941` bytes, SHA-256
`f4fbbd598ad33dfa3d88bad40c6793ebc2d4601759b9ab8211a2795faf594ae2`). This release
ships the Adviser 3-panel gallery and Accuracy (%) metrics with units, unified
start-to-finish Video Steps 1-5 flow, 7-step Ground Truth alignment and MP4 frame
extraction with side-by-side comparison, and Step 4-5 automatic face covering
detection with BiSeNet+XSeg ONNX occlusion segmentation (including hollow
clear-glasses frame extraction). All 19 site tests, `tsc --noEmit`, and Vite
production build passed. Published versions remain immutable: future updates must
use a new version, build, and release rather than replacing `0.2.13`.

## Historical 0.2.12 offline preview

Published November 14, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 57a63f37](https://57a63f37.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.12)
references `ForensicDGP_Setup-0.2.12.exe` from build source
`8a6e7c5710bf262a97a6388485059156b37a50ec` (`1,314,091,355` bytes, SHA-256
`7851d17899c053065690b6411698c2672e75483e9a85f976b5d00efc1adbba57`). This release
replaces the installer's network update check with an in-app triple-dot **Check Update**
and top-left **Install Update** self-updater, fixes Avast `EvoGen` and Windows Defender
false-positive triggers (`upx=False`, no `SW_HIDE`, no P/Invoke delete APIs), and keeps
`\\?\` long-path safe uninstall cleanup. Published versions remain immutable: future updates
must use a new version, build, and release rather than replacing `0.2.12`.

## Historical 0.2.11 offline preview

Published November 14, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment bd2c3680](https://bd2c3680.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.11)
references `ForensicDGP_Setup-0.2.11.exe` from build source
`7e78f28ae420ddb1e4c5b95668b186fb47bfdf5c` (`1,314,084,061` bytes, SHA-256
`05a4640e302a37c258d4cbd1fa388d854645269a029e7f0101de476c366b1051`). This release
adds automatic shutdown of running Forensic DGP instances during upgrade/uninstall
and `\\?\` long-path safe uninstall cleanup in `packaging/uninstall.ps1` and
`packaging/installer.iss`. All 19 site tests and `tsc --noEmit` + Vite production
build passed. Published versions remain immutable: future updates must use a new
version, build, and release rather than replacing `0.2.11`.

## Historical 0.2.10 offline preview

Published November 14, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 343115ac](https://343115ac.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.10)
references `ForensicDGP_Setup-0.2.10.exe` from build source
`2c70789c967493ac7e9094a0332d2f2db803e142` (`1,314,080,732` bytes, SHA-256
`a4ed08386f2125c8be9937045c53a5520cb13f29761f2e6442ae9dd95ff7f66b`). This release
ships aligned GT reference evaluation across native, padded, and manual crops
plus hardened Windows PE version/manifest metadata. The published `/release.json`
and `/downloads/ForensicDGP_Setup-0.2.10.exe.sha256` checksum were verified live.
All 19 site tests and `tsc --noEmit` + Vite production build passed. Published
versions remain immutable: future updates must use a new version, build, and
release rather than replacing `0.2.10`.

## Historical 0.2.9 offline preview

Published November 14, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 5cbf135f](https://5cbf135f.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.9)
contains `ForensicDGP_Setup-0.2.9.exe` from build source
`e874076519ca9063797cda4ea3b0307b2bb0e3cf`. GitHub confirmed
1,314,071,849 bytes (`Content-Range: bytes 0-0/1314071849`) and SHA-256
`3944d95b2c388fc7ece38b0ff214a0a58ef585030c6b68c35483eee27bcb94f6`.
The published `/release.json` and `.sha256` checksum were verified live. All 19
site tests and `tsc --noEmit` + Vite production build passed. The live page
passed Playwright checks at 375, 768 and 1280 pixels without horizontal overflow
or browser errors.

## Historical 0.2.8 offline preview

Published November 14, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment e487a1a1](https://e487a1a1.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.8)
contains `ForensicDGP_Setup-0.2.8.exe` from build source
`e837197bda6f95761fa2f16ca275e62322fa103b`. GitHub confirmed
1,314,059,206 bytes (`Content-Range: bytes 0-0/1314059206`) and SHA-256
`d804ddbca9ed6697a6c37ff4ad348a8c55541f509c6e35614c7aff2ea9a5697e`.
The published `/release.json` and `.sha256` checksum were verified live. All 19
site tests and `tsc --noEmit` + Vite production build passed. The live page
passed Playwright checks at 375, 768 and 1280 pixels without horizontal overflow
or browser errors.

## Historical 0.2.6 offline preview

Published November 9, 2026 in Asia/Manila. The
[live download page](https://forensic-dgp.pages.dev/) runs
[Pages deployment 91204018](https://91204018.forensic-dgp.pages.dev/).

The [GitHub prerelease](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.6)
contains `ForensicDGP_Setup-0.2.6.exe` from build source
`19aff929e5f18e4a928f9ca5558d93875a46cd38`. GitHub confirmed
1,045,830,949 bytes and SHA-256
`d35eeabbe27c43d86cb52e5322c5778c82fd6eb2cbcc76444708bdb91baf0ad9`.
The public download responded to a range request with the expected total size.
The published checksum, no-script download, and previous release checksum
were verified. All 19 site tests passed. The live page passed at 375, 768 and
1280 pixels without horizontal overflow or browser errors.

The previous production deployment was
[0.2.4 on Pages](https://4f620787.forensic-dgp.pages.dev/).
The [0.2.4 installer](https://github.com/janusinss/forensic-dgp-downloads/releases/tag/v0.2.4)
and its checksum remain available.

## Historical 0.2.2 Completion R2 release

Published 2026-11-02, Asia/Manila. Canonical page: https://forensic-dgp.pages.dev/.
Deployment: https://ff9edb57.forensic-dgp.pages.dev/.
Installer: https://github.com/janusinss/forensic-dgp-downloads/releases/download/v0.2.2/ForensicDGP_Setup-0.2.2.exe.
Build source: 453d563bdd6c1c36b92107b869dcc6e6f70e4a8e.
Bytes: 1,045,576,043. SHA-256:
bc9952a5e54a3955a06a7e3b636d008f8dee2f227ef470224ee927463d733a25.

The full public EXE transfer matched this size and hash in 130.93 seconds without
storing another EXE. Native update, R2 inference and preservation evidence are in
[R2_VERIFICATION.md](../packaging/R2_VERIFICATION.md). The existing personal
Cloudflare login was reused; legacy Pages downloads and older GitHub releases
remain available. Pages hosts sanitized release metadata and checksums; the large
EXE remains a versioned GitHub asset.

## Historical 0.2.1 path hotfix

Published 2026-11-02, Asia/Manila. Canonical page: https://forensic-dgp.pages.dev/.
Deployment: https://115d2e5f.forensic-dgp.pages.dev/.
Installer: https://github.com/janusinss/forensic-dgp-downloads/releases/download/v0.2.1/ForensicDGP_Setup-0.2.1.exe.
Build source: 6f7cf0b59b7391d154da9ec9be573d6a74f77b90.
Bytes: 1,045,722,009. SHA-256:
431fd74e2f643ccfc7b31407deaabeebaf12e6240e53f7ef8f2b6f35da78a884.

The release fixes Windows short-path payload verification without changing
models or existing-installation safeguards. The canonical page, download link,
checksum and 375/768/1280 layouts passed via installed Edge. The complete anonymous transfer matched the exact bytes/SHA-256 in 234.11
seconds; see ../packaging/PAYLOAD_PATH_HOTFIX.md. Legacy Pages EXEs
0.1.0/0.1.1 were preserved; published GitHub 0.2.0 assets were not changed.
The authorized personal-account login was reused from its existing isolated
configuration; no organization login or account settings changed.

## Historical 0.2.0 offline preview

Published 2026-11-01, Asia/Manila.

- Public page: https://forensic-dgp.pages.dev/
- Installer: https://github.com/janusinss/forensic-dgp-downloads/releases/download/v0.2.0/ForensicDGP_Setup-0.2.0.exe
- Deployment: https://f0d4b9ce.forensic-dgp.pages.dev/
- Build source: c8ff04e83bd4a722bc73134f67c0c1b1719ecb36.
- Installer: 1,045,716,354 bytes; SHA-256 4287feb22c96c9abaf5804592938b0c4de2dbfbeecc747cb00a93543a9a5635a.

The EXE is a public GitHub prerelease asset. Pages serves the landing page,
checksum and sanitized metadata. The exact previous 0.1.1 asset remains available
at its historical Pages URL below. Full anonymous browser and HTTP downloads of
0.2.0 matched the accepted size/hash. Production layout checks passed at
375/768/1280 pixels without overflow or page/console errors.

The browser download had Internet-zone metadata, but that downloaded copy was
not executed. Local-artifact installation and application checks are documented
separately in ../packaging/VERIFICATION.md. This remains an unsigned local-PC
preview, with no SmartScreen/antivirus or clean-machine qualification.

Future deployments run `npm run deploy` only after the accepted new EXE and
matching release.json have been promoted into ../scratch/dist. Preparation
verifies that default input before building. Published versions are immutable:
use a new version/build/release for future updates. See ../packaging/BUILD.md.
Source work remains on feature/inno-desktop-installer; IMPLEMENTATION was not
merged or pushed during this release.

## Historical 0.1.1 Pages migration

Public URL: https://forensic-dgp.pages.dev/
Direct installer: https://forensic-dgp.pages.dev/downloads/ForensicDGP_Setup-0.1.1.exe
Deployment URL: https://0b19972f.forensic-dgp.pages.dev/
Date: 2026-10-31, Asia/Manila.

Project: forensic-dgp. Production branch: main. Hosting source: 2bd942a.
Personal Cloudflare account: b9e82b6514591358168877d8118aec18.
Method: Wrangler 4.156.0, Pages Direct Upload. The existing isolated personal
login remains separate from the organization CLI configuration. Pages access
was authorized by the user for this migration.

## Existing installer

Version 0.1.1 remains the same unsigned research preview: 6,304,374 bytes.
SHA-256: 280a1f5ae936f14a42ca7ad9900edacbd82c1ef2122eb706516c394609e317e2.
Build source: 90d43aa9687edf46f0cb4ca4fa9b4db5ea8a5b5d.
The installer was neither rebuilt nor executed for this hosting migration.

## Cutover verification

The exact production Pages address returned 200. The actual download link
returned the expected filename and unchanged installer bytes/SHA-256.
Attachment and application/octet-stream headers passed. Existing CSP and other
security headers were preserved. The page passed 375, 768 and 1280 pixel checks
without horizontal overflow, page exceptions or console errors. A top-level
404.html preserves 404 responses for unknown paths, including /.env,
/.git/config, /wrangler.jsonc and /_headers.

All 16 website checks passed: nine Pages/account-isolation/CLI regressions and
seven existing release-integrity fixtures. The TypeScript/Vite build passed.
The wrapper pins the personal account in its child environment, clears primary
and legacy competing credential aliases and refuses Worker-specific commands.
The explicit Pages flag avoids Wrangler's automatic new-project delegation to
Workers. Future npm run deploy operations target this Pages project.

## Retired Workers endpoint

After successful Pages checks, the user-authorized deletion removed only the
forensic-dgp Worker from the personal account. Its version previously had only
an ASSETS binding. The old https://forensic-dgp.janusdominic0.workers.dev/ address
returned 404, and the Cloudflare deployments API returned code 10007:
This Worker does not exist on your account.

Wrangler's optional legacy KV cleanup returned an authentication error after
the Worker service deletion because the login has no KV scope. No additional
KV access was requested. Worker removal was independently verified by the HTTP
and API checks above; no KV binding was attached to this site.

No installer changes, other project deletions, IMPLEMENTATION merge, GitHub
release, custom domain or paid storage were performed.

## Evidence

Main workspace scratch/pages-migration contains live-report.json, screenshots
and the downloaded EXE. Feature scratch/pages-migration contains the previous
Worker configuration/version snapshot, retirement-report.json and the retired
Worker API response. Evidence and credentials are ignored by Git and were not
published. Installer qualification limits remain in ../packaging/VERIFICATION.md.

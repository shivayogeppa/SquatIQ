# Known Limitations & Uncertainty

1. **Unassessable Criteria from Single Side-View Video:**
   - **Stance Width (`STANCE_WIDTH_001`, Ref pp. 14, 19–20):** Mediolateral heel spacing cannot be measured from the side.
   - **Foot Positioning & Toe Angle (`FOOT_POSITION_001`, Ref pp. 14, 19–20):** The ~30° toe-out angle requires a front, rear, or overhead view.
   - **Knee Positioning / Knees-Out (`KNEE_POSITION_001`, Ref pp. 22, 35):** Lateral knee tracking parallel to feet cannot be verified from a side profile.
   - **Posterior-Chain Mechanics (`POSTERIOR_CHAIN_001`, Ref pp. 1–3, 16):** Muscle activation (hamstrings, glutes, adductors) and stretch-reflex force cannot be measured from 2D video.
   - **Bar Placement (`BAR_PLACEMENT_001`, Ref pp. 29–30) & Upper-Body Tightness (`UPPER_BODY_001`, Ref pp. 28–31):** Weight plates typically occlude the scapular spine and wrists in side-view footage.
   - **Unracking & Safe Racking (`UNRACKING_001`, `SAFE_RACKING_001`, Ref pp. 26–33):** Cannot be assessed unless the full rack setup and walk-in are framed.

2. **Landmark & Depth Proxy Limitations:**
   - MediaPipe estimates the greater trochanter/hip joint center and knee joint center rather than the exact skin crease of the shorts and superior border of the patella (Ref p. 2, Fig. 2-1). Baggy clothing or non-perpendicular camera elevation can shift apparent vertical alignment.

3. **Barbell Tracking Limitations:**
   - The OpenCV Hough-circle + template matcher relies on visible circular weight plates near the shoulder in standing frames. Empty bars, heavy plate occlusion, or severe camera motion can cause tracking to fail, in which case barbell criteria return `CANNOT_ASSESS` rather than fabricating a path.

4. **Camera & Perspective:**
   - 2D pixel angles assume the camera is roughly perpendicular to the sagittal plane. Oblique angles foreshorten segments and introduce parallax between the barbell and midfoot.
   - **Camera-View Pre-Validation (`video_validator.py`):** Uses aspect-ratio-corrected shoulder and hip horizontal separation relative to torso height across up to 12 sampled frames (`classify_frame_camera_view`). While this reliably separates clear side-view (`< 0.48` shoulder ratio, `< 0.42` hip ratio) from clear front/rear-view (`>= 0.62` shoulder ratio), it cannot distinguish a front-facing view from a direct rear-facing view (both are rejected identically), and an athlete with unusually broad shoulders filmed at a slight oblique angle (~30°–45°) may be classified as `uncertain` and asked for a clearer 90° side-view recording.

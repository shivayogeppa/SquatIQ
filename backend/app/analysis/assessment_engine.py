from __future__ import annotations

from typing import Dict, List
from app.analysis.skill_loader import SkillCriterion, SquatSkill
from app.models.schemas import (
    AssessmentResultEnum,
    Finding,
    RepetitionMetrics,
    VideoValidationReport,
)


def _evaluate_criterion_for_rep(
    criterion: SkillCriterion,
    rep: RepetitionMetrics,
    skill: SquatSkill,
    validation: VideoValidationReport,
    barbell_tracking_available: bool,
) -> Finding:
    """Deterministically evaluate a single skill criterion on a single repetition."""
    params = skill.configurable_parameters
    min_conf = params.get("min_landmark_confidence", 0.5)
    depth_margin_req = params.get("depth_margin_normalized", 0.0)
    min_back_deg = params.get("min_back_angle_deg", 25.0)
    max_back_deg = params.get("max_back_angle_deg", 70.0)
    max_chest_hip_ratio = params.get("ascent_chest_rise_vs_hip_ratio_max", 1.35)
    max_bar_midfoot = params.get("max_bar_midfoot_offset_ratio", 0.25)
    max_bar_horiz_dev = params.get("max_bar_horizontal_deviation_ratio", 0.25)
    max_eye_pitch = params.get("eye_gaze_pitch_max_deg", 10.0)

    cid = criterion.criterion_id
    limitations = list(criterion.known_limitations)
    if not validation.side_view_suitable:
        limitations.append("Video camera angle was flagged as potentially non-perpendicular to the side view.")

    # Non-side-view criteria -> always CANNOT_ASSESS
    if not criterion.side_view_assessable:
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=AssessmentResultEnum.CANNOT_ASSESS,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={"side_view_assessable": False},
            evidence=(
                f"Criterion '{criterion.criterion_name}' requires observations not reliably available "
                f"from a single side-view recording."
            ),
            feedback=criterion.feedback_guidance.get(
                "CANNOT_ASSESS",
                f"Cannot assess {criterion.criterion_name} from a side-view video (Ref p. {criterion.reference_page}).",
            ),
            confidence=0.0,
            limitations=limitations,
        )

    # 1. DEPTH_001: Hip joint below top of patella (Ref p. 2, 15)
    if cid == "DEPTH_001":
        if rep.hip_below_patella_margin is None or rep.bottom_landmark_confidence < min_conf:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={"bottom_landmark_confidence": rep.bottom_landmark_confidence},
                evidence="Hip, knee, or ankle landmark visibility was below threshold at the bottom frame to compare against top of patella.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", "Insufficient landmark visibility."),
                confidence=round(rep.bottom_landmark_confidence, 2),
                limitations=limitations,
            )

        meets = rep.hip_below_patella_margin > depth_margin_req
        res = AssessmentResultEnum.MEETS_STANDARD if meets else AssessmentResultEnum.DOES_NOT_MEET_STANDARD
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=res,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={
                "hip_y_at_bottom_observed": rep.hip_y_at_bottom,
                "knee_y_at_bottom_observed": rep.knee_y_at_bottom,
                "patella_top_y_estimated": rep.patella_top_y_at_bottom,
                "hip_below_patella_margin": rep.hip_below_patella_margin,
                "required_margin": depth_margin_req,
            },
            evidence=(
                f"At bottom frame {rep.bottom_frame} ({rep.bottom_timestamp:.2f}s), observed hip_y={rep.hip_y_at_bottom:.4f} "
                f"vs estimated top-of-patella y={rep.patella_top_y_at_bottom:.4f} "
                f"(margin={rep.hip_below_patella_margin:+.4f}, threshold>{depth_margin_req:.3f})."
            ),
            feedback=criterion.feedback_guidance.get(res.value, ""),
            confidence=round(rep.bottom_landmark_confidence, 2),
            limitations=limitations,
        )

    # 2. BACK_ANGLE_001 (Ref p. 9, 22, 32, 35)
    if cid == "BACK_ANGLE_001":
        if rep.bottom_back_angle_deg is None or rep.bottom_landmark_confidence < min_conf:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={"bottom_landmark_confidence": rep.bottom_landmark_confidence},
                evidence="Shoulder or hip landmark visibility was insufficient at bottom frame.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=round(rep.bottom_landmark_confidence, 2),
                limitations=limitations,
            )

        meets = min_back_deg <= rep.bottom_back_angle_deg <= max_back_deg
        res = AssessmentResultEnum.MEETS_STANDARD if meets else AssessmentResultEnum.DOES_NOT_MEET_STANDARD
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=res,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={
                "bottom_back_angle_deg": rep.bottom_back_angle_deg,
                "min_back_angle_deg": rep.min_back_angle_deg,
                "max_back_angle_deg": rep.max_back_angle_deg,
            },
            evidence=(
                f"At bottom frame {rep.bottom_frame} ({rep.bottom_timestamp:.2f}s), torso-to-horizontal back angle "
                f"was {rep.bottom_back_angle_deg:.1f}° (rep range {rep.min_back_angle_deg:.1f}°–{rep.max_back_angle_deg:.1f}°)."
            ),
            feedback=criterion.feedback_guidance.get(res.value, ""),
            confidence=round(rep.bottom_landmark_confidence, 2),
            limitations=limitations,
        )

    # 3. HIP_ANGLE_001 (Ref p. 9, 13)
    if cid == "HIP_ANGLE_001":
        if rep.bottom_hip_angle_deg is None or rep.bottom_landmark_confidence < min_conf:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={},
                evidence="Shoulder, hip, or knee landmarks were not sufficiently visible at bottom frame.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=round(rep.bottom_landmark_confidence, 2),
                limitations=limitations,
            )
        # Reference defines hip angle geometrically (Ref p. 9) without a fixed numerical pass/fail cutoff
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=AssessmentResultEnum.CANNOT_ASSESS,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={"bottom_hip_angle_deg": rep.bottom_hip_angle_deg},
            evidence=(
                f"Observed hip angle (torso-to-femur) at bottom frame {rep.bottom_frame}: {rep.bottom_hip_angle_deg:.1f}°. "
                "The reference defines hip angle geometrically without prescribing a fixed numerical pass/fail threshold."
            ),
            feedback=(
                f"Measured bottom hip angle is {rep.bottom_hip_angle_deg:.1f}°. "
                "Because the reference does not specify a fixed degree threshold, pass/fail is not forced; "
                "use depth and back-angle checks to evaluate hip flexion."
            ),
            confidence=round(rep.bottom_landmark_confidence, 2),
            limitations=limitations,
        )

    # 4. KNEE_ANGLE_001 (Ref p. 9, 11)
    if cid == "KNEE_ANGLE_001":
        if rep.bottom_knee_angle_deg is None or rep.bottom_landmark_confidence < min_conf:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={},
                evidence="Hip, knee, or ankle landmarks were not sufficiently visible at bottom frame.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=round(rep.bottom_landmark_confidence, 2),
                limitations=limitations,
            )
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=AssessmentResultEnum.CANNOT_ASSESS,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={"bottom_knee_angle_deg": rep.bottom_knee_angle_deg},
            evidence=(
                f"Observed knee angle (femur-to-tibia) at bottom frame {rep.bottom_frame}: {rep.bottom_knee_angle_deg:.1f}°. "
                "The reference defines knee angle geometrically without prescribing a fixed numerical pass/fail threshold."
            ),
            feedback=(
                f"Measured bottom knee angle is {rep.bottom_knee_angle_deg:.1f}°. "
                "Because the reference does not specify a fixed degree cutoff, pass/fail is not forced."
            ),
            confidence=round(rep.bottom_landmark_confidence, 2),
            limitations=limitations,
        )

    # 5. HIP_DRIVE_001 & ASCENT_001 (Ref p. 1, 22, 23, 32)
    if cid in ("HIP_DRIVE_001", "ASCENT_001"):
        if (
            rep.hip_rise_early_ascent is None
            or rep.shoulder_rise_early_ascent is None
            or rep.avg_landmark_confidence < min_conf
        ):
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={"avg_landmark_confidence": rep.avg_landmark_confidence},
                evidence="Hip or shoulder tracking was insufficient during early ascent.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=round(rep.avg_landmark_confidence, 2),
                limitations=limitations,
            )

        hip_r = max(1e-4, rep.hip_rise_early_ascent)
        sh_r = rep.shoulder_rise_early_ascent
        ratio = sh_r / hip_r
        # Fails if shoulders shoot up much faster than hips (chest-led) or torso flops forward (>12 deg drop)
        flop_forward = (rep.back_angle_change_early_ascent_deg or 0.0) < -12.0
        chest_led = ratio > max_chest_hip_ratio and rep.hip_rise_early_ascent > 0.01
        meets = not (flop_forward or chest_led)
        res = AssessmentResultEnum.MEETS_STANDARD if meets else AssessmentResultEnum.DOES_NOT_MEET_STANDARD
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=res,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={
                "hip_rise_early_ascent": rep.hip_rise_early_ascent,
                "shoulder_rise_early_ascent": rep.shoulder_rise_early_ascent,
                "shoulder_to_hip_rise_ratio": round(ratio, 3),
                "back_angle_change_early_ascent_deg": rep.back_angle_change_early_ascent_deg,
            },
            evidence=(
                f"During early ascent after frame {rep.bottom_frame}, hip rose {rep.hip_rise_early_ascent:+.4f} "
                f"and shoulder rose {rep.shoulder_rise_early_ascent:+.4f} (back angle delta: "
                f"{rep.back_angle_change_early_ascent_deg or 0:+.1f}°)."
            ),
            feedback=criterion.feedback_guidance.get(res.value, ""),
            confidence=round(rep.avg_landmark_confidence, 2),
            limitations=limitations,
        )

    # 6. BAR_PATH_001 (Ref p. 6-7, 11)
    if cid == "BAR_PATH_001":
        if not barbell_tracking_available or rep.bar_horizontal_deviation_ratio is None:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={"bar_tracking_coverage": rep.bar_tracking_coverage},
                evidence="Barbell tracking was unavailable or coverage was below threshold for this repetition.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=0.0,
                limitations=limitations,
            )

        meets = rep.bar_horizontal_deviation_ratio <= max_bar_horiz_dev
        res = AssessmentResultEnum.MEETS_STANDARD if meets else AssessmentResultEnum.DOES_NOT_MEET_STANDARD
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=res,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={
                "bar_horizontal_deviation_ratio": rep.bar_horizontal_deviation_ratio,
                "bar_tracking_coverage": rep.bar_tracking_coverage,
            },
            evidence=(
                f"Tracked barbell horizontal-to-vertical excursion ratio was {rep.bar_horizontal_deviation_ratio:.3f} "
                f"(coverage {rep.bar_tracking_coverage*100:.0f}%)."
            ),
            feedback=criterion.feedback_guidance.get(res.value, ""),
            confidence=round(min(1.0, rep.bar_tracking_coverage), 2),
            limitations=limitations,
        )

    # 7. BAR_BALANCE_001 (Ref p. 8-12)
    if cid == "BAR_BALANCE_001":
        if not barbell_tracking_available or rep.bar_midfoot_offset_ratio is None:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={"bar_tracking_coverage": rep.bar_tracking_coverage},
                evidence="Barbell or foot landmarks could not be tracked reliably enough to measure midfoot offset.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=0.0,
                limitations=limitations,
            )

        meets = rep.bar_midfoot_offset_ratio <= max_bar_midfoot
        res = AssessmentResultEnum.MEETS_STANDARD if meets else AssessmentResultEnum.DOES_NOT_MEET_STANDARD
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=res,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={
                "bar_midfoot_offset_ratio": rep.bar_midfoot_offset_ratio,
                "max_allowed_ratio": max_bar_midfoot,
            },
            evidence=(
                f"Mean horizontal offset between tracked barbell and estimated midfoot was "
                f"{rep.bar_midfoot_offset_ratio:.2f}x foot length."
            ),
            feedback=criterion.feedback_guidance.get(res.value, ""),
            confidence=round(min(rep.avg_landmark_confidence, rep.bar_tracking_coverage), 2),
            limitations=limitations,
        )

    # 8. EYE_GAZE_001 (Ref p. 23-26, 35)
    if cid == "EYE_GAZE_001":
        if rep.head_pitch_at_bottom_deg is None or rep.bottom_landmark_confidence < min_conf:
            return Finding(
                rep_number=rep.rep_number,
                criterion_id=cid,
                criterion_name=criterion.criterion_name,
                result=AssessmentResultEnum.CANNOT_ASSESS,
                reference_page=criterion.reference_page,
                additional_reference_pages=criterion.additional_reference_pages,
                reference_section=criterion.reference_section,
                timestamp=rep.bottom_timestamp,
                frame_number=rep.bottom_frame,
                observed_measurement={},
                evidence="Ear or nose landmarks were occluded or low-confidence at bottom frame.",
                feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
                confidence=0.0,
                limitations=limitations,
            )
        meets = rep.head_pitch_at_bottom_deg <= max_eye_pitch
        res = AssessmentResultEnum.MEETS_STANDARD if meets else AssessmentResultEnum.DOES_NOT_MEET_STANDARD
        return Finding(
            rep_number=rep.rep_number,
            criterion_id=cid,
            criterion_name=criterion.criterion_name,
            result=res,
            reference_page=criterion.reference_page,
            additional_reference_pages=criterion.additional_reference_pages,
            reference_section=criterion.reference_section,
            timestamp=rep.bottom_timestamp,
            frame_number=rep.bottom_frame,
            observed_measurement={"head_pitch_at_bottom_deg": rep.head_pitch_at_bottom_deg},
            evidence=f"Estimated head pitch (ear-to-nose) at bottom frame {rep.bottom_frame}: {rep.head_pitch_at_bottom_deg:+.1f}°.",
            feedback=criterion.feedback_guidance.get(res.value, ""),
            confidence=round(rep.bottom_landmark_confidence * 0.85, 2),
            limitations=limitations,
        )

    # Default fallback for any other criterion (e.g. COMMON_ERRORS_001 handled after rep loop)
    return Finding(
        rep_number=rep.rep_number,
        criterion_id=cid,
        criterion_name=criterion.criterion_name,
        result=AssessmentResultEnum.CANNOT_ASSESS,
        reference_page=criterion.reference_page,
        additional_reference_pages=criterion.additional_reference_pages,
        reference_section=criterion.reference_section,
        timestamp=rep.bottom_timestamp,
        frame_number=rep.bottom_frame,
        observed_measurement={},
        evidence="No deterministic evaluator rule matched this criterion.",
        feedback=criterion.feedback_guidance.get("CANNOT_ASSESS", ""),
        confidence=0.0,
        limitations=limitations,
    )


def run_deterministic_assessment(
    skill: SquatSkill,
    repetitions: List[RepetitionMetrics],
    validation: VideoValidationReport,
    barbell_tracking_available: bool,
) -> List[Finding]:
    """Evaluate all skill criteria across every detected repetition."""
    findings: List[Finding] = []
    common_err_criterion = next(
        (c for c in skill.criteria if c.criterion_id == "COMMON_ERRORS_001"), None
    )

    for rep in repetitions:
        rep_findings: List[Finding] = []
        for criterion in skill.criteria:
            if criterion.criterion_id == "COMMON_ERRORS_001":
                continue
            finding = _evaluate_criterion_for_rep(
                criterion=criterion,
                rep=rep,
                skill=skill,
                validation=validation,
                barbell_tracking_available=barbell_tracking_available,
            )
            rep_findings.append(finding)

        if common_err_criterion is not None:
            failed = [f for f in rep_findings if f.result == AssessmentResultEnum.DOES_NOT_MEET_STANDARD]
            assessed = [f for f in rep_findings if f.result != AssessmentResultEnum.CANNOT_ASSESS]
            if not assessed:
                ce_res = AssessmentResultEnum.CANNOT_ASSESS
                ce_ev = "No side-view criteria had sufficient landmark confidence to summarize."
            elif failed:
                ce_res = AssessmentResultEnum.DOES_NOT_MEET_STANDARD
                names = ", ".join(f.criterion_name for f in failed)
                ce_ev = f"Rep {rep.rep_number} had side-view deviations in: {names}."
            else:
                ce_res = AssessmentResultEnum.MEETS_STANDARD
                ce_ev = f"All {len(assessed)} assessable side-view criteria met the reference standard."

            rep_findings.append(
                Finding(
                    rep_number=rep.rep_number,
                    criterion_id=common_err_criterion.criterion_id,
                    criterion_name=common_err_criterion.criterion_name,
                    result=ce_res,
                    reference_page=common_err_criterion.reference_page,
                    additional_reference_pages=common_err_criterion.additional_reference_pages,
                    reference_section=common_err_criterion.reference_section,
                    timestamp=rep.bottom_timestamp,
                    frame_number=rep.bottom_frame,
                    observed_measurement={"failed_criteria_count": len(failed), "assessed_count": len(assessed)},
                    evidence=ce_ev,
                    feedback=common_err_criterion.feedback_guidance.get(ce_res.value, ""),
                    confidence=round(rep.avg_landmark_confidence, 2),
                    limitations=list(common_err_criterion.known_limitations),
                )
            )

        findings.extend(rep_findings)

    return findings

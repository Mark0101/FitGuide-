"""Conservative, reviewable feedback mapped from official error codes."""
from __future__ import annotations

from .fitness_aqa import EXERCISE_ERRORS, EXERCISE_NAMES

FEEDBACK = {
    ("squat", "KIE"): "下蹲和站起时注意膝盖与脚尖方向一致，避免膝盖向内偏移。",
    ("squat", "KFE"): "模型识别到膝部前移相关标签；请结合侧面视频和官方标注定义复核，不要只凭单次提示调整动作。",
    ("squat", "SS"): "模型识别到浅蹲标签：本次动作可能下蹲深度不足。请在动作可控且无痛的前提下，按教练确认的目标深度练习。",
    ("barbell_row", "Lumbar"): "拉起和下放时保持躯干稳定，注意下背部姿态是否发生变化。",
    ("barbell_row", "TorsoAngle"): "检查整个划船过程中的躯干角度，避免拉起时突然改变身体倾斜程度。",
    ("overhead_press", "Elbow"): "此标签关注推举时肘与手腕的相对排列，请结合对应拍摄角度复核。",
    ("overhead_press", "Knees"): "检查推举时是否出现明显屈膝借力，保持下肢和躯干稳定。",
}


def build_feedback(exercise, probabilities, coverage, threshold=.5):
    if exercise not in EXERCISE_ERRORS:
        raise ValueError("不支持的动作")
    if coverage < .45:
        return {"exercise": exercise, "exercise_name": EXERCISE_NAMES[exercise],
                "status": "insufficient_pose", "messages": ["关键点可见度不足，请调整机位后重新拍摄，本次不评价动作质量。"]}
    findings = []
    for error_code in EXERCISE_ERRORS[exercise]:
        probability = float(probabilities.get(error_code, 0))
        if probability >= threshold:
            findings.append({"error_code": error_code, "probability": probability,
                             "text": FEEDBACK[(exercise, error_code)]})
    findings.sort(key=lambda item: item["probability"], reverse=True)
    return {"exercise": exercise, "exercise_name": EXERCISE_NAMES[exercise],
            "status": "ok", "messages": findings[:2] or ["未触发当前模型支持的错误标签，仍建议结合完整视频复核。"],
            "disclaimer": "反馈仅对应数据集中的预定动作规范，不构成医疗或安全诊断。"}

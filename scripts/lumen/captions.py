"""標註與測試 prompt 共用的文字產生（configs\\pipeline\\instruction_templates.yaml 的 caption_phrases）。
階段 4 的標註與階段 6 的固定測試 prompt 都由這裡產生，角度等寫法用同一份對照表。"""
import re


def angle_phrase(cp, angle_class, facing=None, pose=None):
    """角度描述：angle_class = front／three_quarter／profile（實測類別）；facing = frame-left／frame-right；
    pose = looking down／over shoulder 時另加在前面。"""
    if angle_class == "front":
        view = cp["angle"]["front"]
    else:
        view = cp["angle"][angle_class].format(facing=cp["facing"][facing])
    return f"{cp['angle'][pose]}, {view}" if pose else view


def describe(char, tpl, angle_class, facing, framing, outfit, expression, makeup, scene, lighting, pose=None,
             scene_text=None):
    """套 caption_template：a photo of lnaxv, a woman {description}。
    scene_text：訓練場景清單以外的場景（測試 prompt 用）直接給文字；否則用 caption_phrases 的 scene。"""
    cp = tpl["caption_phrases"]
    desc = tpl["caption_description"].format(
        angle=angle_phrase(cp, angle_class, facing, pose), framing=cp["framing"][framing], outfit=outfit,
        expression=cp["expression"][expression], makeup=makeup,
        scene=scene_text if scene_text else cp["scene"][scene], lighting=cp["lighting"][lighting])
    return char["caption_template"].format(description=desc)


def check_caption(text, char):
    problems = []
    tw = char["trigger_word"]
    if text.startswith(tw) or f" {tw}" not in text:
        problems.append("觸發詞不在句中或前面沒有空格")
    if len(re.findall(rf"\b{re.escape(tw)}\b", text)) != 1:
        problems.append("觸發詞出現次數不是 1")
    for trait in char["fixed_traits"]["text"]:
        if trait.lower() in text.lower():
            problems.append(f"含固定特徵「{trait}」")
    return problems

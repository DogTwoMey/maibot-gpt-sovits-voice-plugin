"""跨语种语音合成的提示词、脚本合法性检查与译文 JSON 提取。"""

from typing import Any, Dict, List

import json
import re
import unicodedata


VOICE_LANGUAGES: Dict[str, str] = {"ja": "日语", "en": "英语", "ko": "韩语"}


def voice_language_prompt(language: str) -> str:
    """返回非中文目标语音模型所需的翻译约束说明。"""
    if language in {"zh", "yue"}:
        return ""
    target = VOICE_LANGUAGES[language]
    return (
        f"当前语音模型的目标语言为{target}（{language}）。先按现有人设组织要表达的内容，"
        f"再将要生成语音的内容完整翻译成{target}。"
        "译文保留原意、称呼和每句情绪，人名采用目标语言的惯用译法；"
        "不要夹带翻译说明或语言标签。文字回复仍使用当前对话语言。"
    )


def validate_voice_language(text: str, language: str) -> None:
    """校验待合成译文是否属于目标语言文字体系（允许外来缩写与纯汉字日语短句）。"""
    if language in {"zh", "yue"}:
        return
    if language not in VOICE_LANGUAGES:
        raise ValueError(f"不支持的语音目标语言：{language}")
    scripts = [unicodedata.name(char, "") for char in text if char.isalpha()]
    if not scripts:
        raise ValueError(f"语音译文不包含有效字母或文字：{text!r}")
    if language == "ja":
        allowed = ("HIRAGANA", "KATAKANA", "CJK", "IDEOGRAPHIC", "LATIN")
        has_ja = any(any(tag in name for tag in ("HIRAGANA", "KATAKANA", "CJK", "IDEOGRAPHIC")) for name in scripts)
        valid = has_ja and all(any(tag in name for tag in allowed) for name in scripts)
    elif language == "ko":
        allowed = ("HANGUL", "CJK", "IDEOGRAPHIC", "LATIN")
        has_ko = any("HANGUL" in name for name in scripts)
        valid = has_ko and all(any(tag in name for tag in allowed) for name in scripts)
    else:
        valid = all("LATIN" in name for name in scripts)
    if not valid:
        raise ValueError(f"语音文本必须使用{VOICE_LANGUAGES[language]}，请完整翻译后再合成")


def extract_json_array(raw: str) -> List[Any]:
    """从可能包裹 Markdown 围栏的模型响应中提取 JSON 数组。"""
    text = raw.strip()
    fenced = re.search(r"```(?:json|JSON)?\s*(\[[\s\S]*?\])\s*```", text)
    candidate = fenced.group(1) if fenced else text
    if not fenced:
        start, end = candidate.find("["), candidate.rfind("]")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    parsed = json.loads(candidate)
    if not isinstance(parsed, list):
        raise ValueError("翻译响应根类型必须是 JSON 数组")
    return parsed

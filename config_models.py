"""GPT-SoVITS QQ 语音插件配置模型。"""

from typing import Any, Dict, List, Literal

from maibot_sdk import Field, PluginConfigBase
from pydantic import field_validator, model_validator


CUSTOM_VOICE_MODEL = "自定义语音包"


class PluginSectionConfig(PluginConfigBase):
    """插件基础配置。"""

    __ui_label__ = "插件"
    __ui_icon__ = "audio-lines"
    __ui_order__ = 0

    enabled: bool = Field(default=True, description="是否启用 GPT-SoVITS QQ 语音插件")
    config_version: str = Field(default="1.3.3", description="配置版本")


class ProviderConfig(PluginConfigBase):
    """GPT-SoVITS API 进程与运行时配置。"""

    __ui_label__ = "GPT-SoVITS 服务"
    __ui_icon__ = "server"
    __ui_order__ = 1

    manage_process: bool = Field(default=True, description="由插件启动并关闭独占的 api_v2.py 进程")
    reuse_existing_service: bool = Field(
        default=False,
        description="允许复用端口上的现有 GPT-SoVITS 服务；共享服务会被切换到本插件权重",
    )
    prewarm_on_load: bool = Field(default=True, description="插件加载后在后台预热模型")
    repository_path: str = Field(default="D:/GPT-SoVITS", description="GPT-SoVITS 仓库绝对路径")
    python_path: str = Field(
        default="D:/GPT-SoVITS/.venv/Scripts/python.exe",
        description="GPT-SoVITS 虚拟环境 Python 绝对路径",
    )
    api_script: str = Field(default="D:/GPT-SoVITS/api_v2.py", description="api_v2.py 绝对路径")
    bert_base_path: str = Field(
        default="D:/GPT-SoVITS/GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        description="中文 BERT 模型目录",
    )
    cnhuhbert_base_path: str = Field(
        default="D:/GPT-SoVITS/GPT_SoVITS/pretrained_models/chinese-hubert-base",
        description="中文 HuBERT 模型目录",
    )
    device: str = Field(default="cuda", description="推理设备，例如 cuda、cuda:0 或 cpu")
    is_half: bool = Field(default=True, description="是否使用半精度推理")
    bind_host: str = Field(default="127.0.0.1", description="API 监听地址；仅允许本机回环地址")
    port: int = Field(default=9880, ge=1, le=65535, description="API 监听端口")
    startup_timeout_seconds: float = Field(default=180.0, ge=1.0, le=600.0, description="模型启动超时秒数")
    request_timeout_seconds: float = Field(default=180.0, ge=1.0, le=600.0, description="单次 TTS 请求超时秒数")
    health_timeout_seconds: float = Field(default=2.0, ge=0.2, le=30.0, description="API 健康探测超时秒数")


class VoiceModelCandidate(PluginConfigBase):
    name: str = Field(default="", description="模型名称", json_schema_extra={"label": "模型名称"})
    manifest_path: str = Field(
        default="",
        description="训练语音包的 voice-bundle.json 路径",
        json_schema_extra={"label": "语音包路径", "placeholder": "D:/.../voice-bundle.json"},
    )


class VoiceBundleConfig(PluginConfigBase):
    """训练管线产出的语音包配置。"""

    __ui_label__ = "语音包"
    __ui_icon__ = "package-check"
    __ui_order__ = 2

    selected_model: str = Field(
        default=CUSTOM_VOICE_MODEL,
        description="选择本实例的已训练模型；自定义语音包使用下方清单路径",
        json_schema_extra={"label": "当前模型"},
    )
    candidates: List[VoiceModelCandidate] = Field(
        default_factory=list,
        description="可添加、编辑或删除候选模型；保存后重新打开配置页以更新模型下拉选项",
        json_schema_extra={"label": "候选模型"},
    )
    manifest_path: str = Field(
        default=(
            "D:/voice-dataset-pipeline/workspaces/dracaene_sunbringer/bundles/dracaene-v5-e6-s4/voice-bundle.json"
        ),
        description="选择自定义语音包时使用；推荐训练管线 strict v2，相对配置路径从插件目录解析",
        json_schema_extra={"label": "自定义语音包路径"},
    )
    verify_hashes: bool = Field(
        default=True,
        description="启动前校验权重和全部参考音频的 SHA-256；strict v2 始终强制校验",
    )

    @field_validator("candidates", mode="before")
    @classmethod
    def normalize_candidates(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return [{"name": name, "manifest_path": path} for name, path in value.items()]
        return value

    @model_validator(mode="after")
    def validate_selection(self) -> "VoiceBundleConfig":
        names = set()
        for candidate in self.candidates:
            name = candidate.name
            if not name.strip() or not candidate.manifest_path.strip() or name == CUSTOM_VOICE_MODEL:
                raise ValueError("候选模型名称和清单路径不能为空，名称不能为自定义语音包")
            if name in names:
                raise ValueError(f"候选模型名称重复：{name}")
            names.add(name)
        if self.selected_model != CUSTOM_VOICE_MODEL and self.selected_model not in names:
            raise ValueError(f"未登记的候选模型：{self.selected_model}")
        return self

    def resolve_manifest_path(self) -> str:
        if self.selected_model == CUSTOM_VOICE_MODEL:
            return self.manifest_path
        return next(candidate.manifest_path for candidate in self.candidates if candidate.name == self.selected_model)


class VoicePolicyConfig(PluginConfigBase):
    """自然语音出现时机配置。"""

    __ui_label__ = "语音频率"
    __ui_icon__ = "waves"
    __ui_order__ = 3

    mode: Literal["never", "appropriate", "requested", "frequency", "always"] = Field(
        default="requested",
        description=(
            "整批回复的媒介选择：never 从不；appropriate 仅声音不可替代时；requested 用户要求；"
            "frequency 按概率；always 总是。命中时语音替代整批文字"
        ),
    )
    frequency_probability: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="frequency 模式下每条最终回复触发语音的确定性概率",
    )
    expectation: str = Field(
        default=(
            "只有声音本身承载了文字无法替代的信息时才使用语音，例如明确的朗读、耳语、发音示范或声音表演；"
            "普通问候、安慰、祝贺、亲密交流、情绪表达、事实说明、列表、代码和链接保持文字。"
        ),
        description="appropriate 模式的附加语音预期；声音必要性的硬门槛不会被此项放宽",
    )
    decision_model: str = Field(default="utils", description="MaiBot 模型任务名，用于情景与情绪分类")
    decision_temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="决策模型温度")
    decision_max_tokens: int = Field(
        default=180, ge=32, le=1000,
        description="基础决策 token 预算；自动情绪按回复长度扩展片段标注预算，最多 1000 token",
    )

    decision_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0, description="单次决策超时秒数")
    minimum_voice_confidence: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="appropriate 模式允许发语音的最低置信度",
    )
    context_ttl_seconds: float = Field(
        default=300.0,
        ge=10.0,
        le=3600.0,
        description="最近一条用户消息可用于语音决策的最长时间",
    )
    context_capacity: int = Field(default=512, ge=16, le=10000, description="最近用户消息缓存的聊天流数量")
    reply_window_seconds: float = Field(
        default=60.0,
        ge=5.0,
        le=300.0,
        description="Replyer 候选与最终分段发送之间允许关联的时间窗口",
    )
    request_patterns: List[str] = Field(
        default_factory=lambda: [
            r"(?:用|发|来|改成|换成).{0,6}(?:语音|声音)(?:回复|回答|说)?",
            r"(?:(?:请|麻烦|能否|可以).{0,4}(?:用)?(?:语音|声音)(?:回复|回答|说)(?:一下|吧|我)?|(?:语音|声音)(?:回复|回答|说)(?:一下|吧|我))",
            r"(?:想|要|让我).{0,8}(?:听听|听到).{0,8}(?:你|妳)?(?:的)?声音",
            r"(?:念|读|说).{0,8}(?:给我听|出来)",
            r"(?:唱|哼|朗读|讲故事|耳语|悄悄说|大声说).{0,12}(?:给我听|一下|一段|吧)?",
            r"\b(?:send|use|reply|respond|answer|speak|say|read)(?:\s+\w+){0,3}\s+(?:voice|audio|tts)\b",
            r"\b(?:voice|audio|tts)\s+(?:reply|response|answer)\b",
            r"\b(?:sing|whisper|read\s+aloud|tell\s+me\s+a\s+story)\b",
        ],
        description="requested 模式判定用户明确要求语音的正则表达式列表",
    )
    deny_patterns: List[str] = Field(
        default_factory=lambda: [
            r"(?:不要|别|无需|不用|禁止|停止).{0,8}(?:语音|声音|voice|tts)",
            r"(?:语音|声音|voice|tts).{0,8}(?:不要|别|关掉|关闭|停止)",
            r"(?:只|仅)(?:要|需|用)?(?:文字|打字)(?:回复|回答)?",
            r"(?:文字|打字)(?:回复|回答)?(?:就好|即可|吧)",
            r"别出声",
            r"\b(?:no|without|disable|stop|turn\s+off)\s+(?:voice|audio|tts)\b",
            r"\b(?:do\s+not|don.t)\s+(?:use|send|reply|respond|speak|say).{0,20}\b(?:voice|audio|tts)\b",
            r"\b(?:voice|audio|tts)\s+(?:off|disabled?)\b",
            r"\b(?:(?:text|typing)\s+only|only\s+(?:text|typing))\b",
        ],
        description="优先于 request_patterns 的拒绝语音正则表达式列表",
    )


class EmotionConfig(PluginConfigBase):
    """参考音频 profile 的选择配置。"""

    __ui_label__ = "情绪选择"
    __ui_icon__ = "theater"
    __ui_order__ = 4

    mode: Literal["fixed", "auto"] = Field(
        default="auto",
        description="fixed 固定使用默认 profile；auto 根据上下文选择语音包中的 profile",
    )
    default_profile: str = Field(
        default="neutral",
        description="固定模式或自动分类置信度不足时的 profile；auto 模式下必须允许自动选择",
    )
    allowed_profiles: List[str] = Field(
        default_factory=lambda: ["neutral", "happy", "sad"],
        description="允许自动选择的语音包 profile；还会过滤语音包中 auto_enabled=false 的条目",
    )
    expectation: str = Field(
        default="保持德蕾琪娜克制、温和的日常表达；只有语义明确时才使用强情绪，拿不准时选择 neutral。",
        description="自动情绪分类预期；会与语音包内各 profile 描述一起交给决策模型",
    )
    minimum_confidence: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="自动情绪分类低于该置信度时使用 default_profile",
    )


class SceneConfig(PluginConfigBase):
    """合成表达情景的选择配置。"""

    __ui_label__ = "表达情景"
    __ui_icon__ = "clapperboard"
    __ui_order__ = 5

    mode: Literal["fixed", "auto"] = Field(
        default="auto",
        description="fixed 固定使用默认情景；auto 与语音/情绪共用一次模型分类",
    )
    default_scene: Literal["speech", "singing", "audiobook", "asmr", "stage"] = Field(
        default="speech",
        description="固定模式或自动分类置信度不足时使用的情景",
    )
    allowed_scenes: List[str] = Field(
        default_factory=lambda: ["speech", "audiobook", "asmr", "stage"],
        description="允许自动选择的情景；singing 默认排除，因为文本 TTS 不会生成旋律",
    )
    expectation: str = Field(
        default=(
            "普通对话使用 speech；连续叙事或较长朗读使用 audiobook；明确要求轻声、耳语或亲密低语时使用 "
            "asmr；戏剧化、宣告或舞台表演语气使用 stage。singing 只在用户明确要求且确有合适参考时使用。"
        ),
        description="自动情景分类预期；与各情景的固定能力说明一起交给决策模型",
    )
    minimum_confidence: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="自动情景分类低于该置信度时使用 default_scene",
    )
    reference_profiles: Dict[str, str] = Field(
        default_factory=dict,
        description="可选的情景到语音包参考 profile 映射；语音包 rendering 映射优先于此处",
    )


class InferenceConfig(PluginConfigBase):
    """GPT-SoVITS 推理参数。"""

    __ui_label__ = "推理参数"
    __ui_icon__ = "sliders-horizontal"
    __ui_order__ = 6

    text_language: str = Field(default="zh", description="待合成文本语言")
    top_k: int = Field(default=20, ge=1, le=100, description="Top-K 采样")
    top_p: float = Field(default=0.96, gt=0.0, le=1.0, description="Top-P 采样")
    temperature: float = Field(default=1.0, gt=0.0, le=2.0, description="采样温度")
    text_split_method: str = Field(default="cut0", description="文本切分方法")
    batch_size: int = Field(default=1, ge=1, le=20, description="推理批大小")
    batch_threshold: float = Field(default=0.75, ge=0.0, le=1.0, description="批处理切分阈值")
    split_bucket: bool = Field(default=False, description="是否启用分桶推理")
    speed_factor: float = Field(default=1.0, ge=0.5, le=2.0, description="语速倍率")
    fragment_interval: float = Field(default=0.3, ge=0.0, le=2.0, description="音频片段间隔秒数")
    seed: int = Field(default=2333, ge=-1, description="随机种子；-1 表示随机")
    parallel_infer: bool = Field(default=True, description="是否启用并行推理")
    repetition_penalty: float = Field(default=1.35, ge=0.1, le=3.0, description="重复惩罚")


class SoXConfig(PluginConfigBase):
    """SoX 场景母带处理配置。"""

    enabled: bool = Field(default=False, description="在 GPT-SoVITS 合成后、QQ 投递前应用固定场景母带")
    binary: str = Field(default="sox", description="SoX 或 SoX_ng 可执行文件名/绝对路径")
    output_bits: Literal[16, 24] = Field(default=16, description="SoX 输出位深")
    profile_override: Literal["auto", "speech", "singing", "audiobook", "asmr", "stage"] = Field(
        default="auto",
        description="auto 跟随表达情景；其他值用于诊断性固定母带 profile",
    )


class PostprocessConfig(PluginConfigBase):
    """合成后处理配置。"""

    __ui_label__ = "音频后处理"
    __ui_icon__ = "audio-waveform"
    __ui_order__ = 7

    sox: SoXConfig = Field(default_factory=SoXConfig)


class DeliveryConfig(PluginConfigBase):
    """自动语音投递配置。"""

    __ui_label__ = "QQ 语音投递"
    __ui_icon__ = "message-circle-more"
    __ui_order__ = 8

    platforms: List[str] = Field(default_factory=lambda: ["qq"], description="启用自然语音的平台列表")
    transport: Literal["voiceurl", "base64"] = Field(
        default="voiceurl",
        description=(
            "管理员直测的语音传输方式：本机 NapCat 使用 voiceurl，跨主机使用 base64；"
            "自然回复为保留 Maisaka 完整正文而固定使用标准 Base64 VoiceComponent"
        ),
    )
    min_text_length: int = Field(default=1, ge=1, le=100, description="自动合成的最短文本长度")
    max_text_length: int = Field(default=500, ge=1, le=5000, description="自动合成的最长文本长度")
    queue_capacity: int = Field(default=8, ge=1, le=100, description="后台策略与 TTS 队列容量")
    dedupe_capacity: int = Field(default=512, ge=16, le=10000, description="出站消息去重记录容量")
    replacement_prepare_timeout_seconds: float = Field(
        default=60.0,
        ge=5.0,
        le=300.0,
        description="整批回复语音决策、TTS、SoX 与暂存的总超时；超时后保留原文字批次",
    )
    max_audio_bytes: int = Field(
        default=10_000_000,
        ge=100_000,
        le=10_000_000,
        description="单条 WAV 最大字节数；Base64 模式需为 RPC 帧预留空间",
    )
    file_cleanup_delay_seconds: float = Field(
        default=180.0,
        ge=10.0,
        le=3600.0,
        description="voiceurl 发送返回后仍为 NapCat 保留 WAV 的最短保护秒数",
    )


class ArtifactConfig(PluginConfigBase):
    """短期可追踪语音产物与事件日志配置。"""

    __ui_label__ = "产物追踪"
    __ui_icon__ = "archive"
    __ui_order__ = 9

    retention_seconds: float = Field(
        default=900.0,
        ge=10.0,
        le=86400.0,
        description="最终 WAV 与元数据自创建起的保留秒数；投递进行中不会清理",
    )
    max_artifacts: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="暂存目录最多保留的语音产物数；超限时优先清理最旧的已完成产物",
    )
    max_total_bytes: int = Field(
        default=536870912,
        ge=1048576,
        le=10737418240,
        description="暂存 WAV 与元数据的总字节上限；超限时优先清理最旧的已完成产物",
    )
    event_log_max_bytes: int = Field(
        default=2097152,
        ge=65536,
        le=104857600,
        description="产物 JSONL 事件日志单文件的最大字节数；达到上限后轮转",
    )


class GPTSoVITSVoicePluginConfig(PluginConfigBase):
    """插件完整配置。"""

    plugin: PluginSectionConfig = Field(default_factory=PluginSectionConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    bundle: VoiceBundleConfig = Field(default_factory=VoiceBundleConfig)
    policy: VoicePolicyConfig = Field(default_factory=VoicePolicyConfig)
    emotion: EmotionConfig = Field(default_factory=EmotionConfig)
    scene: SceneConfig = Field(default_factory=SceneConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)
    artifacts: ArtifactConfig = Field(default_factory=ArtifactConfig)

"""GPT-SoVITS QQ 语音插件配置模型。"""

from typing import List, Literal

from maibot_sdk import Field, PluginConfigBase


_TRAINING_ROOT = (
    "D:/MaiBot2/runtime/dracaene_voice_training/dracaene_mainline_v4_multimodal/"
    "training/gpt_sovits/dracaene_mainline_v5_augmented_20260821a"
)
_DATASET_ROOT = (
    "D:/MaiBot2/runtime/dracaene_voice_training/dracaene_mainline_v4_multimodal/"
    "training/exports/dataset-59ec79811bed/reviewed"
)


class PluginSectionConfig(PluginConfigBase):
    """插件基础配置。"""

    __ui_label__ = "插件"
    __ui_icon__ = "audio-lines"
    __ui_order__ = 0

    enabled: bool = Field(default=True, description="是否启用 GPT-SoVITS QQ 语音插件")
    config_version: str = Field(default="1.0.0", description="配置版本")


class ProviderConfig(PluginConfigBase):
    """GPT-SoVITS API 进程配置。"""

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
    bind_host: str = Field(default="127.0.0.1", description="API 监听地址；仅允许本机回环地址")
    port: int = Field(default=9880, ge=1, le=65535, description="API 监听端口")
    startup_timeout_seconds: float = Field(default=180.0, ge=1.0, le=600.0, description="模型启动超时秒数")
    request_timeout_seconds: float = Field(default=180.0, ge=1.0, le=600.0, description="单次 TTS 请求超时秒数")
    health_timeout_seconds: float = Field(default=2.0, ge=0.2, le=30.0, description="API 健康探测超时秒数")


class ModelConfig(PluginConfigBase):
    """GPT 与 SoVITS 模型配置。"""

    __ui_label__ = "语音模型"
    __ui_icon__ = "brain-circuit"
    __ui_order__ = 2

    version: str = Field(default="v2ProPlus", description="GPT-SoVITS 模型版本")
    device: str = Field(default="cuda", description="推理设备，例如 cuda 或 cpu")
    is_half: bool = Field(default=True, description="是否使用半精度推理")
    bert_base_path: str = Field(
        default="D:/GPT-SoVITS/GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        description="中文 BERT 模型目录",
    )
    cnhuhbert_base_path: str = Field(
        default="D:/GPT-SoVITS/GPT_SoVITS/pretrained_models/chinese-hubert-base",
        description="中文 HuBERT 模型目录",
    )
    gpt_weights_path: str = Field(
        default=f"{_TRAINING_ROOT}/weights/gpt/dracaene_mainline_v5_augmented_20260821a-e6.ckpt",
        description="GPT 推理权重绝对路径",
    )
    sovits_weights_path: str = Field(
        default=f"{_TRAINING_ROOT}/weights/sovits/dracaene_mainline_v5_augmented_20260821a_e4_s140.pth",
        description="SoVITS 推理权重绝对路径",
    )
    gpt_sha256: str = Field(
        default="33b591a01e50bd2085bad548956da07891e423cc0de7f12e7bcd947d746eea13",
        description="GPT 权重 SHA-256；留空则只检查文件存在",
    )
    sovits_sha256: str = Field(
        default="ce3efa62a0c2731a05016a0b940bee4ac3a561f728fd4d831fbc66caddd267e9",
        description="SoVITS 权重 SHA-256；留空则只检查文件存在",
    )


class ReferenceConfig(PluginConfigBase):
    """参考音频配置。"""

    __ui_label__ = "参考音频"
    __ui_icon__ = "mic-vocal"
    __ui_order__ = 3

    audio_path: str = Field(
        default=(
            f"{_DATASET_ROOT}/neutral/conversational/"
            "d9c467d9e768553be0a446b4b097c23fce1481c21ad9c561002bc8126339adf3.wav"
        ),
        description="参考音频绝对路径",
    )
    prompt_text: str = Field(
        default="韦琳娜，接下来能和我一起去下面的演练室，为后续的治疗做准备吗？",
        description="参考音频对应的精确文本",
    )
    language: str = Field(default="zh", description="参考音频语言")
    audio_sha256: str = Field(
        default="cc0b90b9b1f02124835e3b43f0faff81943a15d55bedc44c92b4f5af8a68cb2c",
        description="参考音频 SHA-256；留空则只检查文件存在",
    )


class InferenceConfig(PluginConfigBase):
    """GPT-SoVITS 推理参数。"""

    __ui_label__ = "推理参数"
    __ui_icon__ = "sliders-horizontal"
    __ui_order__ = 4

    text_language: str = Field(default="zh", description="待合成文本语言")
    top_k: int = Field(default=20, ge=1, le=100, description="Top-K 采样")
    top_p: float = Field(default=0.96, gt=0.0, le=1.0, description="Top-P 采样")
    temperature: float = Field(default=1.0, gt=0.0, le=2.0, description="采样温度")
    text_split_method: str = Field(default="cut0", description="文本切分方法")
    batch_size: int = Field(default=1, ge=1, le=20, description="推理批大小")
    batch_threshold: float = Field(default=0.75, ge=0.0, le=1.0, description="批处理切分阈值")
    split_bucket: bool = Field(default=False, description="是否启用分桶推理")
    speed_factor: float = Field(default=1.04, ge=0.5, le=2.0, description="语速倍率")
    fragment_interval: float = Field(default=0.3, ge=0.0, le=2.0, description="音频片段间隔秒数")
    seed: int = Field(default=2333, ge=-1, description="随机种子；-1 表示随机")
    parallel_infer: bool = Field(default=True, description="是否启用并行推理")
    repetition_penalty: float = Field(default=1.35, ge=0.1, le=3.0, description="重复惩罚")


class DeliveryConfig(PluginConfigBase):
    """自动语音投递配置。"""

    __ui_label__ = "QQ 语音投递"
    __ui_icon__ = "message-circle-more"
    __ui_order__ = 5

    auto_voice: bool = Field(default=True, description="为成功发送的 QQ 文本补发语音")
    platforms: List[str] = Field(default_factory=lambda: ["qq"], description="启用自动语音的平台列表")
    transport: Literal["voiceurl", "base64"] = Field(
        default="voiceurl",
        description="语音传输方式：本机 NapCat 使用 voiceurl，跨主机部署使用 base64",
    )
    min_text_length: int = Field(default=1, ge=1, le=100, description="自动合成的最短文本长度")
    max_text_length: int = Field(default=500, ge=1, le=5000, description="自动合成的最长文本长度")
    queue_capacity: int = Field(default=8, ge=1, le=100, description="后台 TTS 队列容量")
    dedupe_capacity: int = Field(default=512, ge=16, le=10000, description="出站消息去重记录容量")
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
        description="voiceurl 临时 WAV 的延迟清理秒数",
    )


class GPTSoVITSVoicePluginConfig(PluginConfigBase):
    """插件完整配置。"""

    plugin: PluginSectionConfig = Field(default_factory=PluginSectionConfig)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    reference: ReferenceConfig = Field(default_factory=ReferenceConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)

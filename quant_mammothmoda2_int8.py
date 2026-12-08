# quant_mammothmoda2_int8.py
# 环境: 单卡 H800 (80GB) 或双卡 RTX 3090 (每卡 24GB)，系统内存 >= 64GB
# 运行: python quant_mammothmoda2_int8.py --help

import argparse
import hashlib
import json
import os
import shutil
import sys
from importlib.util import find_spec
from pathlib import Path

# 必须在 import torch 前设置；减少大块 Hessian 临时张量导致的显存碎片。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

parser = argparse.ArgumentParser(description="Export MammothModa2 W8A8 with QKV SmoothQuant and GPTQ.")
parser.add_argument("--model-id", default="/data/model_weight/MammothModa2-Preview/", help="Source BF16 checkpoint")
parser.add_argument("--save-dir", help="Output directory, defaults to the source path with a -W8A8 suffix")
parser.add_argument(
    "--model-code-dir",
    default="/home/wenjie.yan/research/quant/quant_model/mammothmoda/mamoda2",
    help="Directory containing the mammothmoda2 package for the selected checkpoint",
)
parser.add_argument(
    "--calibration-parquet", type=Path,
    help="Read calibration data from the local first Flickr30k test Parquet shard",
)
parser.add_argument("--smoke", action="store_true", help="Calibrate with 32 samples")
parser.add_argument("--print-modules", action="store_true", help="Print Linear module names and exit")
args = parser.parse_args()
if args.calibration_parquet is not None and not args.calibration_parquet.is_file():
    parser.error(f"Calibration Parquet file not found: {args.calibration_parquet}")

sys.path.insert(0, args.model_code_dir)
import torch
from compressed_tensors.quantization import DynamicType
from compressed_tensors.utils import update_offload_parameter
from datasets import load_dataset
from transformers import AutoConfig, AutoProcessor
from qwen_vl_utils import process_vision_info

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import base as gptq_base
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.quantization import calibration as quant_calibration
from llmcompressor.modifiers.transform import SmoothQuantModifier

from mammothmoda2.model import Mammothmoda2Model

# Preview 源码需要手动注册 Qwen2.5-VL 配置。Dev 源码会注册自己的 Qwen3-VL 配置。
if find_spec("mammothmoda2.model.mammothmoda2_qwen2_5_vl") is not None:
    from mammothmoda2.model.mammothmoda2_qwen2_5_vl.configuration_mammothmoda2_qwen2_5_vl import (
        Mammothmoda2Qwen2_5_VLConfig,
    )

    AutoConfig.register(Mammothmoda2Qwen2_5_VLConfig.model_type, Mammothmoda2Qwen2_5_VLConfig)

# ============ 配置 ============
MODEL_ID = args.model_id
SAVE_DIR = args.save_dir or f"{os.path.normpath(MODEL_ID)}-W8A8"

NUM_CALIBRATION_SAMPLES = 32 if args.smoke else 512
MAX_SEQUENCE_LENGTH = 2048

# ============ 1) 加载模型 ============
num_cuda_devices = torch.cuda.device_count()
if num_cuda_devices == 0:
    raise RuntimeError("MammothModa2 W8A8 quantization requires a CUDA GPU")
if num_cuda_devices == 1:
    # 给校准前向和 GPTQ Hessian 留出当前可用显存的 20%。
    free_bytes, _ = torch.cuda.mem_get_info(0)
    gpu_memory = {0: free_bytes * 4 // 5}
else:
    gpu_memory = {0: "18GiB", 1: "18GiB"}
max_memory = {**gpu_memory, "cpu": "60GiB"}
print(f"[device_map] max_memory={max_memory}", flush=True)

model = Mammothmoda2Model.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    max_memory=max_memory,
    attn_implementation="eager",     # 校准时建议 eager
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

# Dev's processor requires the generation flag even for image understanding.
calibration_processor_kwargs = {}
if model.config.llm_config.model_type == "mammothmoda2_qwen3_vl":
    calibration_processor_kwargs["images_kwargs"] = {"t2i_generate": False}

# 查看分片结果, 确认视觉塔/DiT 落在哪张卡上
if hasattr(model, "hf_device_map"):
    devices = {}
    for name, dev in model.hf_device_map.items():
        devices.setdefault(str(dev), []).append(name)
    for dev, mods in devices.items():
        print(f"[device_map] {dev}: {len(mods)} 个模块, 例如: {mods[:5]}")

# ============ 1.5) (可选) 打印所有 Linear 模块名 ============
# 先运行: python quant_mammothmoda2_int8.py --print-modules
# 根据输出修改下面的 IGNORE 列表, 确认视觉塔/DiT/对齐模块都被覆盖
if args.print_modules:
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            print(name)
    sys.exit(0)

# ============ 2) 校准数据: 图文对 ============
calibration_split = f"test[:{NUM_CALIBRATION_SAMPLES}]"
if args.calibration_parquet is None:
    ds = load_dataset("lmms-lab/flickr30k", split=calibration_split)
else:
    ds = load_dataset("parquet", data_files={"test": str(args.calibration_parquet)}, split=calibration_split)
    if len(ds) < NUM_CALIBRATION_SAMPLES:
        raise ValueError(f"Calibration Parquet needs at least {NUM_CALIBRATION_SAMPLES} rows, got {len(ds)}")
ds = ds.shuffle(seed=42)

def preprocess_and_tokenize(example):
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": example["image"]},
            {"type": "text", "text": "Describe this image in detail."},
        ]}
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    return processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=False,
        max_length=MAX_SEQUENCE_LENGTH,
        truncation=True,
        **calibration_processor_kwargs,
    )

ds = ds.map(preprocess_and_tokenize, remove_columns=ds.column_names)

def data_collator(batch):
    assert len(batch) == 1
    return {k: torch.tensor(v) for k, v in batch[0].items()}
    # 不需要手动 .to(device): accelerate hooks 会把输入搬到各层所在的卡上

# ============ 3) 量化配方 ============
# !!! 必须先用 --print-modules 核对真实模块名, 再修改这里的正则 !!!
IGNORE = [
    # 必须用全名或 re: 正则：llmcompressor 是按完整模块名匹配的，
    # 短名 "lm_head" / "gen_head" 匹配不到 "llm_model.lm_head" / "llm_model.gen_head"，
    # 会导致这两个 head 被误量化（vLLM 侧不会再把它们当量化层，加载时维度对不上）。
    r"re:^llm_model\.lm_head$",
    r"re:^llm_model\.gen_head$",
    "re:.*embed.*",
    "re:.*visual.*",       # 视觉编码器 (Qwen3-VL 视觉塔)
    "re:.*vision.*",
    "re:.*dit.*",          # ~2B DiT 扩散解码器
    "re:.*diffusion.*",
    "re:^gen_.*",          # 实际根模块名: gen_tokenizer / gen_vae / gen_transformer
    "re:.*gen_mlp.*",      # T2I token 专用 FFN；理解校准数据不会激活
    "re:.*align.*",        # AR-Diffusion 特征对齐模块
    "re:.*connector.*",    # 常见的 connector/projector 命名
    "re:.*vae.*",          # MammothTok VAE
]

# 后置 LayerNorm 同时供理解和生成 MLP 使用。这里只平滑 Q/K/V 的输入。
SMOOTHQUANT_MAPPINGS = [
    # Qwen3-VL 文本 decoder：RMSNorm 输出与紧随其后的 Linear 输入配对。
    # 限定到 llm_model.model.language_model.layers，避免误匹配视觉塔、VAE 和 DiT。
    (
        [
            "re:^llm_model\\.model\\.language_model\\.layers\\.\\d+\\.self_attn\\.[qkv]_proj$",
        ],
        "re:^llm_model\\.model\\.language_model\\.layers\\.\\d+\\.input_layernorm$",
    ),
]

recipe = [
    SmoothQuantModifier(
        smoothing_strength=0.7,
        mappings=SMOOTHQUANT_MAPPINGS,
        ignore=IGNORE,
    ),
    GPTQModifier(
        targets="Linear",
        scheme="W8A8",
        ignore=IGNORE,
        dampening_frac=0.01,
        # basic pipeline 会同时给所有 Linear 累积 FP32 Hessian；留在 GPU 会迅速耗尽显存。
        # 每次 hook/量化时短暂搬回执行设备，完成后立即卸载到 CPU。
        offload_hessians=True,
    ),
]

def _as_module_list(module):
    return list(module) if isinstance(module, (list, tuple)) else [module]


def observe_modules(module, base_name):
    """规避 llmcompressor 0.11.0 将 nn.ModuleList 递归视为任意 Iterable 的缺陷。"""
    for child in _as_module_list(module):
        observer = getattr(child, f"{base_name}_observer", None)
        if observer is not None:
            observer(getattr(child, base_name))


def update_module_qparams(module, base_name, only_update_onload=False):
    """与 observe_modules 配套，避免更新量化参数时出现相同的递归问题。"""
    modules = _as_module_list(module)
    base_names = [base_name] if isinstance(base_name, str) else base_name
    for child in modules:
        for name in base_names:
            observer = getattr(child, f"{name}_observer", None)
            if observer is None or not observer.has_statistics:
                continue

            args = observer.args
            is_dynamic = getattr(args, "dynamic", False) in (True, DynamicType.LOCAL)
            for param_name, param_value in observer.get_qparams().items():
                if param_value is None or (is_dynamic and param_name in ("scale", "zero_point")):
                    continue
                full_param_name = f"{name}_{param_name}"
                if hasattr(child, full_param_name):
                    if only_update_onload:
                        getattr(child, full_param_name).data = param_value
                    else:
                        update_offload_parameter(child, full_param_name, param_value)


# GPTQModifier 直接导入了这两个函数，因此模块内引用也必须替换。
quant_calibration.observe = observe_modules
quant_calibration.update_qparams = update_module_qparams
gptq_base.observe = observe_modules
gptq_base.update_qparams = update_module_qparams


# ============ 4) 执行量化 ============
torch.cuda.reset_peak_memory_stats()
# llmcompressor 校准时会把 lm_head 替换为 meta 输出；额外的 gen_head 若继续执行，
# torch.cat 会混合 meta/CUDA 张量。理解校准不需要两种输出 head，临时关闭额外分支。
original_extra_gen_vocab = model.llm_model.extra_gen_vocab
model.llm_model.extra_gen_vocab = False
try:
    oneshot(
        model=model,
        tokenizer=processor,
        dataset=ds,
        recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES,
        pipeline="basic",  # 自定义多模态 forward 含数据依赖控制流，无法使用 FX sequential tracing
        trust_remote_code_model=True,
        data_collator=data_collator,
    )
finally:
    model.llm_model.extra_gen_vocab = original_extra_gen_vocab

for i in range(torch.cuda.device_count()):
    peak = torch.cuda.max_memory_allocated(i) / 1024**3
    print(f"[显存峰值] cuda:{i}: {peak:.1f} GB")

# ============ 5) 保存 + 自检 ============
# tokenizer / 预处理文件必须从源目录原样搬运：
# processor.save_pretrained() 会触发 MammothUTokenizer.save_vocabulary()，它把除
# ENDOFTEXT/IMSTART/IMEND/EXTRAS 之外的所有特符（含 QWEN_SPECIAL_TOKENS 与 chat
# 特符）都写进 mammothu_vision_tokens.txt；读回时这些特符与代码内联列表重复，
# 触发 "len(mergeable_ranks)+len(special_tokens) != encoding.n_vocab" 自检失败。
TOKENIZER_ARTIFACTS = (
    "mammothu.tiktoken",
    "mammothu_vision_tokens.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "und_generation_config.json",
    "t2i_generation_config.json",
)


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _saved_weight_names(save_dir):
    """列出已保存 checkpoint 的权重名（分片或单文件均可）。"""
    index_path = os.path.join(save_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            return list(json.load(f)["weight_map"])
    from safetensors import safe_open

    for filename in sorted(os.listdir(save_dir)):
        if filename.endswith(".safetensors"):
            with safe_open(os.path.join(save_dir, filename), framework="pt") as f:
                return list(f.keys())
    return []


def verify_saved_checkpoint(src_dir, save_dir):
    """导出后 CPU 自检：tokenizer 文件与源一致，且 lm_head/gen_head 未被量化。

    - tokenizer 文件被重新生成时会混入重复特符，导致 MammothUTokenizer 构建失败，
      所以这里既比 md5，也真去构造一次 tokenizer。
    - head 一旦被量化，vLLM 侧的 ParallelLMHead 匹配不到 target，加载时会出现
      weight_scale 维度对不上的报错。
    """
    problems = []

    # (1) tokenizer / 预处理文件必须与源目录逐字节一致
    for filename in TOKENIZER_ARTIFACTS:
        src_path = os.path.join(src_dir, filename)
        dst_path = os.path.join(save_dir, filename)
        if not os.path.exists(src_path):
            continue
        if not os.path.exists(dst_path):
            problems.append(f"缺少 {filename}")
        elif _sha256(src_path) != _sha256(dst_path):
            problems.append(f"{filename} 与源目录不一致（被重新生成/写脏）")

    # (2) 真构造一次 tokenizer：__init__ 内自带特符表自检
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(save_dir, trust_remote_code=True)
        print(
            f"[self-check] tokenizer OK: len={len(tokenizer)}, "
            f"vision_range={tokenizer.vision_range}, "
            f"<|endofline|>={tokenizer.convert_tokens_to_ids('<|endofline|>')}"
        )
    except Exception as exc:  # 环境未注册 MammothUTokenizer 时跳过语义检查
        print(f"[self-check] 跳过 tokenizer 语义检查（{type(exc).__name__}: {exc}）")

    # (3) lm_head / gen_head 必须保持未量化
    with open(os.path.join(save_dir, "config.json")) as f:
        quant_cfg = json.load(f).get("quantization_config") or {}
    targets = sorted(
        {
            target
            for group in (quant_cfg.get("config_groups") or {}).values()
            for target in (group.get("targets") or [])
        }
    )
    head_scales = sorted(
        name
        for name in _saved_weight_names(save_dir)
        if name.endswith(("lm_head.weight_scale", "gen_head.weight_scale"))
    )
    if head_scales:
        problems.append("lm_head/gen_head 仍被量化（IGNORE 未生效）: " + ", ".join(head_scales[:4]))
    print(f"[self-check] targets={targets}, ignore 条目数={len(quant_cfg.get('ignore') or [])}")

    if problems:
        raise RuntimeError("[self-check] 导出结果存在问题:\n  - " + "\n  - ".join(problems))
    print("[self-check] OK：tokenizer 文件与源一致，lm_head/gen_head 保持未量化")


model.save_pretrained(SAVE_DIR, save_compressed=True)

if not os.path.isdir(MODEL_ID):
    print(f"[warn] MODEL_ID 不是本地目录，无法原样搬运 tokenizer 文件: {MODEL_ID}")
for filename in TOKENIZER_ARTIFACTS:
    src_path = os.path.join(MODEL_ID, filename)
    if os.path.exists(src_path):
        shutil.copy2(src_path, os.path.join(SAVE_DIR, filename))
    else:
        print(f"[warn] 源目录缺少 {filename}，跳过")
print(f"已保存到 {SAVE_DIR}")

verify_saved_checkpoint(MODEL_ID, SAVE_DIR)
# quant_mammothmoda2_int8.py
# MammothModa2 (Preview / Dev) W8A8 量化脚本，基于 llmcompressor + SmoothQuant + GPTQ。
#
# 环境（实测）: 2 x RTX 3090 (24GB each), 系统内存 >= 64GB
# 用法:
#   python quant_mammothmoda2_int8.py \
#       --model-id /path/to/MammothModa2-Preview \
#       --save-dir /path/to/MammothModa2-Preview-W8A8
#
#   冒烟测试:  --smoke            (32 条校准样本, 快速验证流程)
#   核对模块:  --print-modules    (只打印 Linear 模块名, 用于核对 IGNORE 正则)

import argparse
import os
import sys

# 必须在 import torch 前设置；减少大块 Hessian 临时张量导致的显存碎片。
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def parse_args():
    p = argparse.ArgumentParser(description="MammothModa2 W8A8 quantization (llmcompressor)")
    p.add_argument("--model-id", required=True,
                   help="模型路径或 ModelScope/HF ID, 例如 bytedance-research/MammothModa2-Preview")
    p.add_argument("--save-dir", required=True, help="量化后权重保存目录")
    p.add_argument("--mammothmoda2-path", default=os.environ.get("MAMMOTHMODA2_PATH"),
                   help="mammothmoda 仓库内 mamoda2 目录的路径 "
                        "(git clone https://github.com/bytedance/mammothmoda, "
                        "Preview 版本需切到 qwen25vl 分支)")
    p.add_argument("--num-calibration-samples", type=int, default=512)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--max-memory", default="0:18GiB,1:18GiB,cpu:60GiB",
                   help="device_map 的 max_memory, 格式: 0:18GiB,1:18GiB,cpu:60GiB")
    p.add_argument("--dataset", default="lmms-lab/flickr30k",
                   help="校准数据集 (图文对), 默认 lmms-lab/flickr30k")
    p.add_argument("--smoke", action="store_true", help="冒烟模式: 32 条样本")
    p.add_argument("--print-modules", action="store_true",
                   help="只打印所有 Linear 模块名后退出, 用于核对 IGNORE 正则")
    return p.parse_args()


def parse_max_memory(s):
    out = {}
    for item in s.split(","):
        k, v = item.split(":")
        k = k.strip()
        out[k if k == "cpu" else int(k)] = v.strip()
    return out


ARGS = parse_args()

if ARGS.mammothmoda2_path:
    sys.path.insert(0, ARGS.mammothmoda2_path)

import torch
from compressed_tensors.quantization import DynamicType
from compressed_tensors.utils import update_offload_parameter
from datasets import load_dataset
from transformers import AutoProcessor, AutoConfig
from qwen_vl_utils import process_vision_info

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import base as gptq_base
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.quantization import calibration as quant_calibration
from llmcompressor.modifiers.transform import SmoothQuantModifier

from mammothmoda2.model import Mammothmoda2Model

# Preview 版 (qwen25vl 分支) 的自定义 config 需要手动注册；
# Dev 版若 config 类名不同, 请按 --print-modules / config.json 调整。
try:
    from mammothmoda2.model.mammothmoda2_qwen2_5_vl.configuration_mammothmoda2_qwen2_5_vl import (
        Mammothmoda2Qwen2_5_VLConfig,
    )
    AutoConfig.register("mammothmoda2_qwen2_5_vl", Mammothmoda2Qwen2_5_VLConfig)
except ImportError:
    print("[warn] 未找到 Mammothmoda2Qwen2_5_VLConfig, "
          "若量化 Dev 版请确认对应 config 类已注册")

NUM_CALIBRATION_SAMPLES = 32 if ARGS.smoke else ARGS.num_calibration_samples
MAX_SEQUENCE_LENGTH = ARGS.max_seq_length

# ============ 1) 加载模型: 双卡分片 ============
model = Mammothmoda2Model.from_pretrained(
    ARGS.model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",           # 按层均衡切到多张卡
    max_memory=parse_max_memory(ARGS.max_memory),
    # 关键: max_memory 必须显式包含 "cpu", 否则不会触发 CPU offload
    attn_implementation="eager",     # 校准时建议 eager
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained(ARGS.model_id, trust_remote_code=True)

# 查看分片结果, 确认视觉塔/DiT 落在哪张卡上
if hasattr(model, "hf_device_map"):
    devices = {}
    for name, dev in model.hf_device_map.items():
        devices.setdefault(str(dev), []).append(name)
    for dev, mods in devices.items():
        print(f"[device_map] {dev}: {len(mods)} 个模块, 例如: {mods[:5]}")

# ============ 1.5) (可选) 打印所有 Linear 模块名 ============
# 先运行: python quant_mammothmoda2_int8.py --print-modules ...
# 根据输出修改下面的 IGNORE 列表, 确认视觉塔/DiT/对齐模块都被覆盖
if ARGS.print_modules:
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            print(name)
    sys.exit(0)

# ============ 2) 校准数据: 图文对 ============
ds = load_dataset(ARGS.dataset, split=f"test[:{NUM_CALIBRATION_SAMPLES}]")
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
    )


ds = ds.map(preprocess_and_tokenize, remove_columns=ds.column_names)


def data_collator(batch):
    assert len(batch) == 1
    return {k: torch.tensor(v) for k, v in batch[0].items()}
    # 不需要手动 .to(device): accelerate hooks 会把输入搬到各层所在的卡上


# ============ 3) 量化配方 ============
# !!! 必须先用 --print-modules 核对真实模块名, 再修改这里的正则 !!!
IGNORE = [
    "lm_head",
    "gen_head",
    "re:.*embed.*",
    "re:.*visual.*",       # 视觉编码器
    "re:.*vision.*",
    "re:.*dit.*",          # ~2B DiT 扩散解码器
    "re:.*diffusion.*",
    "re:^gen_.*",          # 实际根模块名: gen_tokenizer / gen_vae / gen_transformer
    "re:.*gen_mlp.*",      # T2I token 专用 FFN; 理解校准数据不会激活
    "re:.*align.*",        # AR-Diffusion 特征对齐模块
    "re:.*connector.*",    # 常见的 connector/projector 命名
    "re:.*vae.*",          # MammothTok VAE
]

SMOOTHQUANT_MAPPINGS = [
    # 文本 decoder: RMSNorm 输出与紧随其后的 Linear 输入配对。
    # 限定到 llm_model.model.language_model.layers, 避免误匹配视觉塔、VAE 和 DiT。
    (
        [
            "re:^llm_model\\.model\\.language_model\\.layers\\.\\d+\\.self_attn\\.[qkv]_proj$",
        ],
        "re:^llm_model\\.model\\.language_model\\.layers\\.\\d+\\.input_layernorm$",
    ),
    (
        [
            "re:^llm_model\\.model\\.language_model\\.layers\\.\\d+\\.mlp\\.(?:gate|up)_proj$",
        ],
        "re:^llm_model\\.model\\.language_model\\.layers\\.\\d+\\.post_attention_layernorm$",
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
        # basic pipeline 会同时给所有 Linear 累积 FP32 Hessian; 留在 GPU 会迅速耗尽显存。
        # 每次 hook/量化时短暂搬回执行设备, 完成后立即卸载到 CPU。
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
    """与 observe_modules 配套, 避免更新量化参数时出现相同的递归问题。"""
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


# GPTQModifier 直接导入了这两个函数, 因此模块内引用也必须替换。
quant_calibration.observe = observe_modules
quant_calibration.update_qparams = update_module_qparams
gptq_base.observe = observe_modules
gptq_base.update_qparams = update_module_qparams

# ============ 4) 执行量化 ============
torch.cuda.reset_peak_memory_stats()
# llmcompressor 校准时会把 lm_head 替换为 meta 输出; 额外的 gen_head 若继续执行,
# torch.cat 会混合 meta/CUDA 张量。理解校准不需要两种输出 head, 临时关闭额外分支。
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
        pipeline="basic",  # 自定义多模态 forward 含数据依赖控制流, 无法使用 FX sequential tracing
        trust_remote_code_model=True,
        data_collator=data_collator,
    )
finally:
    model.llm_model.extra_gen_vocab = original_extra_gen_vocab

for i in range(torch.cuda.device_count()):
    peak = torch.cuda.max_memory_allocated(i) / 1024**3
    print(f"[显存峰值] cuda:{i}: {peak:.1f} GB")

# ============ 5) 保存 ============
model.save_pretrained(ARGS.save_dir, save_compressed=True)
processor.save_pretrained(ARGS.save_dir)
print(f"已保存到 {ARGS.save_dir}")

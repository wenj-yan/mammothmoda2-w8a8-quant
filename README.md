# MammothModa2 W8A8 Quantization

A minimal script for W8A8 quantization of [MammothModa2](https://github.com/bytedance/mammothmoda) using llmcompressor (SmoothQuant + GPTQ).

Quantized weights (ModelScope):

- Preview: [MammothModa2-Preview-W8A8](https://www.modelscope.cn/models/jattb2003/MammothModa2-Preview-W8A8)
- Dev: [MammothModa2-Dev-W8A8](https://www.modelscope.cn/models/jattb2003/MammothModa2-Dev-W8A8)

## Set up the quantization environment

Use Linux with Python 3.12, a CUDA-capable PyTorch installation, and at least 64 GB of system RAM. The script supports one 80 GB H800 or two 24 GB RTX 3090s. With one visible GPU, it budgets 80% of currently free GPU memory for model placement and allows CPU offload.

Create a dedicated environment from the quantization repository root. LLM Compressor 0.11.0 requires Transformers 4.56.1 through 4.57.6. MammothModa2 imports `AutoModelForVision2Seq`, which was removed in Transformers 5. The requirements also pin Diffusers to 0.36.0 and keep huggingface-hub below 1.0 so the packages can be installed together.

```bash
python3.12 -m venv "$HOME/venvs/mammoth-quant"
source "$HOME/venvs/mammoth-quant/bin/activate"
python -m pip install -r requirements.txt \
  'torch==2.11.0' 'torchvision==0.26.0'
python -m pip check
```

Use the official MammothModa source that matches the checkpoint. Dev uses the `main` branch and its `mamoda2/` directory. Preview uses the `qwen25vl` branch and its repository root. Pass the directory that directly contains the `mammothmoda2/` Python package to `--model-code-dir`. Pass the local BF16 checkpoint directory containing `config.json` and the original tokenizer files to `--model-id`.

## Quantize Dev on one H800

The example assumes your BF16 checkpoint is at `/root/autodl-fs/MammothModa2-Dev`. Adjust that path for your machine. Clone the source once and set these paths in the activated environment.

```bash
git clone --depth 1 --branch main https://github.com/bytedance/mammothmoda.git "$HOME/mammothmoda"
model_code_dir="$HOME/mammothmoda/mamoda2"
bf16_model="/root/autodl-fs/MammothModa2-Dev"
int8_model="/root/autodl-fs/MammothModa2-Dev-W8A8-qkv-sq"
```

### FlashAttention 2 during model import

The native DiT module loads FlashAttention 2 during import, even though this script calibrates the AR stage with eager attention. If you have a compatible wheel or a matching CUDA toolkit with `nvcc`, install the extension after PyTorch:

```bash
python -m pip install packaging ninja
MAX_JOBS=2 python -m pip install flash-attn --no-build-isolation
python -c "from flash_attn import flash_attn_func, flash_attn_varlen_func; print('FA2 import OK')"
```

#### AR calibration without a CUDA toolkit

If the container has no `nvcc` and no compatible FA2 wheel, apply this local patch to your [MammothModa source checkout](https://github.com/bytedance/mammothmoda/blob/main/mamoda2/mammothmoda2/model/mammothmoda2_dit/attention_processor.py). It defers both the attention kernel and the padding helper until the DiT actually calls them. Running the native FA2 DiT still requires FlashAttention 2.

```bash
python - "$model_code_dir" <<'PY_PATCH'
from pathlib import Path
import sys

path = Path(sys.argv[1]) / "mammothmoda2/model/mammothmoda2_dit/attention_processor.py"
source = path.read_text(encoding="utf-8")
if "def _load_fa2():" in source and "as apply_index" in source:
    print(f"FA2 is already loaded on demand in {path}")
    raise SystemExit(0)


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise SystemExit(f"Unexpected source in {path}. No changes written.")
    source = source.replace(old, new, 1)


replace_once("import math\n", "from functools import lru_cache, partial\nimport math\n")
replace_once(
    'flash_attn_func, flash_attn_varlen_func, pad_input, unpad_input = _lazy_imports("flash_attention_2")',
    """@lru_cache(maxsize=1)
def _load_fa2():
    return _lazy_imports("flash_attention_2")


def _call_fa2(index, *args, **kwargs):
    return _load_fa2()[index](*args, **kwargs)


flash_attn_func = partial(_call_fa2, 0)
flash_attn_varlen_func = partial(_call_fa2, 1)
pad_input = partial(_call_fa2, 2)
unpad_input = partial(_call_fa2, 3)""",
)
replace_once(
    "    from flash_attn.bert_padding import index_first_axis",
    """    def index_first_axis(*args, **kwargs):
        from flash_attn.bert_padding import index_first_axis as apply_index
        return apply_index(*args, **kwargs)""",
)
compile(source, str(path), "exec")
path.write_text(source, encoding="utf-8")
print(f"Updated {path}")
PY_PATCH
```

### Download calibration data separately

If the quantization host cannot reach Hugging Face, download the [first Flickr30k test shard](https://huggingface.co/datasets/lmms-lab-encoder/flickr30k/blob/main/data/test-00000-of-00009.parquet) (471 MB) on a machine with access:

```bash
hf download lmms-lab-encoder/flickr30k data/test-00000-of-00009.parquet \
  --repo-type dataset --local-dir ./flickr30k
```

Copy the Parquet file to the quantization host and append `--calibration-parquet /path/to/test-00000-of-00009.parquet` to the quantization command, before any `2>&1 | tee` redirection. The script will take the same first 32 or 512 rows and shuffle them with seed 42.

### Verify and export

First check that the native model imports and can see the GPU. The quantization requirements include the native imports `qwen_vl_utils`, `diffusers`, `tiktoken`, `einops`, and `addict`.

```bash
PYTHONPATH="$model_code_dir" python -c \
  "import torch; from mammothmoda2.model import Mammothmoda2Model; assert torch.cuda.is_available(); print('Import OK:', torch.cuda.get_device_name(0))"
```

Run the 32-sample smoke export to a separate directory before starting the 512-sample run. A successful model import confirms startup only. The smoke run checks that calibration and export finish.

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python quant_mammothmoda2_int8.py \
  --model-code-dir "$model_code_dir" \
  --model-id "$bf16_model" \
  --save-dir "${int8_model}-smoke" \
  --smoke 2>&1 | tee quant_dev_h800_smoke.log
```

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python quant_mammothmoda2_int8.py \
  --model-code-dir "$model_code_dir" \
  --model-id "$bf16_model" \
  --save-dir "$int8_model" \
  2>&1 | tee quant_dev_h800.log
```

Use `--print-modules` to inspect Linear module names before calibration.

SmoothQuant scales the Q/K/V inputs. The post-attention normalization is shared by the understanding and generation experts, so it is excluded from smoothing. GPTQ still applies W8A8 to the existing eligible Linear layers. To validate the export, set `MAMMOTH_MODA2_DEV_INT8_MODEL` to the new directory in your vLLM-Omni test environment.

## License

The code is Apache-2.0. The quantized weights follow the Apache-2.0 license of the upstream [MammothModa2](https://www.modelscope.cn/models/bytedance-research/MammothModa2-Preview).

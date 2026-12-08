# MammothModa2 W8A8 Quantization

A minimal script for W8A8 quantization of [MammothModa2](https://github.com/bytedance/mammothmoda) using llmcompressor (SmoothQuant + GPTQ).

Quantized weights (ModelScope):

- Preview: [MammothModa2-Preview-W8A8](https://www.modelscope.cn/models/jattb2003/MammothModa2-Preview-W8A8)
- Dev: [MammothModa2-Dev-W8A8](https://www.modelscope.cn/models/jattb2003/MammothModa2-Dev-W8A8)

## Set up the quantization environment

Use Linux with Python 3.12, a CUDA-capable PyTorch installation, and at least 64 GB of system RAM. The script supports one 80 GB H800 or two 24 GB RTX 3090s. With one visible GPU, it budgets 80% of currently free GPU memory for model placement and allows CPU offload.

Create a dedicated environment from the quantization repository root. LLM Compressor 0.11.0 requires Transformers 4.56.1 through 4.57.6. MammothModa2 imports `AutoModelForVision2Seq`, which was removed in Transformers 5.

```bash
python3.12 -m venv "$HOME/venvs/mammoth-quant"
source "$HOME/venvs/mammoth-quant/bin/activate"
python -m pip install -r requirements.txt \
  'transformers==4.57.6' 'torch==2.11.0' 'torchvision==0.26.0'
```

Use the official MammothModa source that matches the checkpoint. Dev uses the `main` branch and its `mamoda2/` directory. Preview uses the `qwen25vl` branch and its repository root. Pass the directory that directly contains the `mammothmoda2/` Python package to `--model-code-dir`. Pass the local BF16 checkpoint directory containing `config.json` and the original tokenizer files to `--model-id`.

## Quantize Dev on one H800

The example assumes your BF16 checkpoint is at `/root/autodl-fs/MammothModa2-Dev`. Adjust that path for your machine. Clone the source once, then check the import and CUDA availability in the activated environment.

```bash
git clone --depth 1 --branch main https://github.com/bytedance/mammothmoda.git "$HOME/mammothmoda"
model_code_dir="$HOME/mammothmoda/mamoda2"
bf16_model="/root/autodl-fs/MammothModa2-Dev"
int8_model="/root/autodl-fs/MammothModa2-Dev-W8A8-qkv-sq"

PYTHONPATH="$model_code_dir" python -c \
  "import torch, qwen_vl_utils; from mammothmoda2.model import Mammothmoda2Model; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

```bash
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python quant_mammothmoda2_int8.py \
  --model-code-dir "$model_code_dir" \
  --model-id "$bf16_model" \
  --save-dir "$int8_model" \
  2>&1 | tee quant_dev_h800.log
```

The full run uses 512 calibration samples. Use `--smoke` with a separate output directory for a 32-sample check. Use `--print-modules` to inspect Linear module names before calibration.

SmoothQuant scales the Q/K/V inputs. The post-attention normalization is shared by the understanding and generation experts, so it is excluded from smoothing. GPTQ still applies W8A8 to the existing eligible Linear layers. To validate the export, set `MAMMOTH_MODA2_DEV_INT8_MODEL` to the new directory in your vLLM-Omni test environment.

## License

The code is Apache-2.0. The quantized weights follow the Apache-2.0 license of the upstream [MammothModa2](https://www.modelscope.cn/models/bytedance-research/MammothModa2-Preview).

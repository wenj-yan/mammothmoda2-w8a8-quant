# MammothModa2 W8A8 Quantization

A minimal script for W8A8 quantization of [MammothModa2](https://github.com/bytedance/mammothmoda) using llmcompressor (SmoothQuant + GPTQ).

Quantized weights (ModelScope):

- Preview: [MammothModa2-Preview-W8A8](https://www.modelscope.cn/models/jattb2003/MammothModa2-Preview-W8A8)
- Dev: [MammothModa2-Dev-W8A8](https://www.modelscope.cn/models/jattb2003/MammothModa2-Dev-W8A8)

```bash
# Step 0: Make sure the GPUs are idle
nvidia-smi

# Step 1: Print module names, verify the IGNORE regex and sequential_targets class names
python quant_mammothmoda2_int8.py --print-modules | sort | awk -F'.' '{print $2}' | sort -u

# Step 2: Smoke test (32 samples, a few minutes), watch the dual-GPU memory peak
python quant_mammothmoda2_int8.py --smoke

# Step 3: Full quantization (512 samples, estimated 1-2 hours)
python quant_mammothmoda2_int8.py
```

## License

The code is Apache-2.0. The quantized weights follow the Apache-2.0 license of the upstream [MammothModa2](https://www.modelscope.cn/models/bytedance-research/MammothModa2-Preview).

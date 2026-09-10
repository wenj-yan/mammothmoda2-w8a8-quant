# upload_modelscope.py
# 将量化后的权重目录同步上传到 ModelScope 模型仓库。
#
# 前置:
#   pip install modelscope
#   在 https://modelscope.cn -> 个人中心 -> 访问令牌 获取 SDK token
#
# 用法:
#   MODELSCOPE_TOKEN=xxx python upload_modelscope.py \
#       --model-dir /path/to/MammothModa2-Preview-W8A8 \
#       --repo-id jattb2003/MammothModa2-Preview-W8A8
#
#   MODELSCOPE_TOKEN=xxx python upload_modelscope.py \
#       --model-dir /path/to/MammothModa2-Dev-W8A8 \
#       --repo-id jattb2003/MammothModa2-Dev-W8A8

import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="上传量化权重到 ModelScope")
    p.add_argument("--model-dir", required=True, help="量化后权重的本地目录")
    p.add_argument("--repo-id", required=True,
                   help="ModelScope 仓库 ID, 例如 jattb2003/MammothModa2-Dev-W8A8")
    p.add_argument("--commit-message", default="Upload W8A8 quantized weights")
    return p.parse_args()


def main():
    args = parse_args()

    token = os.environ.get("MODELSCOPE_TOKEN")
    if not token:
        sys.exit("请通过环境变量 MODELSCOPE_TOKEN 提供 ModelScope SDK token")

    if not os.path.isdir(args.model_dir):
        sys.exit(f"目录不存在: {args.model_dir}")

    from modelscope.hub.api import HubApi
    from modelscope import login

    login(token)
    api = HubApi()

    # 仓库不存在时自动创建 (私有或公开取决于网页端默认设置,
    # 如需公开请在 ModelScope 网页端仓库设置中调整可见性)
    try:
        api.create_model(args.repo_id)
        print(f"[info] 已创建仓库 {args.repo_id}")
    except Exception as e:
        print(f"[info] 仓库可能已存在, 跳过创建: {e}")

    print(f"[info] 开始上传 {args.model_dir} -> {args.repo_id}")
    api.upload_folder(
        repo_id=args.repo_id,
        folder_path=args.model_dir,
        commit_message=args.commit_message,
    )
    print(f"[done] 上传完成: https://www.modelscope.cn/models/{args.repo_id}")


if __name__ == "__main__":
    main()

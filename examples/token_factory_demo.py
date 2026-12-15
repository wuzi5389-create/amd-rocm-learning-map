"""AMD Token Factory 调用示例：文本问答 + Qwen 看图 + 端到端计时。

这是我实测时用的骨架代码。之前单次记录：Qwen 看图端到端 2.8 秒
（云端接口耗时，含网络往返；样本量 1，不代表平均水平，
更不是本地 AMD GPU 的跑分——后端型号平台没展示，我不猜）。

跑之前先设三个环境变量（以 Token Factory 控制台给的信息为准）：
    TOKEN_FACTORY_API_KEY    你的 key，只放环境变量，绝不写进仓库
    TOKEN_FACTORY_BASE_URL   OpenAI 兼容接口地址
    TOKEN_FACTORY_MODEL      模型名（可选，默认 qwen）

安装依赖：pip install openai
用法：
    python examples/token_factory_demo.py                 # 文本问答
    python examples/token_factory_demo.py <图片URL>        # 看图问答
"""

import os
import sys
import time

from openai import OpenAI


def make_client() -> OpenAI:
    api_key = os.environ.get("TOKEN_FACTORY_API_KEY")
    base_url = os.environ.get("TOKEN_FACTORY_BASE_URL")
    if not api_key or not base_url:
        raise SystemExit(
            "先设好 TOKEN_FACTORY_API_KEY 和 TOKEN_FACTORY_BASE_URL 再跑，"
            "key 不要硬编码进代码。"
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def ask_text(client: OpenAI, model: str, question: str) -> None:
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
    )
    elapsed = time.perf_counter() - start
    print(resp.choices[0].message.content)
    print(f"[文本问答] 端到端耗时 {elapsed:.2f} 秒")
    if resp.usage:
        print(f"[usage] 输入 {resp.usage.prompt_tokens} / 输出 {resp.usage.completion_tokens} tokens")


def ask_image(client: OpenAI, model: str, image_url: str, question: str) -> None:
    # 图片要么是公网可访问的 URL，要么转 base64 data URL；
    # 本地文件路径传给云端接口是没用的，这是我踩过的坑。
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
    )
    elapsed = time.perf_counter() - start
    print(resp.choices[0].message.content)
    print(f"[Qwen 看图] 端到端耗时 {elapsed:.2f} 秒（我的单次记录是 2.8 秒，供对照）")
    if resp.usage:
        print(f"[usage] 输入 {resp.usage.prompt_tokens} / 输出 {resp.usage.completion_tokens} tokens")


def main() -> None:
    client = make_client()
    model = os.environ.get("TOKEN_FACTORY_MODEL", "qwen")
    if len(sys.argv) > 1:
        ask_image(client, model, sys.argv[1], "这张图里有什么？用中文简要描述。")
    else:
        ask_text(client, model, "用一句话介绍 AMD ROCm 是什么。")


if __name__ == "__main__":
    main()

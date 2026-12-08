"""下载 FinRAG 支持的本地向量模型；运行时不依赖网络。"""
import argparse
from pathlib import Path
import shutil

MODELS = {
    'qwen': ('Qwen/Qwen3-Embedding-0.6B', 'Qwen3-Embedding-0.6B'),
    'bge': ('BAAI/bge-m3', 'bge-m3'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', choices=[*MODELS, 'both'], default=['both'],
                        help='默认下载 qwen 和 bge')
    parser.add_argument('--model-dir', type=Path, default=Path(__file__).resolve().parents[1] / '.models')
    args = parser.parse_args()
    from modelscope import snapshot_download

    names = list(MODELS) if not args.models or 'both' in args.models else args.models
    for name in names:
        model_id, dirname = MODELS[name]
        target = args.model_dir.resolve() / dirname
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f'下载 {model_id} -> {target}', flush=True)
        snapshot_download(model_id, local_dir=str(target))
        if name == 'bge':
            # FinRAG 使用 PyTorch 主权重；ModelScope 附带的 ONNX 副本另有约 2.1 GB。
            shutil.rmtree(target / 'onnx', ignore_errors=True)
        print(f'完成 {name}: {target}', flush=True)


if __name__ == '__main__':
    main()

"""M0：檢查 AI Toolkit 能否在原生 Windows 匯入（只匯入，不載入權重、不訓練）。

用法（train 環境）：
    C:\\Lumen\\envs\\train\\Scripts\\python.exe scripts\\train_import_check.py C:\\Lumen\\ai-toolkit
"""
import importlib
import sys
import time
import traceback

MODULES = [
    "torch", "torchvision", "diffusers", "transformers", "accelerate", "peft",
    "safetensors", "bitsandbytes", "torchao", "optimum.quanto", "lycoris",
    "toolkit.job", "toolkit.config_modules", "toolkit.models.base_model",
    "jobs.process", "extensions_built_in.diffusion_models.flux3.flux3",
]


def main():
    sys.path.insert(0, sys.argv[1])
    failed = []
    for name in MODULES:
        t0 = time.perf_counter()
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, "__version__", "")
            print(f"[OK]   {name:52s} {ver:24s} {time.perf_counter() - t0:5.1f}s")
        except Exception as e:
            failed.append(name)
            print(f"[FAIL] {name}: {type(e).__name__}: {e}")
            traceback.print_exc()

    import torch
    print(f"\ntorch {torch.__version__} CUDA {torch.version.cuda} "
          f"available={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'} "
          f"bf16={torch.cuda.is_bf16_supported() if torch.cuda.is_available() else '-'}")

    try:
        from extensions_built_in.diffusion_models.flux3.flux3 import Flux3Model
        from toolkit.util.get_model import get_model_class
        from toolkit.config_modules import ModelConfig
        cls = get_model_class(ModelConfig(name_or_path="black-forest-labs/flux-3-image-klein-base", arch="flux3"))
        print(f"registry: arch=flux3 -> {cls.__module__}.{cls.__name__} (Flux3Model={cls is Flux3Model})")
    except Exception as e:
        failed.append("registry")
        print(f"[FAIL] registry lookup: {type(e).__name__}: {e}")
        traceback.print_exc()

    print(f"\n結果：{len(MODULES) + 1 - len(failed)} 通過，{len(failed)} 失敗 {failed if failed else ''}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

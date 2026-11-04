import sys, torch
sys.path.insert(0, r"C:\Lumen\app\scripts\lumen")
import judge_dreamsim as jd
from safetensors.torch import load_file
m, pre = jd.load_model("cuda")
sd = load_file(str(jd.CKPT / "ensemble_lora" / "adapter_model.safetensors"))
names = dict(m.named_parameters())
lora = {k: v for k, v in names.items() if "lora_" in k}
adapters = sorted({k.split("lora_A.")[-1].split(".")[0] for k in lora if "lora_A." in k} | {k.split("lora_B.")[-1].split(".")[0] for k in lora if "lora_B." in k})
print("adapters in model:", adapters, "n lora params:", len(lora), "file tensors:", len(sd))
for a in adapters:
    b = [v for k, v in lora.items() if f"lora_B.{a}." in k]
    print(a, "lora_B nonzero tensors:", sum(int(x.abs().sum() > 0) for x in b), "/", len(b))
# compare loaded file tensors to model params (match by suffix)
match = 0; diff = 0
for k, v in sd.items():
    cand = [n for n in names if n.endswith(k.replace(".weight", ".default.weight").split("base_model.model.")[-1])]
    if cand:
        same = torch.allclose(names[cand[0]].detach().cpu().float(), v.float())
        match += same; diff += (not same)
print("file tensors matched to model params equal:", match, "unequal:", diff)
print("active adapter:", getattr(m, "active_adapter", None))

# 舊流程（Forge＋Pony）封存紀錄

> 2026-11-07 封存。原位置 `C:\Stable Diffusion` 由 Jacky 手動刪除。
> 用途：Ref1、Ref2 的來源工具。依 progress.md 11.4，舊流程只作「參考圖候選產生器」，生成圖不進資料集。
> 姊姊角色（以 Ref2 為基準）之後可能用同一套流程產生參考圖候選。

## 1. 重要限制

**重新安裝後不保證像素相同；生成結果只能當參考圖候選，不能當作 Ref1 可重現的證據。**

- 只封存模型權重與設定檔，沒有封存 Python 環境（`system\python`）與 Forge 程式碼。
  重新安裝時，torch cu121 wheel、從網址安裝的套件、一鍵包的下載內容都可能和當時不同。
- 「Ref1 可完全重現」的唯一證據是封存前的實測：m5_pony `20261023_run001` 在原環境重跑 Ref1，像素完全相同
  （progress.md 5.3）。該結論只適用於刪除前的原環境。
- Ref2 在原環境也**沒有**做過重現驗證。
- `randn_source = GPU`（預設），初始雜訊由 GPU 產生：換顯示卡或驅動也可能改變結果。
  原環境：RTX 4070 Ti，封存時驅動 617.42（Ref1 生成當時的驅動版本沒有紀錄）。

## 2. 封存內容

`L:\LumenData\models\pony\`（雜湊與比對結果見 `weights.json`；驗證程式 `scripts\lumen\verify_pony_weights.py`）

| 檔案 | 大小 | SHA-256 | 參數中的 hash | 用到 |
|---|---|---|---|---|
| `Stable-diffusion\lucentxlPonyByKlaabu_b20.safetensors` | 6,938,040,714 | `7a67cafac426f4c9021a5461e02159f9bd7d5f2ac7bf851eea387fa10412421f` | Model hash `7a67cafac4` | Ref1、Ref2 |
| `Lora\zy_AmateurStyle_v2.safetensors` | 456,484,080 | `e85ce7ea7ff86b1c242cead714d7315fea8972e66bcbd13bd2374561746d58be` | Lora hash `2a272eec8ad3` | Ref1、Ref2 |
| `Lora\Polaroid_Spirit_600-v1-e14.safetensors` | 228,455,044 | `dc667044cec1515afe33a9dab3e28024a7bccea42c50c9bd238694f565edc5ba` | Lora hash `361fa1826a99` | Ref1、Ref2 |
| `settings\config.json` | 1,217 | `62866e271431602c26a815f13b92657787339dbcb79e9eead2fe7e80845a6748` | — | 紀錄 |
| `settings\ui-config.json` | 105,021 | `3871a9da630f4f271fbe117c0f74df2dc5e2ea28348f7871a241039930a6d4c5` | — | 紀錄 |
| `settings\params.txt` | 1,246 | `e5ffe404eeb275cdab46b64ef5c5c7fce36e11bcd69a2df902693904706f354b` | — | 紀錄（最後一次生成，與 Ref1、Ref2 無關） |

- 來源與目的地的 SHA-256 完全一致；Model hash、Lora hash 與 Ref1、Ref2 內嵌參數一致。
- Hash 的算法：
  - Model hash：全檔 SHA-256 的前 10 碼
  - Lora hash（Forge `sd_forge_lora\network.py`）：優先用檔案內嵌的 `sshs_model_hash` 前 12 碼，沒有才算
    safetensors 張量部分的 SHA-256（addnet hash）
- **注意**：`zy_AmateurStyle_v2` 內嵌的 `sshs_model_hash`（`2a272eec8ad3…`）和實際張量的 addnet hash（`bd5f40509678`）
  不一致。檔案在寫入該欄位之後應該被修改過，因此 Lora hash 只能證明「是同一個檔名與內嵌欄位」。
  驗證檔案本身請以全檔 SHA-256 為準：這個檔案和原環境重現 Ref1 時用的是同一個（封存前後 C 槽檔案未變動）。
- 沒有封存，因為 Ref1、Ref2 都沒用到：
  - `CyberRealistic_Negative_PONY_V2-neg.safetensors`（embedding）：負面提示詞寫的是 `CyberRealisticNegative`，名稱不符，
    沒有被套用（參數中沒有 `TI hashes`）。重現時**不要**補放同名 embedding，否則結果會改變。
  - ControlNet：Ref2 參數的 `ControlNet 0` 為 `Module: None, Model: None`，沒有載入模型。
  - VAE：參數中沒有 `VAE`／`VAE hash`，使用 checkpoint 內建 VAE；`models\VAE` 只有說明檔。
  - hires fix、ADetailer、其他 LoRA：參數中沒有。ADetailer 沒有安裝；ReActor（`sd-webui-reactor-sfw`）有安裝，
    但參數中沒有紀錄。原環境以 `--disable-extra-extensions` 重現 Ref1，結果像素相同。
  - 其他模型（ponyDiffusionV6XL、zy_Realism_Enhancer_v2、ControlNet、insightface、放大模型等）：依 Jacky 決定不封存。
  - outputs（298 張不在 pony_pool 的圖，446 MB）：依 Jacky 決定不封存。pony_pool 97 張與 Ref1、Ref2 全部可在原 outputs
    找到（以像素 SHA-256 比對；Ref1 = `webui\log\images\00110-606420621.png`）。

## 3. Forge 版本

| 項目 | 值 |
|---|---|
| 安裝方式 | Forge 一鍵包 `webui_forge_cu121_torch231`（路徑 `C:\Stable Diffusion\Forge\webui_forge_cu121_torch231`） |
| git commit | `dfdcbab685e57677014f05a3309b48cc87383167`（2025-06-26，"Fix SD upscale Batch count (#2950)"），分支 `main` |
| `git describe` | `previous-669-gdfdcbab6` |
| 版本字串（Ref1、Ref2 參數） | `f2.0.1v1.10.1-previous-669-gdfdcbab6` |
| remote | `https://github.com/lllyasviel/stable-diffusion-webui-forge.git` |
| 額外擴充 | `extensions\sd-webui-reactor-sfw`（Ref1、Ref2 沒用到） |

## 4. 啟動方式與參數

### 4.1 一鍵包原本的啟動（`run.bat` → `environment.bat` → `webui\webui-user.bat` → `webui.bat`）

`environment.bat`
```bat
@echo off

set DIR=%~dp0system

set PATH=%DIR%\git\bin;%DIR%\python;%DIR%\python\Scripts;%PATH%
set PY_LIBS=%DIR%\python\Scripts\Lib;%DIR%\python\Scripts\Lib\site-packages
set PY_PIP=%DIR%\python\Scripts
set SKIP_VENV=1
set PIP_INSTALLER_LOCATION=%DIR%\python\get-pip.py
set TRANSFORMERS_CACHE=%DIR%\transformers-cache
```

`run.bat`
```bat
@echo off

call environment.bat

cd %~dp0webui
call webui-user.bat
```

`update.bat`（重現時**不要**執行，會 pull 到最新版）
```bat
@echo off

call environment.bat

git -C "%~dp0webui" pull 2>NUL
if %ERRORLEVEL% == 0 goto :done

git -C "%~dp0webui" reset --hard
git -C "%~dp0webui" pull

:done
pause
```

`webui\webui-user.bat`（COMMANDLINE_ARGS 為空）
```bat
@echo off

set PYTHON=
set GIT=
set VENV_DIR=
set COMMANDLINE_ARGS=

@REM Uncomment following code to reference an existing A1111 checkout.
@REM set A1111_HOME=Your A1111 checkout dir
@REM
@REM set VENV_DIR=%A1111_HOME%/venv
@REM set COMMANDLINE_ARGS=%COMMANDLINE_ARGS% ^
@REM  --ckpt-dir %A1111_HOME%/models/Stable-diffusion ^
@REM  --hypernetwork-dir %A1111_HOME%/models/hypernetworks ^
@REM  --embeddings-dir %A1111_HOME%/embeddings ^
@REM  --lora-dir %A1111_HOME%/models/Lora

call webui.bat
```

### 4.2 Lumen 的啟動腳本（`scripts\start_forge.ps1`，m5_pony 用）

API 模式、`--data-dir` 指到 L: 的本 run `forge_data\`；模型以 `--ckpt-dir`／`--lora-dir`／`--embeddings-dir`
**直接從 C: 讀取**（刪除 C:\Stable Diffusion 後無法使用，見第 8 節）。封存時的內容：

```powershell
# 以 API 模式（--api --nowebui，不開網頁介面）啟動舊工具 Forge（m5_pony；configs\m5_pony\experiment.yaml）
# - 不修改 C:\Stable Diffusion 的任何檔案：不經 webui-user.bat，參數只在命令列；
#   --data-dir 指到本 run 的 forge_data\（config.json、params.txt、快取寫在 L:），模型目錄直接指向原位置（只讀）
# - 不下載：--skip-prepare-environment、--skip-install、--skip-version-check、--no-download-sd-model、HF 離線
# - 不寫 .pyc（PYTHONDONTWRITEBYTECODE、-B）；只載入內建擴充（--disable-extra-extensions）
# 環境變數同 environment.bat（只在本程序內設定）。本腳本在前景執行 Forge，請以 Start-Process 啟動並導向 log。
# 用法：
#   Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','C:\Lumen\app\scripts\start_forge.ps1','-DataDir','L:\...\forge_data' -RedirectStandardOutput ... -WindowStyle Hidden
param(
    [Parameter(Mandatory = $true)][string]$DataDir,
    [int]$Port = 7861
)
$ErrorActionPreference = 'Stop'
if (-not $DataDir.ToUpper().StartsWith('L:')) { throw "DataDir 必須在 L:：$DataDir" }
$root = 'C:\Stable Diffusion\Forge\webui_forge_cu121_torch231'
$sys = "$root\system"
$webui = "$root\webui"
$env:PATH = "$sys\git\bin;$sys\python;$sys\python\Scripts;$env:PATH"
$env:PY_LIBS = "$sys\python\Scripts\Lib;$sys\python\Scripts\Lib\site-packages"
$env:PY_PIP = "$sys\python\Scripts"
$env:SKIP_VENV = '1'
$env:PIP_INSTALLER_LOCATION = "$sys\python\get-pip.py"
$env:TRANSFORMERS_CACHE = "$sys\transformers-cache"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TMP = 'C:\Lumen\tmp'; $env:TEMP = 'C:\Lumen\tmp'
Set-Location -LiteralPath $webui
& "$sys\python\python.exe" -B launch.py --api --nowebui --port $Port --data-dir $DataDir `
    --ckpt-dir "$webui\models\Stable-diffusion" --lora-dir "$webui\models\Lora" --embeddings-dir "$webui\embeddings" `
    --skip-prepare-environment --skip-install --skip-version-check --no-download-sd-model --disable-extra-extensions
exit $LASTEXITCODE
```

## 5. Python 環境

一鍵包有兩套 Python 3.10.6：

| 環境 | 路徑 | 是否使用 |
|---|---|---|
| **system\python**（一鍵包內建，pip 24.0） | `system\python\python.exe` | **實際使用的那一套**：`environment.bat` 設 `SKIP_VENV=1`，m5_pony 重現 Ref1 也用這一套 |
| webui\venv（pip 26.1.1） | `webui\venv\Scripts\python.exe`；基底 `C:\Users\s9701\AppData\Local\Programs\Python\Python310` | 沒有使用：只裝了 15 個套件（torch、torchvision 等），無法執行 Forge |

`pip freeze` 以 `python.exe -B -m pip freeze` 取得（不寫 .pyc；執行前後 `C:\Stable Diffusion` 全部 99,929 個項目的大小與
修改時間比對無差異）。

### 5.1 system\python（實際使用）

205 個套件。

```text
absl-py==2.4.0
accelerate==0.31.0
addict==2.4.0
aenum==3.1.15
aiofiles==23.2.1
aiohappyeyeballs==2.6.2
aiohttp==3.13.5
aiosignal==1.4.0
albumentations==1.4.3
altair==5.3.0
annotated-types==0.7.0
antlr4-python3-runtime==4.9.3
anyio==3.7.1
async-timeout==4.0.3
attrs==23.2.0
basicsr==1.4.2
bitsandbytes==0.45.3
blendmodes==2022
certifi==2024.2.2
cffi==2.0.0
charset-normalizer==3.3.2
clean-fid==0.1.35
click==8.1.7
clip @ https://github.com/openai/CLIP/archive/d50d76daa670286dd6cacf3bcd80b5e4823fc8e1.zip#sha256=b5842c25da441d6c581b53a5c60e0c2127ebafe0f746f8e15561a006c6c3be6a
colorama==0.4.6
coloredlogs==15.0.1
colorlog==6.8.2
contourpy==1.2.0
cssselect2==0.9.0
cycler==0.12.1
Cython==3.0.8
deprecation==2.1.0
depth_anything @ https://github.com/huchenlei/Depth-Anything/releases/download/v1.0.0/depth_anything-2024.1.22.0-py2.py3-none-any.whl#sha256=26c1d38b8c3c306b4a2197d725a4b989ff65f7ebcf4fb5a96a1b6db7fbd56780
depth_anything_v2 @ https://github.com/MackinationsAi/UDAV2-ControlNet/releases/download/v1.0.0/depth_anything_v2-2024.7.1.0-py2.py3-none-any.whl#sha256=6848128867d1f7c7519d88df0f88bfab89100dc5225259c4d7cb90325c308c9f
diffusers==0.31.0
diskcache==5.6.3
easydict==1.11
einops==0.4.1
embreex==2.17.7.post4
exceptiongroup==1.2.0
facexlib==0.3.0
fastapi==0.104.1
ffmpy==0.3.1
filelock==3.13.1
filterpy==1.4.5
flatbuffers==25.12.19
fonttools==4.47.2
freetype-py==2.5.1
frozenlist==1.4.1
fsspec==2024.2.0
ftfy==6.1.3
future==0.18.3
fvcore==0.1.5.post20221221
gitdb==4.0.11
GitPython==3.1.32
gradio==4.40.0
gradio_client==1.2.0
gradio_imageslider==0.0.20
gradio_rangeslider==0.0.6
grpcio==1.60.1
h11==0.12.0
handrefinerportable @ https://github.com/huchenlei/HandRefinerPortable/releases/download/v1.0.1/handrefinerportable-2024.2.12.0-py2.py3-none-any.whl#sha256=1e6c702905919f4c49bcb2db7b20d334e8458a7555cd57630600584ec38ca6a9
httpcore==0.15.0
httpx==0.24.1
huggingface-hub==0.26.2
humanfriendly==10.0
idna==3.6
imageio==2.33.1
importlib-metadata==7.0.1
importlib_resources==6.5.2
inflection==0.5.1
insightface @ https://github.com/Gourieff/Assets/raw/main/Insightface/insightface-0.7.3-cp310-cp310-win_amd64.whl#sha256=47aa0571b2aadd8545d4bc7615dfbc374c10180c283b7ac65058fcb41ed4df86
intel-openmp==2021.4.0
iopath==0.1.9
Jinja2==3.1.3
joblib==1.3.2
jsonmerge==1.8.0
jsonschema==4.21.1
jsonschema-specifications==2023.12.1
kiwisolver==1.4.5
kornia==0.6.7
lark==1.1.2
lazy_loader==0.3
lightning-utilities==0.10.1
llvmlite==0.42.0
lmdb==1.4.1
loadimg==0.1.2
lxml==6.1.1
mapbox-earcut==1.0.1
Markdown==3.5.2
markdown-it-py==3.0.0
MarkupSafe==2.1.5
matplotlib==3.8.2
mdurl==0.1.2
mediapipe==0.10.35
mkl==2021.4.0
ml_dtypes==0.5.4
mpmath==1.3.0
multidict==6.0.5
networkx==3.2.1
numba==0.59.0
numpy==1.26.2
omegaconf==2.2.3
onnx==1.21.0
onnxruntime-gpu==1.17.1
open-clip-torch==2.20.0
opencv-contrib-python==4.9.0.80
opencv-python==4.10.0.84
opencv-python-headless==4.9.0.80
orjson==3.9.13
packaging==23.2
pandas==2.2.0
peft==0.13.2
piexif==1.1.3
Pillow==9.5.0
pillow-avif-plugin==1.4.3
platformdirs==4.2.0
portalocker==3.2.0
prettytable==3.9.0
propcache==0.5.2
protobuf==3.20.0
psutil==5.9.5
pycairo==1.29.0
pycollada==0.8
pycparser==3.0
pydantic==2.8.2
pydantic_core==2.20.1
pydub==0.25.1
Pygments==2.18.0
pyparsing==3.1.1
pyreadline3==3.4.1
python-dateutil==2.8.2
python-multipart==0.0.9
pytorch-lightning==1.9.4
pytz==2024.1
PyWavelets==1.5.0
pywin32==311
PyYAML==6.0.1
qudida==0.0.4
referencing==0.33.0
regex==2023.12.25
reportlab==4.5.1
requests==2.31.0
resize-right==0.0.2
rich==13.7.1
rlPyCairo==0.4.0
rpds-py==0.17.1
Rtree==1.2.0
ruff==0.5.5
safetensors==0.4.2
scikit-image==0.21.0
scikit-learn==1.4.0
scipy==1.12.0
semantic-version==2.10.0
sentencepiece==0.2.1
shapely==2.0.2
shellingham==1.5.4
six==1.16.0
smmap==5.0.1
sniffio==1.3.0
sounddevice==0.5.5
spandrel==0.3.4
spandrel_extra_arches==0.1.1
starlette==0.27.0
svg.path==6.3
svglib==1.6.0
sympy==1.12
tabulate==0.10.0
tb-nightly==2.16.0a20240204
tbb==2021.13.1
tensorboard-data-server==0.7.2
termcolor==3.3.0
tf_keras-nightly==2.16.0.dev2024020410
threadpoolctl==3.2.0
tifffile==2024.1.30
timm==1.0.27
tinycss2==1.5.1
tokenizers==0.20.3
tomesd==0.1.3
tomli==2.0.1
tomlkit==0.12.0
toolz==0.12.1
torch==2.3.1+cu121
torchdiffeq==0.2.3
torchmetrics==1.3.0.post0
torchsde==0.2.6
torchvision==0.18.1+cu121
tqdm==4.66.1
trampoline==0.1.2
transformers==4.46.1
trimesh==4.1.3
typer==0.12.3
typing_extensions==4.9.0
tzdata==2023.4
urllib3==2.2.0
uvicorn==0.27.0.post1
vhacdx==0.0.5
wcwidth==0.2.13
webencodings==0.5.1
websockets==11.0.3
Werkzeug==3.0.1
yacs==0.1.8
yapf==0.40.2
yarl==1.24.2
zipp==3.17.0
```

### 5.2 webui\venv（未使用）

15 個套件。

```text
filelock==3.29.0
fsspec==2026.4.0
intel-openmp==2021.4.0
Jinja2==3.1.6
MarkupSafe==3.0.3
mkl==2021.4.0
mpmath==1.3.0
networkx==3.4.2
numpy==2.2.6
pillow==12.2.0
sympy==1.14.0
tbb==2021.13.1
torch==2.3.1+cu121
torchvision==0.18.1+cu121
typing_extensions==4.15.0
```

## 6. 會影響生成結果的設定（config.json）

原 `webui\config.json` 的全文見 `L:\LumenData\models\pony\settings\config.json`。下面這些影響生成的設定，在 config.json 中
**都沒有設定**，因此是 Forge 預設值。Forge 遇到非預設值時會寫進圖片參數（括號內是參數裡的名稱）；Ref1、Ref2 的參數裡都沒有
這些欄位，結果一致。m5_pony 重現時用的 `forge_data\config.json`（L:）同樣沒有設定這些值。

| 設定 | 值（預設） | 參數名稱 |
|---|---|---|
| `eta_noise_seed_delta` | 0 | ENSD |
| `randn_source` | GPU | RNG |
| `sd_vae` | Automatic（checkpoint 內建） | VAE |
| `CLIP_stop_at_last_layers` | 1 | Clip skip |
| `emphasis` | Original | Emphasis |
| `token_merging_ratio` | 0.0 | Token merging ratio |
| `eta_ancestral` | 1.0（Ref1、Ref2 用 DPM++ 2M，不受影響） | Eta |
| `always_discard_next_to_last_sigma` | False | Discard penultimate sigma |
| `sgm_noise_multiplier` | False | SGM noise multiplier |
| `forge_unet_storage_dtype` | 未設定（Automatic） | — |
| `forge_additional_modules` | 未設定（沒有額外的 VAE／text encoder） | — |

config.json 裡有設定的值：
- `sd_model_checkpoint`: `lucentxlPonyByKlaabu_b20.safetensors`
- `forge_preset`: `xl`
- `forge_inference_memory`: 1024、`forge_async_loading`: `Queue`、`forge_pin_shared_memory`: `CPU`：只影響記憶體配置
- `sd_checkpoint_hash`: `67ab2fd8…`：這是 ponyDiffusionV6XL 的雜湊，不是 lucentxl（`7a67cafa…`）。是舊值沒更新，不影響生成
- 其他：ControlNet 擴充的介面設定、放大模型的 tile 設定（Ref1、Ref2 沒用到）

## 7. Ref1、Ref2 的完整生成參數

下面是 PNG 內嵌 `parameters` 的原文，空行與重複的 `Negative prompt:` 都原樣保留，重現時必須逐字使用。
兩張圖都是 832×1216 RGBA。

### 7.1 Ref1（`L:\LumenData\characters\luna\reference\ref1.png`）

摘要：seed 606420621、DPM++ 2M、Karras、50 steps、CFG 5、832×1216、lucentxlPonyByKlaabu_b20、
zy_AmateurStyle_v2 0.6、Polaroid_Spirit_600 1.0。

```text
<lora:zy_AmateurStyle_v2:0.6>
<lora:Polaroid_Spirit_600:1.0>

BREAK



score_9, score_8_up, score_7_up

BREAK




adult woman,
mid-to-late 20s woman,

mature feminine beauty,
naturally sensual,
soft elegance,


womanly confidence,
gentle confidence,

refined facial features,
elegant facial proportions,

slightly defined cheekbones,

warm feminine presence,
soft oval face,
gentle jawline,
defined chin,
slightly seductive,
confident expression,


large almond-shaped brown eyes,
long curled eyelashes,
soft warm eyes,

small delicate nose,

full soft pink lips,
gentle smile,

defined natural eyebrows,

soft layered hair,
middle-parted hair,
warm brown highlights,

soft feminine features,

mature feminine features,
womanly elegance,
naturally attractive,
confident adult woman,
soft sensual beauty,
slightly defined cheekbones

BREAK




long wavy brown hair,
soft layered hair,
middle-parted hair,

warm brown highlights,
soft face-framing strands,

slightly voluminous hair,
naturally flowing hair,
hair draped over one shoulder

BREAK




elegant soft glam makeup,
refined makeup,
subtle cat-eye eyeliner,
soft contouring,

defined natural eyebrows,
long curled eyelashes,

warm brown eyeshadow,

full soft pink lips,

soft glowing highlights on cheekbones and nose bridge,

fresh feminine appearance,
subtle seductive beauty,
soft cat-eye makeup

BREAK



soft confident smile,
gentle gaze,

quiet confidence,

composed expression,

warm feminine presence

BREAK



casual tank top

BREAK




3/4 side profile, looking at the side, head turned away from the camera,

BREAK



taken by a friend, candid environmental portrait, lifestyle photography,
BREAK




over shoulder view from behind, looking toward the hotel lobby entrance, head slightly turned,
BREAK





upper body portrait, waist-up shot, environment visible, natural framing, subject placed to one side

BREAK





luxury hotel lobby, modern, elegant interior, marble floor, large windows, soft natural daylight,



BREAK
Negative prompt: Negative prompt: CyberRealisticNegative, (cartoon, anime, 3d, plastic skin, unreal:1.3),looking at viewer,
direct eye contact,
centered face,
front-facing portrait
Steps: 50, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 5, Seed: 606420621, Size: 832x1216, Model hash: 7a67cafac4, Model: lucentxlPonyByKlaabu_b20, Lora hashes: "zy_AmateurStyle_v2: 2a272eec8ad3, Polaroid_Spirit_600: 361fa1826a99", Version: f2.0.1v1.10.1-previous-669-gdfdcbab6
```

### 7.2 Ref2（`L:\LumenData\characters\luna\reference\ref2.png`）

摘要：seed 1723927022、DPM++ 2M、Karras、30 steps、CFG 5、832×1216、lucentxlPonyByKlaabu_b20、
zy_AmateurStyle_v2 0.8、Polaroid_Spirit_600 1.2；ControlNet 單元未載入模型。
Ref2 用到的檔案和 Ref1 完全相同，沒有額外依賴。

```text
<lora:zy_AmateurStyle_v2:0.8>
<lora:Polaroid_Spirit_600:1.2>, score_9, score_8_up,
photo-realism,
instagram style photo,
real world photography,
amateur photo,
direct flash,
looking at viewer,
natural pose,
soft smile,
confident body language,
playful smile,
confident expression,
huge breasts,
soft glamorous makeup, defined natural eyebrows, warm brown eyes with mascara and subtle eyeliner, long curled lashes, natural peachy blush on cheeks, full lips with glossy nude pink lipstick, dewy flawless skin, soft glowing highlight on cheekbones and nose bridge, fresh and seductive look, slightly teasing expression.,
BREAK

Outfit: simple black bra, tight black underwear, minimal clothing, no distraction, covered breasts,
BREAK

Pose: upper body shot, single person perfectly centred, clean composition, natural standing position,
BREAK

Lighting & Atmosphere: bright even studio lighting, soft natural light, clean bright lighting, minimal shadows, 
BREAK

Photography Style: professional portrait photography, clean sharp details, realistic face texture, old faded polaroid,
Negative prompt: CyberRealisticNegative, (cartoon, anime, 3d, plastic skin, unreal:1.3)
Steps: 30, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 5, Seed: 1723927022, Size: 832x1216, Model hash: 7a67cafac4, Model: lucentxlPonyByKlaabu_b20, ControlNet 0: "Module: None, Model: None, Weight: 1.2, Resize Mode: Crop and Resize, Guidance Start: 0.0, Guidance End: 1.0, Pixel Perfect: False, Control Mode: Balanced, Hr Option: Both", Lora hashes: "zy_AmateurStyle_v2: 2a272eec8ad3, Polaroid_Spirit_600: 361fa1826a99", Version: f2.0.1v1.10.1-previous-669-gdfdcbab6
```

## 8. 重現步驟

> 再提醒一次：重新安裝後不保證像素相同。像素相同才能說「這次重現成功」；不相同時，產出只能當參考圖候選。

1. **安裝 Forge 到原路徑**：下載 Forge 一鍵包 `webui_forge_cu121_torch231`（GitHub lllyasviel/stable-diffusion-webui-forge
   的 one-click package），解壓縮到 `C:\Stable Diffusion\Forge\`，讓根目錄為
   `C:\Stable Diffusion\Forge\webui_forge_cu121_torch231`（路徑和原本一致；Lumen 腳本寫死這個路徑）。
   **不要**執行 `update.bat`。
2. **切到同一個 commit**：
   ```powershell
   $r = 'C:\Stable Diffusion\Forge\webui_forge_cu121_torch231'
   & "$r\system\git\bin\git.exe" -C "$r\webui" fetch origin
   & "$r\system\git\bin\git.exe" -C "$r\webui" checkout dfdcbab685e57677014f05a3309b48cc87383167
   ```
3. **安裝套件**：把第 5.1 節的清單存成 `requirements_frozen.txt`，安裝到 `system\python`（不是 venv）：
   ```powershell
   & "$r\system\python\python.exe" -m pip install -r requirements_frozen.txt --extra-index-url https://download.pytorch.org/whl/cu121
   ```
   torch、torchvision 必須是 `2.3.1+cu121`、`0.18.1+cu121`。安裝失敗或版本不同時要記錄下來，結果就不能宣稱是同一環境。
4. **放回模型**：從 `L:\LumenData\models\pony\` 複製到 `webui\models\Stable-diffusion\`、`webui\models\Lora\`，
   檔名不變，再對照 `weights.json` 驗證 SHA-256（`scripts\lumen\verify_pony_weights.py` 的算法）。
   **不要**放 CyberRealistic embedding（見第 2 節）。
5. **確認設定**：第 6 節的設定保持預設（全新安裝就是預設）。如果要用 `settings\config.json`，只參考第 6 節列出的值，
   不要整份覆蓋。
6. **重跑 Ref1**：用 `scripts\start_forge.ps1`（API 模式、`--disable-extra-extensions`）啟動，再用 `m5_pony.py` 的
   reproduce 流程，或直接把第 7.1 節的參數送到 `/sdapi/v1/txt2img`。
   參數必須逐字相同；確認回傳的版本字串是 `f2.0.1v1.10.1-previous-669-gdfdcbab6`，Model hash、Lora hashes 也和第 2 節一致。
7. **像素比對**：產出和 `ref1.png` 都轉成 RGB，比對像素 SHA-256（或逐像素差異）。
   - 完全相同：環境重現成功，可以當參考圖候選產生器使用，並且記錄這次驗證。
   - 不相同：記錄差異（最大像素差、ArcFace 對 Ref1 相似度），結果只能當參考圖候選，不能當作 Ref1 可重現的證據。
8. **生成的圖片**：Forge 的 `--data-dir`、outputs 依 CLAUDE.md 規則 12 寫到 `L:\LumenData`，不寫 C 槽。

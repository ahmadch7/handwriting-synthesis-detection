# M2 phase 1: download One-DM code, weights, glyph data, and the SD1.5 VAE.
# Log: hwsd\m2_setup.log  (git-ignored)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repo
Start-Transcript -Path (Join-Path $repo "m2_setup.log") -Force | Out-Null
$py = Join-Path $repo ".venv\Scripts\python.exe"
function Step($m) { Write-Host "`n===== $m =====" }

Step "CLONE ONE-DM"
New-Item -ItemType Directory -Force third_party | Out-Null
if (-not (Test-Path third_party\One-DM\.git)) {
    git clone --depth 1 https://github.com/dailenson/One-DM third_party\One-DM
}
Get-ChildItem third_party\One-DM | Select-Object Name

Step "PYTHON PACKAGES"
& $py -m pip install diffusers accelerate safetensors einops easydict omegaconf lmdb six gdown

Step "WEIGHTS (Google Drive folder: ckpt, OCR, ResNet18)"
$zoo = "third_party\One-DM\model_zoo"
New-Item -ItemType Directory -Force $zoo | Out-Null
if (-not (Test-Path "$zoo\One-DM-ckpt.pt")) {
    & $py -m gdown --folder "https://drive.google.com/drive/folders/10KOQ05HeN2kaR2_OCZNl9D_Kh1p8BDaa" -O $zoo
}
Get-ChildItem $zoo -Recurse -File | ForEach-Object { "{0}  {1:N1} MB" -f $_.FullName.Replace($repo,''), ($_.Length/1MB) }

Step "ENGLISH DATA (Google Drive folder: unifont glyphs + IAM64 samples)"
$dl = "third_party\One-DM\data_download"
New-Item -ItemType Directory -Force $dl | Out-Null
if (-not (Get-ChildItem $dl -Recurse -File -ErrorAction SilentlyContinue)) {
    & $py -m gdown --folder "https://drive.google.com/drive/folders/108TB-z2ytAZSIEzND94dyufybjpqVyn6" -O $dl
}
Get-ChildItem $dl -Recurse -File | ForEach-Object { "{0}  {1:N1} MB" -f $_.FullName.Replace($repo,''), ($_.Length/1MB) }
# Unzip any zips into One-DM\data (tar ships with Windows 10+)
New-Item -ItemType Directory -Force third_party\One-DM\data | Out-Null
Get-ChildItem $dl -Recurse -Filter *.zip | ForEach-Object { tar -xf $_.FullName -C third_party\One-DM\data }
"unifont.pickle found at:"
Get-ChildItem third_party\One-DM -Recurse -Filter unifont.pickle | ForEach-Object FullName
"Top of One-DM\data:"
Get-ChildItem third_party\One-DM\data | Select-Object Name

Step "VAE (Stable Diffusion 1.5, from Hugging Face)"
# runwayml/stable-diffusion-v1-5 was taken down; this is the official re-upload.
& $py -c "from diffusers import AutoencoderKL; v=AutoencoderKL.from_pretrained('stable-diffusion-v1-5/stable-diffusion-v1-5', subfolder='vae'); print('VAE OK, params:', sum(p.numel() for p in v.parameters()))"

Step "M2_SETUP_DONE"
Stop-Transcript | Out-Null

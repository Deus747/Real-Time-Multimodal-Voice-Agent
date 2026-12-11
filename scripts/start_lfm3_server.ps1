<#
.SYNOPSIS
    Launches local llama-server for Liquid AI LFM3-Omni-2B on NVIDIA RTX 5060 Ti 16GB.
.DESCRIPTION
    All model weights, HF cache, and llama-server binaries stay strictly self-contained
    inside D:\projects\Wipro\models\.

    Verified upstream sources:
      - GGUF Repo: https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF
        * LFM3-Omni-2B-Q8_0.gguf (1.72 GiB)
        * mmproj-LFM3-Omni-2B-F16.gguf (0.88 GiB)
      - llama.cpp Windows Vulkan x64 (b13146, zero-JIT native Blackwell RTX 5060 Ti):
        * https://github.com/ggml-org/llama.cpp/releases/download/b13146/llama-b13146-bin-win-vulkan-x64.zip
      - llama.cpp Windows CUDA 12.4 x64 (b13146):
        * https://github.com/ggml-org/llama.cpp/releases/download/b13146/llama-b13146-bin-win-cuda-12.4-x64.zip
        * https://github.com/ggml-org/llama.cpp/releases/download/b13146/cudart-llama-bin-win-cuda-12.4-x64.zip
#>

[CmdletBinding()]
param(
    [ValidateSet("auto", "vulkan", "cuda")]
    [string]$Backend = "auto",
    [string]$Device = "auto",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8081,
    [int]$CtxSize = 8192,
    [int]$GpuLayers = 99,
    [string]$Quant = "Q8_0"
)

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ModelsDir = Join-Path $RepoRoot "models"
$VulkanDir = Join-Path $ModelsDir "bin_vulkan"
$CudaDir = Join-Path $ModelsDir "bin"
$LfmDir = Join-Path $ModelsDir "lfm3"

# Force all HuggingFace / cache paths strictly inside <repo_root>\models\
$env:MODELS_DIR = $ModelsDir
$env:HF_HOME = Join-Path $ModelsDir "hf_cache"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:TRANSFORMERS_CACHE = Join-Path $env:HF_HOME "transformers"
$env:TORCH_HOME = Join-Path $ModelsDir "torch_cache"
$env:XDG_CACHE_HOME = Join-Path $ModelsDir "cache"

$UseVulkan = $false
if ($Backend -eq "vulkan") {
    $UseVulkan = $true
} elseif ($Backend -eq "auto" -and (Test-Path (Join-Path $VulkanDir "llama-server.exe"))) {
    $UseVulkan = $true
}

$BinDir = if ($UseVulkan) { $VulkanDir } else { $CudaDir }
$LlamaServer = Join-Path $BinDir "llama-server.exe"
if (-not (Test-Path $LlamaServer)) {
    Write-Error "llama-server.exe not found at $LlamaServer. Run: .venv\Scripts\python.exe scripts\download_models.py --tier all"
    exit 1
}

$env:PATH = "$BinDir;$env:PATH"

$ModelFile = Join-Path $LfmDir "LFM3-Omni-2B-$Quant.gguf"
$MmprojF16 = Join-Path $LfmDir "mmproj-LFM3-Omni-2B-F16.gguf"
$MmprojQuant = Join-Path $LfmDir "mmproj-LFM3-Omni-2B-$Quant.gguf"
$MmprojFile = if (Test-Path $MmprojF16) { $MmprojF16 } elseif (Test-Path $MmprojQuant) { $MmprojQuant } else { $null }

$ResolvedDevice = $Device
if ($UseVulkan -and ($Device -eq "auto" -or -not $Device)) {
    $ResolvedDevice = "Vulkan0"
    try {
        $devLines = & $LlamaServer --list-devices 2>&1
        foreach ($line in $devLines) {
            if ($line -match '^\s*(Vulkan\d+):.*(NVIDIA|GeForce|RTX)') {
                $ResolvedDevice = $Matches[1]
                break
            }
        }
    } catch {
        $ResolvedDevice = "Vulkan0"
    }
}

$Args = @(
    "--host", $HostAddr,
    "--port", "$Port",
    "--ctx-size", "$CtxSize",
    "--n-gpu-layers", "$GpuLayers",
    "--reasoning", "off",
    "--temp", "0",
    "--flash-attn", "on",
    "--parallel", "2"
)

if ($UseVulkan -and $ResolvedDevice) {
    $Args = @("--device", $ResolvedDevice) + $Args
}

if ((Test-Path $ModelFile) -and $MmprojFile) {
    Write-Host "[LFM3] Backend    : $(if ($UseVulkan) { "Vulkan ($ResolvedDevice)" } else { 'CUDA' })"
    Write-Host "[LFM3] Local GGUF : $ModelFile"
    Write-Host "[LFM3] Projector  : $MmprojFile"
    $Args = @("-m", $ModelFile, "--mmproj", $MmprojFile) + $Args
} else {
    Write-Host "[LFM3] Local GGUF missing; pulling LiquidAI/LFM3-Omni-2B-GGUF:$Quant into HF_HOME=$env:HF_HOME"
    $Args = @("-hf", "LiquidAI/LFM3-Omni-2B-GGUF:$Quant") + $Args
}

Write-Host "[LFM3] Starting llama-server on http://${HostAddr}:${Port} (ws://${HostAddr}:${Port}/v1/realtime)..."
& $LlamaServer @Args

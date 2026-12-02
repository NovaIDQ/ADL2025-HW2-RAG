# download.ps1 —— download.sh 的 Windows PowerShell 对应版本
# 仅下载，不做安装/训练/预处理
$ErrorActionPreference = "Stop"

$rootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$modelsDir = Join-Path $rootDir "models"
$dataDir   = Join-Path $rootDir "data"
New-Item -ItemType Directory -Force -Path $modelsDir, $dataDir | Out-Null

Write-Host "[download.ps1] 开始下载资源到 $rootDir"

# -------- 数据集 --------
$files = @{
  "https://your-host.example.com/rag-resources/corpus.txt"    = "corpus.txt"
  "https://your-host.example.com/rag-resources/qrels.txt"     = "qrels.txt"
  "https://your-host.example.com/rag-resources/train.txt"     = "train.txt"
  "https://your-host.example.com/rag-resources/test_open.txt" = "test_open.txt"
  "https://your-host.example.com/rag-resources/corpus_e5.faiss.index" = "corpus_e5.faiss.index"
  "https://your-host.example.com/rag-resources/corpus.sqlite3"         = "corpus.sqlite3"
}

foreach ($url in $files.Keys) {
  $fname = $files[$url]
  $out   = Join-Path $dataDir $fname
  if ($fname -match "\.(faiss\.index|sqlite3)$") {
    $out = Join-Path $modelsDir $fname
  }
  if (Test-Path $out) {
    Write-Host "[skip] $fname 已存在"
    continue
  }
  Write-Host "[下载] $fname"
  Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing
}

Write-Host "[download.ps1] 完成"
Get-ChildItem $modelsDir, $dataDir | Format-Table Name, Length

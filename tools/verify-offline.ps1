param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$LinePpm,
    [string]$ExpectedText,
    [switch]$Full,
    [switch]$Ar,
    [switch]$DesktopSample
)
# Run only in an extracted package from a trusted source.
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$modelPath=(Resolve-Path -LiteralPath $Model).Path
function Check-Hash([string]$File,[string]$Expected) {
    if((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Expected){
        throw "SHA-256 mismatch: $File"
    }
}
$manifest=Get-Content -LiteralPath "$root/SHA256SUMS" -Encoding UTF8
foreach($entry in $manifest){
    if($entry -notmatch '^([a-fA-F0-9]{64})  (.+)$'){ throw "Invalid manifest record" }
    $hash=$Matches[1]
    $file=[IO.Path]::GetFullPath((Join-Path $root $Matches[2]))
    if(!$file.StartsWith("$root\",[StringComparison]::OrdinalIgnoreCase)){ throw "Invalid package path" }
    Check-Hash $file $hash
}
$lock=Get-Content -LiteralPath "$root/model-lock.json" -Raw -Encoding UTF8 | ConvertFrom-Json
foreach($file in 'rec_ctc/model.safetensors','rec_ctc/config.json','rec_ctc/characters.json'){
    Check-Hash "$modelPath/$file" $lock.files.$file.sha256
}
if($Ar){
    $arLock=Get-Content -LiteralPath "$root/ar-lock.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach($file in 'rec_ar/model.safetensors','rec_ar/config.json','rec_ar/characters.json'){
        Check-Hash "$modelPath/$file" $arLock.files.$file.sha256
    }
    Write-Output "Verified AR config, vocabulary and weights"
}
if($Full){
    $det=Get-Content -LiteralPath "$root/det-lock.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach($file in 'det/model.safetensors','det/config.json'){
        Check-Hash "$modelPath/$file" $det.files.$file.sha256
    }
    Write-Output "Verified detector config and weights"
}
$cli=Join-Path $root 'sdk/lw_openocr_cli.exe'
$inventory=& $cli inspect --model $modelPath --component rec_ctc --json
if($LASTEXITCODE -or ($inventory | ConvertFrom-Json).tensor_count -ne 175){ throw 'Model inspection failed' }
Write-Output "Verified $($manifest.Count) files and 175 model tensors"
if($LinePpm){
    $old=[Console]::OutputEncoding
    try {
        [Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
        $raw=& $cli rec --model $modelPath --image (Resolve-Path -LiteralPath $LinePpm).Path
        if($LASTEXITCODE){ throw 'Recognition failed' }
        $result=$raw | ConvertFrom-Json
        if($result.backend -ne 'cpu-scalar' -or $null -eq $result.text -or $null -eq $result.score){ throw 'Invalid response' }
        if($PSBoundParameters.ContainsKey('ExpectedText') -and $result.text -cne $ExpectedText){ throw 'Unexpected text' }
        Write-Output $raw
    } finally { [Console]::OutputEncoding=$old }
} elseif($PSBoundParameters.ContainsKey('ExpectedText')){ throw 'ExpectedText requires LinePpm' }

if($DesktopSample){
    $log=[IO.Path]::GetTempFileName()
    try {
        $p=Start-Process "$root/app/lw.OpenOCR.WinForms.exe" -ArgumentList "--sample-smoke ""$modelPath""" -WindowStyle Hidden -Wait -PassThru -RedirectStandardError $log
        if($p.ExitCode -ne 0){ throw "Desktop sample failed: $(Get-Content $log -Raw -Encoding UTF8)" }
        Write-Output "Desktop sample passed"
    } finally { Remove-Item -LiteralPath $log }
}

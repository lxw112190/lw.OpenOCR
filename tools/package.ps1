param([string]$Model,[string]$TestImage,[switch]$IncludeModels,[string]$NativeDir='build/win-x64/Release')
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
$NativeDir=(Resolve-Path -LiteralPath $NativeDir).Path
function Check-Exit { if($LASTEXITCODE -ne 0){ throw "Command failed ($LASTEXITCODE)" } }
$tag="lw.OpenOCR-win-x64-net48-$(Get-Date -Format yyyyMMdd-HHmmss)"
if($IncludeModels -and !$Model){throw "Supply -Model for the evaluation package"}
if($IncludeModels){$tag+="-evaluation"}
$root=Join-Path (Get-Location) "artifacts/$tag"
if(($TestImage -and !$Model) -or ($Model -and !$IncludeModels -and !$TestImage)){throw "Supply both Model and TestImage for smoke"}
New-Item -ItemType Directory "$root/sdk","$root/licenses" | Out-Null
dotnet publish src/dotnet/lw.OpenOCR.WinForms -c Release -f net48 -p:DebugType=None "-p:NativeDir=$NativeDir" -o "$root/app"
Check-Exit
Copy-Item include/lw_openocr.h,"$NativeDir/lw_openocr.lib","$NativeDir/lw_openocr_cli.exe","$root/app/lw_openocr.dll","$root/app/lw.OpenOCR.NET.dll" "$root/sdk"
foreach($binary in 'app/lw.OpenOCR.WinForms.exe','app/lw_openocr.dll','sdk/lw_openocr.dll','sdk/lw_openocr_cli.exe'){
    $reader=[IO.BinaryReader]::new([IO.File]::OpenRead("$root/$binary"))
    try {
        if($reader.ReadUInt16() -ne 0x5A4D){throw "Missing MZ header $binary"}
        $reader.BaseStream.Position=60
        $reader.BaseStream.Position=$reader.ReadUInt32()
        if($reader.ReadUInt32() -ne 0x4550 -or $reader.ReadUInt16() -ne 0x8664){throw "Expected x64 PE $binary"}
    } finally { $reader.Dispose() }
}
Copy-Item tools/verify-offline.ps1,LICENSE,README.md,README.zh-CN.md,THIRD_PARTY_NOTICES.md,det-lock.json,model-lock.json,ar-lock.json "$root"
New-Item -ItemType Directory "$root/docs","$root/assets" | Out-Null
Copy-Item docs/ABI.md,docs/MODEL_CONTRACT.md,docs/PERFORMANCE.md "$root/docs"
Copy-Item assets/winforms.png,assets/sponsor.jpg "$root/assets"
Copy-Item third_party/nlohmann/LICENSE.MIT "$root/licenses/nlohmann.txt"
Copy-Item "$root/app/*.dll" "$root/sdk" -Force
$assets=Get-Content src/dotnet/lw.OpenOCR.WinForms/obj/project.assets.json -Raw | ConvertFrom-Json
foreach($lib in $assets.libraries.PSObject.Properties.Value){
    if($lib.type -ne 'package'){continue}
    foreach($dir in $assets.packageFolders.PSObject.Properties.Name){
        $path=Join-Path $dir $lib.path
        if(Test-Path $path){
            Get-ChildItem -Path "$path/LICENSE*","$path/THIRD-PARTY*" | ForEach-Object {
                Copy-Item $_.FullName "$root/licenses/$(($lib.path -replace '/','-'))-$($_.Name)"
            }
            break
        }
    }
}
if($Model){ $m=(Resolve-Path -LiteralPath $Model).Path }
if($Model -and $TestImage){
    $img=(Resolve-Path $TestImage).Path
    $p=Start-Process "$root/app/lw.OpenOCR.WinForms.exe" -ArgumentList "--smoke ""$m"" ""$img""" -Wait -WindowStyle Hidden -PassThru -RedirectStandardError "$root/../$tag.log"
    if($p.ExitCode -ne 0){ throw "Published GUI failed with $($p.ExitCode)" }
    $sample=Start-Process "$root/app/lw.OpenOCR.WinForms.exe" -ArgumentList "--sample-smoke ""$m""" -Wait -WindowStyle Hidden -PassThru -RedirectStandardError "$root/../$tag-sample.log"
    if($sample.ExitCode -ne 0){ throw "Desktop sample failed" }
}
if($IncludeModels){
    foreach($pair in @{'det'='det-lock.json';'rec_ctc'='model-lock.json';'rec_ar'='ar-lock.json'}.GetEnumerator()){
        $lock=Get-Content $pair.Value -Raw -Encoding UTF8 | ConvertFrom-Json
        $dir=$pair.Key
        New-Item -ItemType Directory -Force "$root/app/models/OpenOCRv2/$dir" | Out-Null
        foreach($name in @('model.safetensors','config.json','characters.json')){
            if($dir -eq 'det' -and $name -eq 'characters.json'){continue}
            $file="$dir/$name"
            $dest="$root/app/models/OpenOCRv2/$file"
            Copy-Item -LiteralPath "$m/$file" -Destination $dest
            if((Get-FileHash -LiteralPath $dest).Hash -ne $lock.files.$file.sha256){throw "Invalid $file"}
        }
    }
    if((Get-FileHash -LiteralPath "$m/README.md").Hash -ne (Get-Content model-lock.json -Raw|ConvertFrom-Json).files.'README.md'.sha256){throw "Unexpected model card"}
    Copy-Item -LiteralPath "$m/README.md" -Destination "$root/licenses/OpenOCRv2-README.md"
    Copy-Item third_party/Apache-2.0.txt "$root/licenses"
    Copy-Item docs/quick-start.txt "$root"
}
Get-ChildItem $root -Recurse -File | Sort-Object FullName | ForEach-Object {
    "$((Get-FileHash $_.FullName).Hash.ToLowerInvariant())  $($_.FullName.Substring($root.Length+1).Replace('\','/'))"
} | Set-Content "$root/SHA256SUMS" -Encoding utf8
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory($root,"$root.zip")
"$((Get-FileHash "$root.zip").Hash.ToLowerInvariant())  $tag.zip" | Set-Content "$root.zip.sha256" -Encoding ascii
Get-Item "$root.zip" | Select-Object FullName,Length

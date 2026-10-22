param([Parameter(Mandatory=$true)][string]$OutputDir,[ValidateSet('rule','wm')][string]$Mode='rule',[ValidateSet('none','crc','version','delay','drop','disconnect')][string]$Fault='none')
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$resolvedOutput=[IO.Path]::GetFullPath($OutputDir)
$allowedRoot=[IO.Path]::GetFullPath((Join-Path $projectRoot 'evidence')) + [IO.Path]::DirectorySeparatorChar
if (-not $resolvedOutput.StartsWith($allowedRoot,[StringComparison]::OrdinalIgnoreCase)) {throw 'Evidence path outside HIL workspace'}
if (Test-Path -LiteralPath $resolvedOutput){throw 'Existing evidence directory: refusing overwrite'}
New-Item -ItemType Directory -Path $resolvedOutput | Out-Null
Start-Transcript -LiteralPath (Join-Path $resolvedOutput 'orchestration.log') | Out-Null
$aliasAdded=$false;$hostProcess=$null
try{
    $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if(-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Host alias requires elevation'}
    $adapter=Get-NetAdapter -InterfaceIndex 50
    $ipInterface=Get-NetIPInterface -InterfaceIndex 50 -AddressFamily IPv4
    if($adapter.MacAddress -ne '00-E0-4B-16-73-C1' -or $adapter.Status -ne 'Up' -or $ipInterface.Dhcp -ne 'Enabled'){throw 'Host adapter changed'}
    if(Get-NetIPAddress -AddressFamily IPv4 | Where-Object IPAddress -like '192.168.7.*'){throw 'Existing lab subnet address; no overwrite'}
    @(Get-NetIPAddress -InterfaceIndex 50 -AddressFamily IPv4 -ErrorAction SilentlyContinue | Select-Object IPAddress,PrefixLength) | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'host_before.json') -Encoding utf8
    Set-NetIPInterface -InterfaceIndex 50 -AddressFamily IPv4 -Dhcp Disabled
    New-NetIPAddress -InterfaceIndex 50 -IPAddress '192.168.7.2' -PrefixLength 24 -PolicyStore ActiveStore | Out-Null;$aliasAdded=$true
    for($i=0;$i -lt 20;$i++){Start-Sleep -Milliseconds 500;if((Get-NetIPAddress -InterfaceIndex 50 -IPAddress 192.168.7.2).AddressState -eq 'Preferred'){break}}
    if((Get-NetIPAddress -InterfaceIndex 50 -IPAddress 192.168.7.2).AddressState -ne 'Preferred'){throw 'Host alias DAD failed'}
    & ping.exe -4 -S 192.168.7.2 -n 1 -w 1000 192.168.7.5 | Out-File -LiteralPath (Join-Path $resolvedOutput 'ping.txt')
    $neighbor=Get-NetNeighbor -InterfaceIndex 50 -IPAddress 192.168.7.5 -ErrorAction Stop
    if($neighbor.LinkLayerAddress -ne '00-07-32-BA-F8-49'){throw 'Target MAC does not match read-only inventory'}
    Get-FileHash -LiteralPath (Join-Path $projectRoot 'build\hil_dev_single.mldatx') -Algorithm SHA256 | Select-Object Hash,Path | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'application_hash.json') -Encoding utf8
    $python='C:\Users\xuan1\AppData\Local\Python\pythoncore-3.14-64\python.exe'
    $client=Join-Path $projectRoot 'scripts\run_hardware_host.py'
    $checkpoint=Join-Path (Split-Path $projectRoot -Parent) 'research\Experiment\runs\preformal_toy_vnext_20260918_r2\checkpoints\41001\BAB\reservoir\M0.pt'
    $env:PYTHONDONTWRITEBYTECODE='1'
    $hostProcess=Start-Process -FilePath $python -ArgumentList @('-B',$client,'--out',$resolvedOutput,'--bind','192.168.7.2','--checkpoint',$checkpoint,'--mode',$Mode,'--fault',$Fault) -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $resolvedOutput 'host_stdout.log') -RedirectStandardError (Join-Path $resolvedOutput 'host_stderr.log')
    for($i=0;$i -lt 40;$i++){Start-Sleep -Milliseconds 500;if(Test-Path (Join-Path $resolvedOutput 'host_ready.txt')){break};if($hostProcess.HasExited){throw 'Host client exited before ready'}}
    if(-not (Test-Path (Join-Path $resolvedOutput 'host_ready.txt'))){throw 'Host client readiness timeout'}
    $matlabPath=(Join-Path $projectRoot 'matlab').Replace("'","''");$safeOut=$resolvedOutput.Replace("'","''")
    & 'C:\Program Files\MATLAB\R2024b\bin\matlab.exe' -wait -batch "addpath('$matlabPath');run_single_target('$safeOut');" -logfile (Join-Path $resolvedOutput 'matlab.log')
    $hostProcess.WaitForExit(20000) | Out-Null
}catch{$_ | Out-String | Set-Content -LiteralPath (Join-Path $resolvedOutput 'error.txt') -Encoding utf8}
finally{
    if($hostProcess -and -not $hostProcess.HasExited){Stop-Process -Id $hostProcess.Id}
    if($aliasAdded){Get-NetIPAddress -InterfaceIndex 50 -IPAddress '192.168.7.2' -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false}
    Set-NetIPInterface -InterfaceIndex 50 -AddressFamily IPv4 -Dhcp Enabled
    Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceIndex,IPAddress,PrefixLength | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'host_after.json') -Encoding utf8
    Stop-Transcript | Out-Null;'Finished' | Set-Content -LiteralPath (Join-Path $resolvedOutput 'DONE.txt')
}

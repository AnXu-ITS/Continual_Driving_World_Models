param([Parameter(Mandatory=$true)][string]$OutputDir,[Parameter(Mandatory=$true)][string]$ConfigPath)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$resolvedOutput=[IO.Path]::GetFullPath($OutputDir)
$allowedRoot=[IO.Path]::GetFullPath((Join-Path $projectRoot 'evidence'))+[IO.Path]::DirectorySeparatorChar
if(-not $resolvedOutput.StartsWith($allowedRoot,[StringComparison]::OrdinalIgnoreCase)){throw 'Output outside HIL evidence'}
if(Test-Path -LiteralPath $resolvedOutput){throw 'Existing evidence directory'}
$config=Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json
if($config.phase -notin @('development','preformal') -or $config.formal_started){throw 'Formal execution prohibited'}
New-Item -ItemType Directory -Path $resolvedOutput | Out-Null
Copy-Item -LiteralPath $ConfigPath -Destination (Join-Path $resolvedOutput 'run_config.json')
Start-Transcript -LiteralPath (Join-Path $resolvedOutput 'orchestration.log') | Out-Null
$original=@{};$added=@();$relay=$null;$client=$null;$startedRoles=@()
function Select-ManagementRoute([int]$index){
    foreach($candidate in @(50,54)){
        $metric=if($candidate -eq $index){5}else{500}
        Set-NetIPInterface -InterfaceIndex $candidate -AddressFamily IPv4 -AutomaticMetric Disabled -InterfaceMetric $metric
    }
}
function Target-Stage([string]$role,[string]$action){
    Select-ManagementRoute $(if($role -eq 'plant'){50}else{54})
    $matlabDir=(Join-Path $projectRoot 'matlab').Replace("'","''")
    $safeOut=$resolvedOutput.Replace("'","''");$safeConfig=(Join-Path $resolvedOutput 'run_config.json').Replace("'","''")
    & 'C:\Program Files\MATLAB\R2024b\bin\matlab.exe' -wait -batch "addpath('$matlabDir');target_stage('$safeOut','$role','$action','$safeConfig');" -logfile (Join-Path $resolvedOutput ($role+'_'+$action+'.log'))
    if($LASTEXITCODE -ne 0){throw "$role $action failed"}
}
try{
    $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if(-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Host addressing requires elevation'}
    if(Get-NetIPAddress -AddressFamily IPv4 | Where-Object IPAddress -like '192.168.7.*'){throw 'Existing lab subnet; refusing overwrite'}
    foreach($item in @(@{Index=50;Mac='00-E0-4B-16-73-C1';Address='192.168.7.2'},@{Index=54;Mac='00-E0-3B-85-10-6A';Address='192.168.7.3'})){
        $adapter=Get-NetAdapter -InterfaceIndex $item.Index
        $original[$item.Index]=Get-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4
        if($adapter.MacAddress -ne $item.Mac -or $adapter.Status -ne 'Up' -or $original[$item.Index].Dhcp -ne 'Enabled'){throw 'Host adapter identity/state changed'}
        Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -Dhcp Disabled
        New-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.Address -PrefixLength 24 -PolicyStore ActiveStore | Out-Null
        $added+=$item
    }
    for($attempt=0;$attempt -lt 30;$attempt++){
        Start-Sleep -Milliseconds 500
        if(@(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {($_.IPAddress -in '192.168.7.2','192.168.7.3') -and $_.AddressState -eq 'Preferred'}).Count -eq 2){break}
    }
    foreach($index in @(50,54)){
        Select-ManagementRoute $index
        & ping.exe -4 -S $(if($index -eq 50){'192.168.7.2'}else{'192.168.7.3'}) -n 1 -w 1000 192.168.7.5 | Out-File -LiteralPath (Join-Path $resolvedOutput "ping_$index.txt")
        $expected=if($index -eq 50){'00-07-32-BA-F8-49'}else{'A4-1C-B4-04-B8-54'}
        if((Get-NetNeighbor -InterfaceIndex $index -IPAddress 192.168.7.5).LinkLayerAddress -ne $expected){throw 'Target MAC mismatch'}
    }
    Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceIndex,IPAddress,PrefixLength | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'host_active.json') -Encoding utf8
    $python='C:\Users\xuan1\AppData\Local\Python\pythoncore-3.14-64\python.exe';$env:PYTHONDONTWRITEBYTECODE='1'
    $relayArgs=@('-B',(Join-Path $projectRoot 'scripts\transparent_relay.py'),'--out',$resolvedOutput,'--config',(Join-Path $resolvedOutput 'run_config.json'))
    $relay=Start-Process -FilePath $python -ArgumentList $relayArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $resolvedOutput 'relay_stdout.log') -RedirectStandardError (Join-Path $resolvedOutput 'relay_stderr.log')
    $clientArgs=@('-B',(Join-Path $projectRoot 'scripts\run_hardware_host.py'),'--out',$resolvedOutput,'--bind','192.168.7.3','--interface','54','--dual-relay','--checkpoint',$config.checkpoint,'--mode',$config.mode,'--fault',$config.fault)
    $client=Start-Process -FilePath $python -ArgumentList $clientArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $resolvedOutput 'host_stdout.log') -RedirectStandardError (Join-Path $resolvedOutput 'host_stderr.log')
    for($i=0;$i -lt 50;$i++){Start-Sleep -Milliseconds 200;if((Test-Path (Join-Path $resolvedOutput 'host_ready.txt')) -and (Test-Path (Join-Path $resolvedOutput 'relay_ready.txt'))){break};if($client.HasExited -or $relay.HasExited){throw 'Host/relay readiness failed'}}
    if(-not(Test-Path (Join-Path $resolvedOutput 'host_ready.txt')) -or -not(Test-Path (Join-Path $resolvedOutput 'relay_ready.txt'))){throw 'Readiness timeout'}
    Target-Stage 'plant' 'start';$startedRoles+='plant'
    Target-Stage 'guard' 'start';$startedRoles+='guard'
    if(-not $client.WaitForExit(35000)){throw 'Client did not complete finite episode'}
    $client.Refresh();$clientExit=$client.ExitCode
    if($null -ne $clientExit -and $clientExit -ne 0){throw 'WM client failed'}
    if(-not(Test-Path -LiteralPath (Join-Path $resolvedOutput 'host_complete.json'))){throw 'WM client completion record missing'}
    $clientResult=Get-Content -LiteralPath (Join-Path $resolvedOutput 'host_complete.json') -Raw | ConvertFrom-Json
    if(-not $clientResult.received_observation -or $clientResult.planned_commands -eq 0){throw 'No finite WM/rule control run completed'}
    Target-Stage 'guard' 'stop';$startedRoles=$startedRoles | Where-Object {$_ -ne 'guard'}
    Target-Stage 'plant' 'stop';$startedRoles=$startedRoles | Where-Object {$_ -ne 'plant'}
}catch{$_ | Out-String | Set-Content -LiteralPath (Join-Path $resolvedOutput 'error.txt') -Encoding utf8}
finally{
    # Cleanup only our named apps; target_stage refuses foreign application names.
    foreach($role in @($startedRoles)){try{Target-Stage $role 'stop'}catch{$_ | Out-String | Add-Content -LiteralPath (Join-Path $resolvedOutput 'cleanup_errors.txt')}}
    'stop' | Set-Content -LiteralPath (Join-Path $resolvedOutput 'relay_stop.txt')
    if($relay){$relay.WaitForExit(2000) | Out-Null;if(-not $relay.HasExited){Stop-Process -Id $relay.Id}}
    if($client -and -not $client.HasExited){Stop-Process -Id $client.Id}
    foreach($item in $added){Get-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.Address -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false}
    foreach($index in $original.Keys){
        Set-NetIPInterface -InterfaceIndex $index -AddressFamily IPv4 -Dhcp $original[$index].Dhcp
        Set-NetIPInterface -InterfaceIndex $index -AddressFamily IPv4 -AutomaticMetric Disabled -InterfaceMetric $original[$index].InterfaceMetric
        Set-NetIPInterface -InterfaceIndex $index -AddressFamily IPv4 -AutomaticMetric $original[$index].AutomaticMetric
    }
    Get-NetIPInterface -AddressFamily IPv4 | Where-Object InterfaceIndex -in 50,54 | Select-Object InterfaceIndex,Dhcp,AutomaticMetric,InterfaceMetric | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'interfaces_restored.json') -Encoding utf8
    Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceIndex,IPAddress,PrefixLength | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'host_after.json') -Encoding utf8
    Stop-Transcript | Out-Null;'Finished' | Set-Content -LiteralPath (Join-Path $resolvedOutput 'DONE.txt')
}

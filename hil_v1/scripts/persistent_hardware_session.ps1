param([Parameter(Mandatory=$true)][string]$SessionDir,[Parameter(Mandatory=$true)][string]$BaseConfig)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$session=[IO.Path]::GetFullPath($SessionDir)
$allowed=[IO.Path]::GetFullPath((Join-Path $projectRoot 'evidence'))+[IO.Path]::DirectorySeparatorChar
if(-not $session.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase)){throw 'Session outside HIL evidence'}
if(Test-Path -LiteralPath $session){throw 'Session evidence already exists'}
New-Item -ItemType Directory -Path $session,(Join-Path $session 'requests'),(Join-Path $session 'queue') | Out-Null
Copy-Item -LiteralPath $BaseConfig -Destination (Join-Path $session 'base_config.json')
Start-Transcript -LiteralPath (Join-Path $session 'orchestration.log') | Out-Null
$original=@{};$aliases=@();$management=$null;$matlab=$null;$relay=$null;$client=$null
$python='C:\Users\xuan1\AppData\Local\Python\pythoncore-3.14-64\python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
try{
    $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if(-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)){throw 'Temporary host addresses require elevation'}
    if(Get-NetIPAddress -AddressFamily IPv4 | Where-Object IPAddress -like '192.168.7.*'){throw 'Unexpected lab addresses already present'}
    foreach($item in @(@{Index=50;Mac='00-E0-4B-16-73-C1';Address='192.168.7.2'},@{Index=54;Mac='00-E0-3B-85-10-6A';Address='192.168.7.3'})){
        $adapter=Get-NetAdapter -InterfaceIndex $item.Index
        $original[$item.Index]=Get-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4
        if($adapter.MacAddress -ne $item.Mac -or $adapter.Status -ne 'Up' -or $original[$item.Index].Dhcp -ne 'Enabled'){throw 'Host adapter changed'}
        Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -Dhcp Disabled
        New-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.Address -PrefixLength 24 -PolicyStore ActiveStore | Out-Null
        $aliases+=$item
    }
    for($i=0;$i -lt 30;$i++){Start-Sleep -Milliseconds 500;if(@(Get-NetIPAddress -AddressFamily IPv4 | Where-Object {($_.IPAddress -in '192.168.7.2','192.168.7.3') -and $_.AddressState -eq 'Preferred'}).Count -eq 2){break}}
    $managementArgs=@('-B',(Join-Path $projectRoot 'scripts\management_proxy.py'),'--out',$session,'--config',(Join-Path $session 'base_config.json'))
    $management=Start-Process -FilePath $python -ArgumentList $managementArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $session 'management_stdout.log') -RedirectStandardError (Join-Path $session 'management_stderr.log')
    for($i=0;$i -lt 50;$i++){Start-Sleep -Milliseconds 200;if(Test-Path (Join-Path $session 'management_proxy_ready.txt')){break};if($management.HasExited){throw 'Management proxy failed'}}
    if(-not(Test-Path (Join-Path $session 'management_proxy_ready.txt'))){throw 'Management proxy readiness timeout'}
    $matlabDir=(Join-Path $projectRoot 'matlab').Replace("'","''");$safeSession=$session.Replace("'","''")
    $matlab=Start-Process -FilePath 'C:\Program Files\MATLAB\R2024b\bin\matlab.exe' -ArgumentList @('-wait','-batch',"addpath('$matlabDir');live_session('$safeSession');",'-logfile',(Join-Path $session 'matlab.log')) -WindowStyle Hidden -PassThru
    for($i=0;$i -lt 600;$i++){
        Start-Sleep -Milliseconds 200
        if(Test-Path (Join-Path $session 'session_ready.txt')){break}
        if(Test-Path (Join-Path $session 'session_error.json')){throw 'MATLAB session failed'}
        if($matlab.HasExited){throw 'MATLAB exited before readiness'}
    }
    if(-not(Test-Path (Join-Path $session 'session_ready.txt'))){throw 'Session connect timeout'}
    $processed=@();$deadline=(Get-Date).AddMinutes(105)
    while((Get-Date) -lt $deadline -and -not(Test-Path (Join-Path $session 'finish.txt'))){
        if(Test-Path (Join-Path $session 'session_error.json')){throw 'MATLAB session error'}
        foreach($request in @(Get-ChildItem -LiteralPath (Join-Path $session 'queue') -Filter '*.json' | Sort-Object Name)){
            if($request.Name -in $processed){continue}
            $config=Get-Content -LiteralPath $request.FullName -Raw | ConvertFrom-Json
            if($config.phase -notin @('development','preformal') -or $config.formal_started){throw 'Formal request rejected'}
            $out=[IO.Path]::GetFullPath($config.output_dir)
            if(-not $out.StartsWith($allowed,[StringComparison]::OrdinalIgnoreCase) -or (Test-Path -LiteralPath $out)){throw 'Invalid or existing case path'}
            New-Item -ItemType Directory -Path $out | Out-Null
            Copy-Item -LiteralPath $request.FullName -Destination (Join-Path $out 'run_config.json')
            $relay=Start-Process -FilePath $python -ArgumentList @('-B',(Join-Path $projectRoot 'scripts\transparent_relay.py'),'--out',$out,'--config',(Join-Path $out 'run_config.json')) -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $out 'relay_stdout.log') -RedirectStandardError (Join-Path $out 'relay_stderr.log')
            $clientArgs=@('-B',(Join-Path $projectRoot 'scripts\run_hardware_host.py'),'--out',$out,'--bind','192.168.7.3','--interface','54','--dual-relay','--checkpoint',$config.checkpoint,'--mode',$config.mode,'--fault',$config.fault)
            $client=Start-Process -FilePath $python -ArgumentList $clientArgs -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $out 'host_stdout.log') -RedirectStandardError (Join-Path $out 'host_stderr.log')
            for($i=0;$i -lt 100;$i++){Start-Sleep -Milliseconds 100;if((Test-Path (Join-Path $out 'host_ready.txt')) -and (Test-Path (Join-Path $out 'relay_ready.txt'))){break};if($client.HasExited -or $relay.HasExited){throw 'Case process readiness failed'}}
            if(-not(Test-Path (Join-Path $out 'host_ready.txt')) -or -not(Test-Path (Join-Path $out 'relay_ready.txt'))){throw 'Case readiness timeout'}
            $pending=Join-Path $session ('requests\'+$request.Name+'.pending')
            Copy-Item -LiteralPath $request.FullName -Destination $pending
            Move-Item -LiteralPath $pending -Destination (Join-Path $session ('requests\'+$request.Name))
            for($i=0;$i -lt 700;$i++){Start-Sleep -Milliseconds 100;if(Test-Path (Join-Path $out 'dual_target_result.json')){break};if(Test-Path (Join-Path $session 'session_error.json')){throw 'MATLAB session error'}}
            if(-not(Test-Path (Join-Path $out 'dual_target_result.json'))){throw 'Case target completion timeout'}
            'stop' | Set-Content -LiteralPath (Join-Path $out 'relay_stop.txt')
            $relay.WaitForExit(3000) | Out-Null;if(-not $relay.HasExited){Stop-Process -Id $relay.Id}
            $client.WaitForExit(3000) | Out-Null;if(-not $client.HasExited){Stop-Process -Id $client.Id}
            $result=Get-Content -LiteralPath (Join-Path $out 'dual_target_result.json') -Raw | ConvertFrom-Json
            $processed+=$request.Name
            $processed | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $session 'processed.json') -Encoding utf8
            if(-not $result.success){throw 'Retained failed target case; stopping session'}
        }
        Start-Sleep -Milliseconds 200
    }
}catch{$_ | Out-String | Set-Content -LiteralPath (Join-Path $session 'error.txt') -Encoding utf8}
finally{
    'stop' | Set-Content -LiteralPath (Join-Path $session 'session_stop.txt')
    if($matlab){$matlab.WaitForExit(20000) | Out-Null;if(-not $matlab.HasExited){Stop-Process -Id $matlab.Id}}
    if($client -and -not $client.HasExited){Stop-Process -Id $client.Id}
    if($relay -and -not $relay.HasExited){Stop-Process -Id $relay.Id}
    'stop' | Set-Content -LiteralPath (Join-Path $session 'management_proxy_stop.txt')
    if($management){$management.WaitForExit(3000) | Out-Null;if(-not $management.HasExited){Stop-Process -Id $management.Id}}
    foreach($item in $aliases){Get-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.Address -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false}
    foreach($index in $original.Keys){Set-NetIPInterface -InterfaceIndex $index -AddressFamily IPv4 -Dhcp $original[$index].Dhcp}
    Get-NetIPInterface -AddressFamily IPv4 | Where-Object InterfaceIndex -in 50,54 | Select-Object InterfaceIndex,Dhcp,AutomaticMetric,InterfaceMetric | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $session 'interfaces_restored.json') -Encoding utf8
    Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceIndex,IPAddress,PrefixLength | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $session 'addresses_after.json') -Encoding utf8
    Stop-Transcript | Out-Null;'Finished' | Set-Content -LiteralPath (Join-Path $session 'DONE.txt')
}

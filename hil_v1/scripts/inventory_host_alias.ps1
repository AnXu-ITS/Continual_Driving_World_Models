param([Parameter(Mandatory=$true)][string]$OutputDir,[ValidateSet(50,54)][int[]]$InterfaceIndices=@(54,50),[switch]$RestartHostAdapter54)
# Requires elevation only for temporary HOST addresses; never changes target config.
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot -Parent
$resolvedOutput=[IO.Path]::GetFullPath($OutputDir)
$allowedRoot=[IO.Path]::GetFullPath((Join-Path $projectRoot 'evidence')) + [IO.Path]::DirectorySeparatorChar
if (-not $resolvedOutput.StartsWith($allowedRoot,[StringComparison]::OrdinalIgnoreCase)) { throw 'Output must remain under HIL evidence.' }
New-Item -ItemType Directory -Path $resolvedOutput -ErrorAction Stop | Out-Null
Start-Transcript -LiteralPath (Join-Path $resolvedOutput 'inventory.log') | Out-Null
$rows=@()
try {
    $principal=[Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { throw 'Temporary host addressing requires Administrator token.' }
    if (Get-NetIPAddress -AddressFamily IPv4 | Where-Object IPAddress -like '192.168.7.*') { throw 'Unexpected existing lab subnet address; no mutation performed.' }
    foreach ($item in @(@{Index=54;Mac='00-E0-3B-85-10-6A';HostAddress='192.168.7.2'},@{Index=50;Mac='00-E0-4B-16-73-C1';HostAddress='192.168.7.2'})) {
        if ($item.Index -notin $InterfaceIndices){continue}
        $adapter=Get-NetAdapter -InterfaceIndex $item.Index
        $original=Get-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4
        $addresses=@(Get-NetIPAddress -InterfaceIndex $item.Index -AddressFamily IPv4 -ErrorAction SilentlyContinue)
        if ($adapter.MacAddress -ne $item.Mac -or $adapter.Status -ne 'Up' -or $original.Dhcp -ne 'Enabled' -or @($addresses | Where-Object IPAddress -notlike '169.254.*').Count -gt 0) { throw 'Host adapter state changed; refusing to overwrite it.' }
        if ($RestartHostAdapter54 -and $item.Index -eq 54){
            Get-NetAdapterStatistics -Name $adapter.Name | Select-Object ReceivedBytes,ReceivedUnicastPackets,ReceivedBroadcastPackets,SentBytes | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'statistics_before_restart.json') -Encoding utf8
            $adapter | Restart-NetAdapter -Confirm:$false
            for($attempt=0;$attempt -lt 30;$attempt++){Start-Sleep -Milliseconds 500;if((Get-NetAdapter -InterfaceIndex 54).Status -eq 'Up'){break}}
        }
        $row=[ordered]@{InterfaceIndex=$item.Index;HostMac=$item.Mac;HostAddress=$item.HostAddress;Candidate='192.168.7.5';Before=@($addresses | Select-Object IPAddress,PrefixLength,PrefixOrigin);Ping=$null;Neighbors=@();MatlabExit=$null;RestoredDhcp=$false;Error=$null}
        $added=$false
        try {
            Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -Dhcp Disabled
            New-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.HostAddress -PrefixLength 24 -PolicyStore ActiveStore | Out-Null
            $added=$true
            for ($attempt=0;$attempt -lt 15;$attempt++) {
                Start-Sleep -Milliseconds 500
                $alias=Get-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.HostAddress
                if ($alias.AddressState -eq 'Preferred') { break }
            }
            if ($alias.AddressState -ne 'Preferred') { throw 'Temporary address failed duplicate-address detection.' }
            $row.Ping=(& ping.exe -4 -S $item.HostAddress -n 2 -w 1000 192.168.7.5 | Out-String)
            Get-NetRoute -AddressFamily IPv4 | Where-Object InterfaceIndex -in 50,54 | Select-Object InterfaceIndex,DestinationPrefix,NextHop,RouteMetric | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput "routes_$($item.Index).json") -Encoding utf8
            $row.Neighbors=@(Get-NetNeighbor -InterfaceIndex $item.Index -IPAddress 192.168.7.5 -ErrorAction SilentlyContinue | Select-Object IPAddress,LinkLayerAddress,State)
            $socket=[Net.Sockets.TcpClient]::new([Net.IPEndPoint]::new([Net.IPAddress]::Parse($item.HostAddress),0))
            try {
                $connection=$socket.BeginConnect('192.168.7.5',22,$null,$null)
                if ($connection.AsyncWaitHandle.WaitOne(2000)) {
                    $socket.EndConnect($connection);$row.SshOpen=$true
                } else {$row.SshOpen=$false}
            } catch {$row.SshOpen=$false} finally {$socket.Dispose()}
            $matlabDir=(Join-Path $projectRoot 'matlab').Replace("'","''")
            $safeOut=$resolvedOutput.Replace("'","''")
            $code="addpath('$matlabDir'); inventory_target($($item.Index),'$safeOut');"
            & 'C:\Program Files\MATLAB\R2024b\bin\matlab.exe' -wait -batch $code -logfile (Join-Path $resolvedOutput "matlab_$($item.Index).log")
            $row.MatlabExit=$LASTEXITCODE
        } catch { $row.Error=$_.Exception.Message }
        finally {
            if ($added) { Get-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.HostAddress -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false }
            Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -Dhcp Enabled
            $row.RestoredDhcp=((Get-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4).Dhcp -eq 'Enabled')
            $rows += [pscustomobject]$row
            $rows | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $resolvedOutput 'host_alias_inventory.json') -Encoding utf8
        }
    }
} catch { $_ | Out-String | Set-Content -LiteralPath (Join-Path $resolvedOutput 'error.txt') -Encoding utf8 }
finally {
    Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceIndex,IPAddress,PrefixLength | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $resolvedOutput 'host_after.json') -Encoding utf8
    Stop-Transcript | Out-Null
    'Finished' | Set-Content -LiteralPath (Join-Path $resolvedOutput 'DONE.txt')
}

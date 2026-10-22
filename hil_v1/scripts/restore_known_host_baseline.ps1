param([Parameter(Mandatory=$true)][string]$OutputDir)
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Path $OutputDir | Out-Null
$expected=@(@{Index=50;Mac='00-E0-4B-16-73-C1';Address='192.168.7.2'},@{Index=54;Mac='00-E0-3B-85-10-6A';Address='192.168.7.3'})
Get-NetIPInterface -AddressFamily IPv4 | Where-Object InterfaceIndex -in 50,54 | Select-Object InterfaceIndex,Dhcp,AutomaticMetric,InterfaceMetric | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDir 'before.json') -Encoding utf8
foreach($item in $expected){
    if((Get-NetAdapter -InterfaceIndex $item.Index).MacAddress -ne $item.Mac){throw 'Adapter identity changed'}
    Get-NetIPAddress -InterfaceIndex $item.Index -IPAddress $item.Address -ErrorAction SilentlyContinue | Remove-NetIPAddress -Confirm:$false
    Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -Dhcp Enabled
    Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -AutomaticMetric Disabled -InterfaceMetric 35
    Set-NetIPInterface -InterfaceIndex $item.Index -AddressFamily IPv4 -AutomaticMetric Enabled
}
Get-NetIPInterface -AddressFamily IPv4 | Where-Object InterfaceIndex -in 50,54 | Select-Object InterfaceIndex,Dhcp,AutomaticMetric,InterfaceMetric | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDir 'after.json') -Encoding utf8
Get-NetIPAddress -AddressFamily IPv4 | Select-Object InterfaceIndex,IPAddress,PrefixLength | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDir 'addresses_after.json') -Encoding utf8
'Finished' | Set-Content -LiteralPath (Join-Path $OutputDir 'DONE.txt')

param([Parameter(Mandatory=$true)][string]$OutputDir)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $OutputDir){throw 'Evidence directory already exists'}
New-Item -ItemType Directory -Path $OutputDir | Out-Null
& pktmon.exe status | Out-File -LiteralPath (Join-Path $OutputDir 'status_before.txt') -Encoding utf8
& pktmon.exe list --json | Out-File -LiteralPath (Join-Path $OutputDir 'components.json') -Encoding utf8
& pktmon.exe filter list | Out-File -LiteralPath (Join-Path $OutputDir 'filters_before.txt') -Encoding utf8
Get-NetAdapterStatistics -Name '以太网 5' | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDir 'adapter54_statistics.json') -Encoding utf8
'Finished' | Set-Content -LiteralPath (Join-Path $OutputDir 'DONE.txt')

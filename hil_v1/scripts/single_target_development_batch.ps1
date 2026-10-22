# Fixed finite DEVELOPMENT checks only. No H1/H2/H3 matrix or formal data.
param([Parameter(Mandatory=$true)][string]$OutputDir)
$ErrorActionPreference='Stop'
if(Test-Path -LiteralPath $OutputDir){throw 'Evidence directory already exists'}
New-Item -ItemType Directory -Path $OutputDir | Out-Null
$checks=@(
    @{Name='wm_normal_01';Fault='none'},
    @{Name='wm_normal_02';Fault='none'},
    @{Name='wm_crc';Fault='crc'},
    @{Name='wm_drop_three';Fault='drop'},
    @{Name='wm_disconnect';Fault='disconnect'},
    @{Name='wm_delay250';Fault='delay'},
    @{Name='wm_version';Fault='version'}
)
$manifest=@()
foreach($check in $checks){
    $directory=Join-Path $OutputDir $check.Name
    & (Join-Path $PSScriptRoot 'single_target_development.ps1') -OutputDir $directory -Mode wm -Fault $check.Fault
    $manifest+=@{Name=$check.Name;Fault=$check.Fault;Scope='SINGLE_REAL_TARGET_COLOCATED_SUPERVISOR';FormalStarted=$false}
    $manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDir 'executions.json') -Encoding utf8
    if(Test-Path -LiteralPath (Join-Path $directory 'error.txt')){throw 'Retained development failure; batch stopped'}
    $result=Get-Content -LiteralPath (Join-Path $directory 'target_run.json') -Raw | ConvertFrom-Json
    if(-not $result.completed){throw 'Target development did not complete; batch stopped'}
}
'Finished' | Set-Content -LiteralPath (Join-Path $OutputDir 'DONE.txt')

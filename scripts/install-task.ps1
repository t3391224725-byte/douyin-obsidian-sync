$ErrorActionPreference = 'Stop'

# 抖音收藏到Obsidian
$taskName = ([string]::Concat([char]0x6296, [char]0x97F3, [char]0x6536, [char]0x85CF, [char]0x5230) + 'Obsidian')
$expectedUser = "$env:USERDOMAIN\$env:USERNAME"
$expectedSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$runScript = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run.ps1') -ErrorAction Stop).Path
$projectRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot) -ErrorAction Stop).Path

if ([string]::IsNullOrWhiteSpace((Split-Path -Path $runScript -Qualifier))) {
    throw "Scheduled task action must use an absolute run script path: $runScript"
}

if (-not (Test-Path -LiteralPath $runScript -PathType Leaf)) {
    throw "Scheduled task run script was not found: $runScript"
}

$actionArguments = '-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $runScript
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $actionArguments -WorkingDirectory $projectRoot
$trigger = New-ScheduledTaskTrigger -Daily -At '22:30'
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -RunOnlyIfNetworkAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 8)
$principal = New-ScheduledTaskPrincipal -UserId $expectedUser -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Sync new Douyin favorites to local Obsidian cards; catch up at next sign-in.' -Force | Out-Null

$registeredTask = Get-ScheduledTask -TaskName $taskName -ErrorAction Stop
$registeredAction = @($registeredTask.Actions | Where-Object {
    $_.Execute -eq 'powershell.exe' -and $_.Arguments -like "*`"$runScript`"*" -and $_.WorkingDirectory -eq $projectRoot
})
$registeredTrigger = @($registeredTask.Triggers | Where-Object {
    $_.StartBoundary -and ([datetime]$_.StartBoundary).ToString('HH:mm') -eq '22:30'
})

if ($registeredAction.Count -ne 1) {
    throw "Scheduled task action does not point to the expected run script: $runScript"
}

if ($registeredTrigger.Count -ne 1) {
    throw 'Scheduled task does not have exactly one daily 22:30 trigger.'
}

if (-not $registeredTask.Settings.StartWhenAvailable) {
    throw 'Scheduled task is not configured to catch up missed runs.'
}

$multipleInstances = [string]$registeredTask.Settings.MultipleInstances
if ($multipleInstances -notin @('IgnoreNew', '2')) {
    throw "Scheduled task must ignore a new instance while one is running; got: $multipleInstances"
}

if (-not [bool]$registeredTask.Settings.RunOnlyIfNetworkAvailable) {
    throw 'Scheduled task must require network availability.'
}

$registeredExecutionLimit = $registeredTask.Settings.ExecutionTimeLimit
$registeredExecutionLimitText = ([string]$registeredExecutionLimit).Trim()
$isEightHourExecutionLimit = (
    ($registeredExecutionLimit -is [TimeSpan] -and $registeredExecutionLimit -eq (New-TimeSpan -Hours 8)) -or
    $registeredExecutionLimitText -match '^P(?:0*D)?T0*8H(?:0*M)?(?:0*S)?$' -or
    $registeredExecutionLimitText -match '^0?8:00:00(?:\.0+)?$'
)
if (-not $isEightHourExecutionLimit) {
    throw "Scheduled task execution limit must be exactly eight hours; got: $registeredExecutionLimitText"
}

try {
    $registeredIdentity = [System.Security.Principal.NTAccount]::new([string]$registeredTask.Principal.UserId)
    $registeredSid = $registeredIdentity.Translate([System.Security.Principal.SecurityIdentifier]).Value
}
catch {
    throw "Scheduled task principal could not be resolved: $($registeredTask.Principal.UserId)"
}

if ($registeredSid -ne $expectedSid) {
    throw "Scheduled task principal user does not match the current user: $expectedUser"
}

$registeredLogonType = [string]$registeredTask.Principal.LogonType
if ($registeredLogonType -notin @('Interactive', 'InteractiveToken', '3')) {
    throw "Scheduled task must use InteractiveToken logon; got: $registeredLogonType"
}

$registeredRunLevel = [string]$registeredTask.Principal.RunLevel
if ($registeredRunLevel -notin @('Limited', '0')) {
    throw "Scheduled task must use limited privilege; got: $registeredRunLevel"
}

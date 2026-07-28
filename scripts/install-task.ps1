$ErrorActionPreference = 'Stop'

# 抖音收藏到Obsidian
$taskName = ([string]::Concat([char]0x6296, [char]0x97F3, [char]0x6536, [char]0x85CF, [char]0x5230) + 'Obsidian')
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
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType InteractiveToken -RunLevel Limited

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

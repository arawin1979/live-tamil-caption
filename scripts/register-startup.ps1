param(
    [switch]$Windowless
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$TaskName = "LiveTamilCaptions"

if ($Windowless) {
    $PythonW = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"
    if (-not (Test-Path $PythonW)) {
        throw "pythonw.exe not found at $PythonW. Run .\scripts\setup.ps1 first."
    }
    $Action = New-ScheduledTaskAction `
        -Execute $PythonW `
        -Argument "`"$(Join-Path $ProjectRoot 'server.py')`"" `
        -WorkingDirectory $ProjectRoot
    $ModeLabel = "windowless (pythonw.exe)"
} else {
    $StartScript = Join-Path $ScriptDir "start-server.ps1"
    $Action = New-ScheduledTaskAction `
        -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$StartScript`"" `
        -WorkingDirectory $ProjectRoot
    $ModeLabel = "visible terminal"
}

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -DontStopOnIdleEnd `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Auto-start Live Tamil Captions HTTPS/WSS server at logon ($ModeLabel)" `
    -Force | Out-Null

Write-Host "Scheduled Task '$TaskName' registered in $ModeLabel mode." -ForegroundColor Green
Write-Host "Logs are written to: $(Join-Path $ProjectRoot 'logs\server.log')"
Write-Host "To start it now:  Start-ScheduledTask -TaskName $TaskName"
Write-Host "To remove it:     Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"

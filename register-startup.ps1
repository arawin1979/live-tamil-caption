$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$StartScript = Join-Path $ProjectRoot "start-server.ps1"
$TaskName = "LiveTamilCaptions"

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$StartScript`"" `
    -WorkingDirectory $ProjectRoot

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Auto-start Live Tamil Captions HTTPS/WSS server at logon" `
    -Force | Out-Null

Write-Host "Scheduled Task '$TaskName' registered to start at logon." -ForegroundColor Green
Write-Host "To start it now:  Start-ScheduledTask -TaskName $TaskName"
Write-Host "To remove it:     Unregister-ScheduledTask -TaskName $TaskName -Confirm:`$false"

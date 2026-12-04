$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'main\.py' }
foreach ($p in $procs) {
    Write-Output ("stopping PID " + $p.ProcessId)
    Stop-Process -Id $p.ProcessId -Force
}
Start-Sleep -Seconds 2
$left = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'main\.py' }
if ($left) { Write-Output "STILL RUNNING"; exit 1 }
Set-Location $PSScriptRoot
Remove-Item run.log, run.err.log -ErrorAction SilentlyContinue
$py = "C:\Program Files\Python313\python.exe"
$args = @("-u", "main.py")
$p = Start-Process -FilePath $py -ArgumentList $args -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput "run.log" -RedirectStandardError "run.err.log" -PassThru
Write-Output ("started PID " + $p.Id)

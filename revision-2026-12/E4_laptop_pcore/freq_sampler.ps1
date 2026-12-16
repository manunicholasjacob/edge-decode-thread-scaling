# Samples per-logical-processor effective performance (% of base clock) and utilisation
# once a second until the stop file appears. Self-limiting: exits after MaxSeconds anyway.
param([string]$Out, [string]$Stop, [int]$MaxSeconds = 300)
$ctr = @('\Processor Information(0,*)\% Processor Performance', '\Processor Information(0,*)\% Processor Time')
"t,group,logical,counter,value" | Out-File -FilePath $Out -Encoding ascii
$t0 = Get-Date
while (-not (Test-Path $Stop)) {
  if (((Get-Date) - $t0).TotalSeconds -gt $MaxSeconds) { break }
  try {
    $s = Get-Counter -Counter $ctr -SampleInterval 1 -MaxSamples 1 -ErrorAction Stop
    $el = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $lines = foreach ($c in $s.CounterSamples) {
      $kind = if ($c.Path -like '*performance*') { 'perf' } else { 'util' }
      "$el,$($c.InstanceName),$kind,$([math]::Round($c.CookedValue, 2))"
    }
    $lines | Out-File -FilePath $Out -Encoding ascii -Append
  } catch { Start-Sleep -Milliseconds 500 }
}

Get-ChildItem -File | Where-Object { $_.Name -ne 'SHA256SUMS.txt' } | ForEach-Object {
    $h = Get-FileHash -Algorithm SHA256 -Path $_.FullName
    Write-Host ('{0}  {1}' -f $h.Hash, $_.Name)
}
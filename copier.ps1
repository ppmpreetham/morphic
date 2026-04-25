$final = (Get-ChildItem -Path ".\src" -Recurse -File | Get-Content -Raw) -join " " -replace "(\r\n|\n|\r|\t)", " "
Set-Clipboard -Value $final

Write-Host "done."
# Writes an image to an SD card from Windows, where WSL cannot reach a card in a USB reader, and reads it
# back to check. To be run as administrator. EVERYTHING ON THE DISK IS LOST: it writes only if the disk
# has the serial number and size given, so that a disk number that has moved cannot hit another disk.
#
#   write-card.ps1 -Image \\wsl.localhost\Ubuntu\home\me\obot-data\nano-image\r2.img -Disk 3 `
#                  -Serial 121220160204 -Size 128043712512 [-Log FILE]
#   (Get-Disk | Format-List Number,FriendlyName,SerialNumber,Size  shows what to give)
param([Parameter(Mandatory)][string]$Image, [Parameter(Mandatory)][int]$Disk, [Parameter(Mandatory)][string]$Serial,
      [Parameter(Mandatory)][int64]$Size, [string]$Log = (Join-Path $env:TEMP "write-card.txt"))
$ErrorActionPreference = "Stop"
function Say($text) { $text | Add-Content $Log; Write-Host $text }
Remove-Item $Log -ErrorAction SilentlyContinue
try {
    $d = Get-Disk -Number $Disk
    if ($d.SerialNumber.Trim() -ne $Serial -or $d.Size -ne $Size) { throw "disk $Disk is not the card (serial $($d.SerialNumber.Trim()), size $($d.Size))" }
    if ($d.IsBoot -or $d.IsSystem) { throw "disk $Disk is a system disk" }
    if (Get-Partition -DiskNumber $Disk -ErrorAction SilentlyContinue | Where-Object DriveLetter) { throw "disk $Disk has a volume with a drive letter: not written" }
    $length = (Get-Item $Image).Length
    if ($length % 512 -ne 0 -or $length -gt $Size) { throw "the image does not fit the card" }
    Say "writing $length bytes to disk $Disk ($($d.FriendlyName))"
    $in = [System.IO.File]::OpenRead($Image)
    $out = New-Object System.IO.FileStream("\\.\PHYSICALDRIVE$Disk", [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::ReadWrite)
    $buf = New-Object byte[] (4MB); $left = $length; $started = Get-Date
    while ($left -gt 0) {
        $want = [int][math]::Min([int64]$buf.Length, $left); $got = 0
        while ($got -lt $want) { $n = $in.Read($buf, $got, $want - $got); if ($n -le 0) { throw "the image ended early" }; $got += $n }
        $out.Write($buf, 0, $want); $left -= $want
    }
    $out.Flush($true); $in.Close()
    Say "written in $([int]((Get-Date) - $started).TotalSeconds) s; reading back"
    [void]$out.Seek(0, [System.IO.SeekOrigin]::Begin)
    $sha = [System.Security.Cryptography.SHA256]::Create(); $left = $length
    while ($left -gt 0) {
        $want = [int][math]::Min([int64]$buf.Length, $left); $got = 0
        while ($got -lt $want) { $n = $out.Read($buf, $got, $want - $got); if ($n -le 0) { throw "the card ended early" }; $got += $n }
        [void]$sha.TransformBlock($buf, 0, $want, $null, 0); $left -= $want
    }
    [void]$sha.TransformFinalBlock($buf, 0, 0); $out.Close()
    Say ("card sha256 " + (($sha.Hash | ForEach-Object { $_.ToString("x2") }) -join ""))
    Say "done"
} catch { Say "FAILED: $($_.Exception.Message)" }

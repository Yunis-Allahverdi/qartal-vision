# Re-encode an mp4 to H.264 (Main, 4:2:0) at a set bitrate with the Windows Media Foundation
# encoder (WinRT MediaTranscoder), no ffmpeg needed. Used by showcase.py.
# Example: powershell -NoProfile -ExecutionPolicy Bypass -File src/mf_h264.ps1 -In raw.mp4 -Out out.mp4 -Bitrate 15000000
param([string]$In, [string]$Out, [int]$Bitrate = 15000000, [int]$Fps = 25)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$m = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 }
function Wait-Op($op, $type) {
    $t = ($m | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0].MakeGenericMethod($type).Invoke($null, @($op))
    $t.Wait(-1) | Out-Null; $t.Result
}
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Transcoding.MediaTranscoder, Windows.Media.Transcoding, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media.MediaProperties, ContentType = WindowsRuntime] | Out-Null
$In = [IO.Path]::GetFullPath($In); $Out = [IO.Path]::GetFullPath($Out)
$src = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($In)) ([Windows.Storage.StorageFile])
$dir = Wait-Op ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync([IO.Path]::GetDirectoryName($Out))) ([Windows.Storage.StorageFolder])
$dst = Wait-Op ($dir.CreateFileAsync([IO.Path]::GetFileName($Out), [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$p = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD1080p)
$p.Video.Bitrate = $Bitrate
$p.Video.Width = 1920; $p.Video.Height = 1080
$p.Video.FrameRate.Numerator = $Fps; $p.Video.FrameRate.Denominator = 1
$p.Audio = $null
$tr = New-Object Windows.Media.Transcoding.MediaTranscoder
$prep = Wait-Op ($tr.PrepareFileTranscodeAsync($src, $dst, $p)) ([Windows.Media.Transcoding.PrepareTranscodeResult])
if (-not $prep.CanTranscode) { throw "cannot transcode: $($prep.FailureReason)" }
$t = ($m | Where-Object { $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncActionWithProgress`1' })[0].MakeGenericMethod([double]).Invoke($null, @($prep.TranscodeAsync()))
$t.Wait(-1) | Out-Null
"ok $((Get-Item $Out).Length)"

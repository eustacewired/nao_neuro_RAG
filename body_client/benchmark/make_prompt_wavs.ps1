# body_client/benchmark/make_prompt_wavs.ps1
#
# Synthesizes one WAV per line of prompts.txt using Windows' built-in
# speech engine (System.Speech), in the format the client records:
# 16 kHz, 16-bit, mono. Output: wavs/01.wav, wavs/02.wav, ...
#
# The WAVs are git-ignored (*.wav), so regenerate them with this script.
# Run once; the WAV runner then posts the SAME files every run.
#
#   powershell -ExecutionPolicy Bypass -File body_client\benchmark\make_prompt_wavs.ps1

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$outDir = Join-Path $here "wavs"
New-Item -ItemType Directory -Force $outDir | Out-Null

Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
Write-Output "Voice: $($synth.Voice.Name)"

$prompts = Get-Content (Join-Path $here "prompts.txt") | Where-Object { $_.Trim() -ne "" }
$i = 0
foreach ($text in $prompts) {
    $i++
    $path = Join-Path $outDir ("{0:D2}.wav" -f $i)
    $synth.SetOutputToWaveFile($path, $format)
    $synth.Speak($text)
    $synth.SetOutputToNull()   # closes the file
    Write-Output ("{0:D2}.wav  {1}" -f $i, $text)
}
$synth.Dispose()

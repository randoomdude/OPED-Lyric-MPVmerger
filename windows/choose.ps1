[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[Windows.Forms.Application]::EnableVisualStyles()
$form = New-Object Windows.Forms.Form
$form.Text = 'Lyric-MPVmerger'
$form.Font = New-Object Drawing.Font('Segoe UI', 10)
$form.AutoScaleMode = 'Dpi'
$form.ClientSize = New-Object Drawing.Size(486, 282)
$form.FormBorderStyle = 'FixedDialog'
$form.StartPosition = 'CenterScreen'
$form.MaximizeBox = $false

function Add-Control($type, $text, $x, $y, $w, $h) {
    $control = New-Object "Windows.Forms.$type"
    $control.Text = $text
    $control.SetBounds($x, $y, $w, $h)
    $form.Controls.Add($control)
    return $control
}

$pick = Add-Control Button 'Open episode file…' 18 14 450 40
$null = Add-Control Label 'Stream URL' 18 73 430 22
$urlInput = Add-Control TextBox '' 18 98 450 27
$null = Add-Control Label 'Series title (if missing from the URL)' 18 141 360 22
$null = Add-Control Label 'Episode' 393 141 75 22
$nameInput = Add-Control TextBox '' 18 168 360 27
$epInput = Add-Control TextBox '' 393 168 75 27
$play = Add-Control Button 'Play stream in mpv' 18 218 450 39
$pick.Add_Click({
    $open = New-Object Windows.Forms.OpenFileDialog
    $open.Title = 'Choose an episode'
    $open.Filter = 'Video files|*.mkv;*.mp4;*.webm;*.avi;*.m4v;*.mov;*.ts|All files|*.*'
    try {
        if ($open.ShowDialog($form) -eq [Windows.Forms.DialogResult]::OK) {
            $form.Tag = @($open.FileName, '', 0)
            $form.Close()
        }
    } finally { $open.Dispose() }
})
$play.Add_Click({
    $address = $null
    $number = 0
    if (-not [Uri]::TryCreate($urlInput.Text.Trim(), [UriKind]::Absolute, [ref]$address) -or $address.Scheme -notin @('http','https')) {
        [void][Windows.Forms.MessageBox]::Show($form, 'Enter a playable HTTP or HTTPS video URL.', 'Open stream')
        return
    }
    if ($epInput.Text.Trim() -and (-not [int]::TryParse($epInput.Text.Trim(), [ref]$number) -or $number -lt 1)) {
        [void][Windows.Forms.MessageBox]::Show($form, 'Enter a positive episode number.', 'Open stream')
        return
    }
    $form.Tag = @($urlInput.Text.Trim(), $nameInput.Text.Trim(), $number)
    $form.Close()
})
try {
    [void]$form.ShowDialog()
    if ($null -ne $form.Tag) { [Console]::Write((ConvertTo-Json -InputObject $form.Tag -Compress)) }
} finally { $form.Dispose() }

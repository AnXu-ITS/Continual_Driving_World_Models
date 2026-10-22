$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskDocx = Join-Path $taskRoot 'E1_E5_All_in_One_实验设计与数据分析_20261013.docx'
$taskPdf = Join-Path $taskRoot 'word_render.pdf'
$taskWord = New-Object -ComObject Word.Application
$taskWord.Visible = $false
$taskWord.DisplayAlerts = 0
try {
    $taskDocument = $taskWord.Documents.Open($taskDocx, $false, $true)
    $taskDocument.ExportAsFixedFormat($taskPdf, 17)
    $taskDocument.Close(0)
} finally {
    $taskWord.Quit()
    [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord)
}

param([string]$Html, [string]$Docx, [string]$Pdf)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {
    $doc = $word.Documents.Open($Html)
    $doc.ActiveWindow.View.Type = 3          # print layout
    # Embed linked pictures so the .docx is self-contained
    foreach ($s in @($doc.InlineShapes)) {
        if ($s.LinkFormat -ne $null) { $s.LinkFormat.SavePictureWithDocument = $true; $s.LinkFormat.BreakLink() }
    }
    $ps = $doc.PageSetup
    $ps.PageWidth = 612; $ps.PageHeight = 792  # US Letter in points
    $ps.TopMargin = 61; $ps.BottomMargin = 61; $ps.LeftMargin = 65; $ps.RightMargin = 65
    # Page numbers in footer
    $footer = $doc.Sections.Item(1).Footers.Item(1)
    [void]$footer.PageNumbers.Add(1, $true)
    $doc.SaveAs2($Docx, 16)
    $doc.SaveAs2($Pdf, 17)
    $pages = $doc.ComputeStatistics(2)
    # page on which "References" heading starts
    $rng = $doc.Content
    $f = $rng.Find
    $null = $f.Execute("References")
    $refPage = $rng.Information(3)
    Write-Output "pages=$pages referencesStartOnPage=$refPage"
    $doc.Close($false)
} finally { $word.Quit() }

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
    # Whole document (body, tables, footer): Arial, black text
    $doc.Content.Font.Name = "Arial"; $doc.Content.Font.Color = 0
    $footer.Range.Font.Name = "Arial"; $footer.Range.Font.Color = 0
    $doc.SaveAs2($Docx, 16)
    $doc.SaveAs2($Pdf, 17)
    $pages = $doc.ComputeStatistics(2)
    # page on which the appendices start (main body must end by page 7)
    $rng = $doc.Content
    $f = $rng.Find
    $null = $f.Execute("Appendix A.")
    $appPage = $rng.Information(3)
    Write-Output "pages=$pages appendixStartsOnPage=$appPage"
    $doc.Close($false)
} finally { $word.Quit() }

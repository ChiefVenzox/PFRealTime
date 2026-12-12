import Foundation
import AppKit
import CoreGraphics
import CoreText

// Native Swift PDF renderer for the bilingual Phase 29A-R4 Markdown reports.
// It deliberately uses no Python or external PDF conversion service.
guard CommandLine.arguments.count == 3 else {
    fputs("Usage: swift ReportPDF.swift input.md output.pdf\n", stderr)
    exit(2)
}
let input = URL(fileURLWithPath: CommandLine.arguments[1])
let output = URL(fileURLWithPath: CommandLine.arguments[2])
let markdown = try String(contentsOf: input, encoding: .utf8)
try FileManager.default.createDirectory(at: output.deletingLastPathComponent(),
                                        withIntermediateDirectories: true)
var mediaBox = CGRect(x: 0, y: 0, width: 595.28, height: 841.89)
guard let context = CGContext(output as CFURL, mediaBox: &mediaBox, nil) else {
    fputs("Cannot create PDF context\n", stderr)
    exit(1)
}
let left: CGFloat = 44
let right: CGFloat = 44
let textWidth = mediaBox.width - left - right
var cursorY: CGFloat = 0
var pageNumber = 0
let baseFont = CTFontCreateWithName("Helvetica" as CFString, 8.8, nil)
let boldFont = CTFontCreateWithName("Helvetica-Bold" as CFString, 9.8, nil)
let headingFont = CTFontCreateWithName("Helvetica-Bold" as CFString, 12.8, nil)
let titleFont = CTFontCreateWithName("Helvetica-Bold" as CFString, 17.5, nil)
let monoFont = CTFontCreateWithName("Menlo" as CFString, 8.2, nil)

func drawText(_ raw: String, font: CTFont, at x: CGFloat, y: CGFloat, gray: CGFloat = 0) {
    let attrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String):
            CGColor(gray: gray, alpha: 1),
    ]
    let attributed = NSAttributedString(string: raw, attributes: attrs)
    let typesetter = CTTypesetterCreateWithAttributedString(attributed as CFAttributedString)
    let length = attributed.length
    var index = 0
    let leading = CTFontGetSize(font) * 1.28
    while index < length {
        let count = max(1, CTTypesetterSuggestLineBreak(typesetter, index, textWidth - (x - left)))
        if cursorY < 52 { newPage() }
        let line = CTTypesetterCreateLine(typesetter, CFRange(location: index, length: min(count, length - index)))
        context.textPosition = CGPoint(x: x, y: cursorY)
        CTLineDraw(line, context)
        cursorY -= leading
        index += count
        while index < length && (attributed.string as NSString).character(at: index) == 32 { index += 1 }
    }
}

func newPage() {
    if pageNumber > 0 { context.endPDFPage() }
    context.beginPDFPage(nil)
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(mediaBox)
    pageNumber += 1
    cursorY = mediaBox.height - 47
    let header = "PFRealTime · Phase 29A · Integration Regression Audit"
    let headerAttrs: [NSAttributedString.Key: Any] = [
        NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName("Helvetica" as CFString, 7.5, nil),
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(gray: 0.38, alpha: 1),
    ]
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: header, attributes: headerAttrs) as CFAttributedString)
    context.textPosition = CGPoint(x: left, y: mediaBox.height - 29)
    CTLineDraw(line, context)
    let footer = CTLineCreateWithAttributedString(NSAttributedString(string: "Page \(pageNumber)", attributes: headerAttrs) as CFAttributedString)
    context.textPosition = CGPoint(x: mediaBox.width - right - 34, y: 28)
    CTLineDraw(footer, context)
    context.setStrokeColor(CGColor(gray: 0.82, alpha: 1))
    context.setLineWidth(0.5)
    context.move(to: CGPoint(x: left, y: mediaBox.height - 35))
    context.addLine(to: CGPoint(x: mediaBox.width - right, y: mediaBox.height - 35))
    context.strokePath()
}

func clean(_ line: String) -> String {
    var result = line
    result = result.replacingOccurrences(of: #"\[([^\]]+)\]\([^\)]+\)"#, with: "$1", options: .regularExpression)
    result = result.replacingOccurrences(of: "**", with: "")
    result = result.replacingOccurrences(of: "`", with: "")
    result = result.replacingOccurrences(of: "|", with: "  ·  ")
    return result
}

newPage()
var tableHeaders: [String] = []
for raw in markdown.components(separatedBy: .newlines) {
    let trimmed = raw.trimmingCharacters(in: .whitespaces)
    if trimmed == "<!-- PDF_PAGE_BREAK -->" { newPage(); continue }
    if trimmed.isEmpty { tableHeaders = []; cursorY -= 6; continue }
    if trimmed.range(of: #"^\|?[\s:|-]+\|?$"#, options: .regularExpression) != nil { continue }
    if trimmed.hasPrefix("|") {
        let cells = trimmed.split(separator: "|", omittingEmptySubsequences: true)
            .map { clean(String($0).trimmingCharacters(in: .whitespaces)) }
        if tableHeaders.isEmpty { tableHeaders = cells; continue }
        let detail = zip(tableHeaders, cells).enumerated().map { index, pair in
            index == 0 ? pair.1 : "\(pair.0): \(pair.1)"
        }.joined(separator: "  ·  ")
        drawText(detail, font: baseFont, at: left + 8, y: cursorY)
        cursorY -= 3
        continue
    }
    tableHeaders = []
    let level = trimmed.prefix(while: { $0 == "#" }).count
    if level > 0 {
        cursorY -= level == 1 ? 8 : 5
        let title = clean(String(trimmed.dropFirst(level)).trimmingCharacters(in: .whitespaces))
        drawText(title, font: level == 1 ? titleFont : (level == 2 ? headingFont : boldFont), at: left, y: cursorY)
        cursorY -= 6
    } else if trimmed.hasPrefix("- ") || trimmed.first?.isNumber == true {
        drawText(clean(trimmed), font: baseFont, at: left + 10, y: cursorY)
        cursorY -= 2
    } else {
        drawText(clean(trimmed), font: baseFont, at: left, y: cursorY)
        cursorY -= 3
    }
}
context.endPDFPage()
context.closePDF()
print("Wrote \(output.path) (\(pageNumber) pages)")

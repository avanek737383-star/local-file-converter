import Foundation
import Vision
import AppKit

// vision_labels.swift — offline image classification for the Local File
// Converter's descriptive naming. Prints "identifier<TAB>confidence" for
// every VNClassifyImageRequest result, highest confidence first.
// Usage: swift vision_labels.swift <image-path>
// Exit code 0 with no output means "no labels"; failures exit non-zero.
guard CommandLine.arguments.count >= 2 else {
    FileHandle.standardError.write("usage: vision_labels.swift <image>\n".data(using: .utf8)!)
    exit(2)
}
let path = CommandLine.arguments[1]
guard let img = NSImage(contentsOfFile: path),
      let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    FileHandle.standardError.write("could not load image\n".data(using: .utf8)!)
    exit(1)
}
let request = VNClassifyImageRequest()
let handler = VNImageRequestHandler(cgImage: cg, options: [:])
do {
    try handler.perform([request])
} catch {
    FileHandle.standardError.write("vision failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}
let results = (request.results ?? []).sorted { $0.confidence > $1.confidence }
for obs in results {
    print("\(obs.identifier)\t\(String(format: "%.4f", obs.confidence))")
}

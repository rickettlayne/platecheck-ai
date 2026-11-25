import Foundation
import Vision

// Read an oriented PNG from stdin; return recognized text without persisting photos.
let data = FileHandle.standardInput.readDataToEndOfFile()
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.recognitionLanguages = ["en-US"]
do {
    try VNImageRequestHandler(data: data, options: [:]).perform([request])
    let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    let result = try JSONSerialization.data(withJSONObject: lines)
    FileHandle.standardOutput.write(result)
} catch {
    FileHandle.standardError.write(Data("Photo text could not be read.\n".utf8))
    exit(1)
}

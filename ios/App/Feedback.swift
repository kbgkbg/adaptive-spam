import Foundation

// Feedback never leaves the host app. Avoid storing SMS bodies or sender identifiers.
struct Feedback: Codable, Identifiable {
    var id = UUID()
    let date: Date
    let vector: [Double]
    let spam: Bool
    let checkpoint: String
}

enum LocalMemory {
    static let url = FileManager.default.urls(for: .applicationSupportDirectory,
                                             in: .userDomainMask)[0].appendingPathComponent("feedback.json")

    static func read() throws -> [Feedback] {
        if !FileManager.default.fileExists(atPath: url.path) { return [] }
        return try JSONDecoder().decode([Feedback].self, from: Data(contentsOf: url))
    }

    static func write(_ rows: [Feedback]) throws {
        if rows.isEmpty {
            if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
            return
        }
        var folder = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var flags = URLResourceValues()
        flags.isExcludedFromBackup = true
        try folder.setResourceValues(flags)
        try JSONEncoder().encode(rows).write(to: url, options: [.atomic, .completeFileProtection])
    }

    static func adjusted(_ query: ResultRow, _ rows: [Feedback], _ key: String) -> Double {
        func norm(_ x: [Double]) -> Double { sqrt(x.reduce(0) { $0 + $1 * $1 }) }
        let scale = norm(query.vector)
        let top = rows.filter { $0.checkpoint == key }.map { item -> (Double, Double) in
            let dot = zip(item.vector, query.vector).reduce(0.0) { $0 + $1.0 * $1.1 }
            let similarity = dot / max(1e-12, norm(item.vector) * scale)
            return (similarity, item.spam ? 1 : -1)
        }.sorted { $0.0 > $1.0 }.prefix(3)
        guard let first = top.first, first.0 > 0.7 else { return query.score }
        let vote = top.reduce(0.0) { $0 + max(0, $1.0) * $1.1 }
        return query.score + 2 * vote / Double(top.count)
    }
}

import CoreML
import Foundation
import Darwin

enum Benchmark {
    static func memoryMiB() -> Double? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return Double(info.phys_footprint) / 1048576
    }

    static func run() -> [String] {
        let configs: [(String, MLComputeUnits)] = [
            ("CPU", .cpuOnly), ("CPU + GPU", .cpuAndGPU), ("CPU + Neural Engine", .cpuAndNeuralEngine)
        ]
        let clock = { ProcessInfo.processInfo.systemUptime * 1000 }
        return configs.map { title, units in
            autoreleasepool { () -> String in
                do {
                    let start = clock()
                    let engine = try Runtime(units)
                    let load = clock() - start
                    let error = try engine.verify()
                    // Verify every fixture, then time only actionable inputs.
                    let examples = engine.metadata.fixtures.map { $0.text }.filter {
                        !Runtime.compact(Runtime.normalize($0).0).isEmpty
                    }
                    guard !examples.isEmpty else { throw CheckError.assets }
                    var result = String(format: "%@\n로딩 %.2f ms · 최대 오차 %.4f", title, load, error)
                    for size in [1, 16] {
                        var times = [Double]()
                        for i in 0..<40 {
                            let t = clock()
                            for j in 0..<size {
                                _ = try engine.check(examples[(i + j) % examples.count])
                            }
                            times.append(clock() - t)
                        }
                        times.sort()
                        result += String(format: "\n%d건 중앙값 %.2f · P95 %.2f ms", size,
                                         (times[19] + times[20]) / 2, times[37])
                    }
                    if let usage = memoryMiB() {
                        result += String(format: "\n측정 직후 앱 전체 %.1f MiB", usage)
                    }
                    return result
                } catch {
                    return title + " · 모델 또는 예시 검증 실패"
                }
            }
        }
    }
}

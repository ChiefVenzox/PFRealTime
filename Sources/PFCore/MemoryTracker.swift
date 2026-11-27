import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Cross-platform utility to measure exact physical resident memory (RSS) from the OS kernel,
/// clearly separating measured runtime memory from theoretical tensor estimates.
public struct MemoryTracker: Sendable {
    /// Returns current resident memory (RSS) in bytes.
    public static func currentResidentMemoryBytes() -> Int {
        var rss: Int = 0
        #if os(Linux)
        if let status = try? String(contentsOfFile: "/proc/self/status", encoding: .utf8) {
            for line in status.split(separator: "\n") {
                if line.hasPrefix("VmRSS:") {
                    let parts = line.split(separator: " ").filter { !$0.isEmpty }
                    if parts.count >= 2, let kb = Int(parts[1]) {
                        rss = kb * 1024
                    }
                    break
                }
            }
        }
        #elseif os(macOS)
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / 4)
        let kerr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        if kerr == KERN_SUCCESS {
            rss = Int(info.resident_size)
        }
        #endif
        return rss
    }

    /// Returns peak resident set size (Peak RSS / VmHWM) in bytes.
    public static func peakResidentMemoryBytes() -> Int {
        var usage = rusage()
        #if os(Linux)
        if getrusage(RUSAGE_SELF.rawValue, &usage) == 0 {
            // On Linux, ru_maxrss is returned in Kilobytes
            return usage.ru_maxrss * 1024
        }
        #else
        if getrusage(RUSAGE_SELF, &usage) == 0 {
            // On Darwin/macOS, ru_maxrss is returned in Bytes
            return usage.ru_maxrss
        }
        #endif
        return 0
    }
}

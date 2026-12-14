import AppKit
import Darwin
import ImageIO
import Metal
import SwiftUI
import UniformTypeIdentifiers

private enum WorkerPipeReader {
    /// Read one currently available chunk. FileHandle.readData(ofLength:) can
    /// wait for the entire requested length while a persistent worker is alive.
    static func readChunk(from handle: FileHandle) -> Data? {
        var bytes = Data(count: 65_536)
        let amount = bytes.withUnsafeMutableBytes { buffer -> Int in
            while true {
                let count = Darwin.read(handle.fileDescriptor, buffer.baseAddress!, buffer.count)
                if count < 0 && errno == EINTR { continue }
                return count
            }
        }
        guard amount >= 0 else { return nil }
        bytes.count = amount
        return bytes
    }
}

enum ImageAttachmentError: Error {
    case invalid, tooLarge, unavailable

    var message: String {
        switch self {
        case .invalid: return "Choose one PNG or JPEG image."
        case .tooLarge: return "Images must be 4 MiB or smaller."
        case .unavailable: return "The image could not be read. Choose it again."
        }
    }
}

struct ImageAttachment {
    static let maximumBytes = 4 * 1024 * 1024
    let bytes: Data
    let mediaType: String

    init(bytes: Data) throws {
        guard !bytes.isEmpty else { throw ImageAttachmentError.invalid }
        guard bytes.count <= Self.maximumBytes else { throw ImageAttachmentError.tooLarge }
        if bytes.starts(with: [137, 80, 78, 71, 13, 10, 26, 10]) { mediaType = "image/png" }
        else if bytes.starts(with: [255, 216, 255]), bytes.suffix(2) == Data([255, 217]) { mediaType = "image/jpeg" }
        else { throw ImageAttachmentError.invalid }
        self.bytes = bytes
    }

    static func read(_ url: URL) throws -> ImageAttachment {
        guard url.isFileURL else { throw ImageAttachmentError.invalid }
        let descriptor = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard descriptor >= 0 else { throw ImageAttachmentError.unavailable }
        defer { Darwin.close(descriptor) }
        var before = stat()
        guard fstat(descriptor, &before) == 0, before.st_mode & S_IFMT == S_IFREG,
              before.st_size > 0 else { throw ImageAttachmentError.invalid }
        guard before.st_size <= maximumBytes else { throw ImageAttachmentError.tooLarge }
        var data = Data(count: Int(before.st_size))
        let expected = data.count
        let readCount = data.withUnsafeMutableBytes { buffer -> Int in
            var offset = 0
            while offset < expected {
                let amount = Darwin.read(descriptor, buffer.baseAddress!.advanced(by: offset), expected - offset)
                if amount < 0 && errno == EINTR { continue }
                guard amount > 0 else { return -1 }
                offset += amount
            }
            return offset
        }
        var after = stat()
        guard readCount == expected, fstat(descriptor, &after) == 0,
              before.st_dev == after.st_dev, before.st_ino == after.st_ino,
              before.st_size == after.st_size,
              before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec,
              before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec,
              before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec,
              before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec else {
            throw ImageAttachmentError.unavailable
        }
        return try ImageAttachment(bytes: data)
    }

    var thumbnail: NSImage? {
        let sourceOptions = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithData(bytes as CFData, sourceOptions),
              CGImageSourceGetCount(source) == 1,
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0, width <= 16_384, height <= 16_384,
              Int64(width) * Int64(height) <= 32_000_000 else { return nil }
        let options = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                       kCGImageSourceCreateThumbnailWithTransform: true,
                       kCGImageSourceThumbnailMaxPixelSize: 256,
                       kCGImageSourceShouldCacheImmediately: false] as CFDictionary
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options) else { return nil }
        return NSImage(cgImage: image, size: .zero)
    }
}

struct ModelImageLimits {
    let sourcePixels: Int64
    let processedPixels: Int64
    let imageTokens: Int64

    init?(_ value: Any?) {
        guard let value = value as? [String: Any],
              let source = SupportMetadata.integer(value["max_source_pixels"]), source > 0,
              let processed = SupportMetadata.integer(value["max_processed_pixels"]), processed > 0,
              let tokens = SupportMetadata.integer(value["max_image_tokens"]), tokens > 0 else { return nil }
        sourcePixels = source; processedPixels = processed; imageTokens = tokens
    }

    var summary: String { "Image processing: up to \(processedPixels.formatted()) pixels" }
    var help: String {
        "Attach one PNG or JPEG up to 4 MiB and \(sourcePixels.formatted()) source pixels. " +
        "This model processes up to \(processedPixels.formatted()) pixels (\(imageTokens.formatted()) image tokens), " +
        "subject to available memory and request context."
    }
}

final class AttachmentStaging {
    let root: URL
    private let descriptor: Int32
    private var entries = Set<String>()

    init() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("stark-attachments-" + UUID().uuidString.lowercased(), isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                               attributes: [.posixPermissions: 0o700])
        guard let path = Darwin.realpath(directory.path, nil) else {
            try? FileManager.default.removeItem(at: directory)
            throw ImageAttachmentError.unavailable
        }
        defer { free(path) }
        root = URL(fileURLWithPath: String(cString: path), isDirectory: true)
        descriptor = Darwin.open(root.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard descriptor >= 0, fchmod(descriptor, 0o700) == 0 else {
            if descriptor >= 0 { Darwin.close(descriptor) }
            try? FileManager.default.removeItem(at: root)
            throw ImageAttachmentError.unavailable
        }
    }

    func stage(_ image: ImageAttachment) throws -> [String: Any] {
        let identifier = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let file = Darwin.openat(descriptor, identifier, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard file >= 0 else { throw ImageAttachmentError.unavailable }
        var complete = false
        defer { Darwin.close(file); if !complete { Darwin.unlinkat(descriptor, identifier, 0) } }
        guard fchmod(file, 0o600) == 0 else { throw ImageAttachmentError.unavailable }
        let written = image.bytes.withUnsafeBytes { buffer -> Bool in
            var offset = 0
            while offset < buffer.count {
                let amount = Darwin.write(file, buffer.baseAddress!.advanced(by: offset), buffer.count - offset)
                if amount < 0 && errno == EINTR { continue }
                guard amount > 0 else { return false }
                offset += amount
            }
            return true
        }
        guard written else { throw ImageAttachmentError.unavailable }
        complete = true
        entries.insert(identifier)
        return ["id": identifier, "media_type": image.mediaType, "byte_length": image.bytes.count]
    }

    func clear() {
        for entry in entries { Darwin.unlinkat(descriptor, entry, 0) }
        entries.removeAll()
    }

    deinit {
        clear()
        var pinned = stat(), current = stat()
        if fstat(descriptor, &pinned) == 0, lstat(root.path, &current) == 0,
           pinned.st_dev == current.st_dev, pinned.st_ino == current.st_ino {
            Darwin.rmdir(root.path)
        }
        Darwin.close(descriptor)
    }
}

enum ModelToolSupport: String {
    case available, unavailable, unchecked

    init(_ value: Any?) {
        guard let raw = value as? [String: Any],
              let status = raw["status"] as? String,
              let parsed = Self(rawValue: status) else { self = .unchecked; return }
        self = parsed
    }

    var title: String {
        switch self {
        case .available: return "Tools available"
        case .unavailable: return "Tools unavailable"
        case .unchecked: return "Tools unchecked"
        }
    }

    var help: String {
        switch self {
        case .available: return "Stark supports this model’s tool-call format. Tool-use quality needs a separate model test."
        case .unavailable: return "This model’s template has no reviewed tool-call parser in Stark."
        case .unchecked: return "Stark could not inspect this model’s tool-call format."
        }
    }
}

struct InstalledModelDisplay: Equatable {
    let groupID: String
    let groupName: String
    let familyID: String?
    let quantization: String?
    let quantizationName: String?
    let weightBytes: Int64?
    let sourceRevision: String?
    let upstreamRepo: String?
    let toolSupport: ModelToolSupport

    var variantLabel: String? {
        if let quantizationName { return quantizationName }
        switch quantization?.components(separatedBy: " (").first {
        case "Lily q4-xl": return "Lily q4"
        case "MLX mixed 4/8-bit": return "MLX"
        case "MLX-Serve mixed 4/8-bit": return "MLX-Serve"
        default: return nil
        }
    }

    var repositoryURL: URL? {
        let grouped = groupID.hasPrefix("repo:") ? String(groupID.dropFirst(5)) : nil
        guard let repository = grouped.flatMap({ Self.validRepository($0) ? $0 : nil }) ?? upstreamRepo else { return nil }
        return URL(string: "https://huggingface.co/" + repository)
    }

    init?(_ value: Any?) {
        guard let value = value as? [String: Any], SupportMetadata.schemaOne(value),
              let groupID = Self.text(value["group_id"], maximum: 512),
              let groupName = Self.text(value["group_name"], maximum: 256) else { return nil }
        for key in ["family_id", "quantization", "source_revision", "upstream_repo"] {
            guard value[key] == nil || value[key] is NSNull || value[key] is String else { return nil }
        }
        let familyID = value["family_id"] as? String
        if let familyID = familyID, ModelFamily.displayName(for: familyID) == nil { return nil }
        let quantization = value["quantization"] as? String
        if let quantization = quantization,
           Self.text(quantization, maximum: SupportMetadata.quantizationLabelMaxBytes) == nil { return nil }
        quantizationName = Self.text(value["quantization_name"], maximum: SupportMetadata.quantizationLabelMaxBytes)
        let revision = value["source_revision"] as? String
        if let revision = revision, revision.utf8.count != 40 || !revision.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) { return nil }
        let upstream = value["upstream_repo"] as? String
        if let upstream, !Self.validRepository(upstream) { return nil }
        var bytes: Int64?
        if let raw = value["weight_bytes"], !(raw is NSNull) {
            guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.int64Value >= 0, number.compare(NSNumber(value: number.int64Value)) == .orderedSame else { return nil }
            bytes = number.int64Value
        }
        self.groupID = groupID; self.groupName = groupName; self.familyID = familyID
        self.quantization = quantization; weightBytes = bytes; sourceRevision = revision
        upstreamRepo = upstream
        toolSupport = ModelToolSupport(value["tool_support"])
    }

    private static func validRepository(_ value: String) -> Bool {
        value.range(of: "^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$",
                    options: .regularExpression) == value.startIndex..<value.endIndex
    }

    private static func text(_ value: Any?, maximum: Int) -> String? {
        guard let value = SupportMetadata.string(value, maximum: maximum),
              value.unicodeScalars.allSatisfy({ $0.value >= 32 && $0.value != 127 }) else { return nil }
        return value
    }
}

enum ModelArtifactMode: String, CaseIterable {
    case text
    case decision
    case visionLanguage = "vision-language"
    var title: String {
        switch self {
        case .text: return "Text"
        case .decision: return "Decision and images"
        case .visionLanguage: return "Text and images"
        }
    }
}

struct InstalledModelRemoval: Equatable {
    enum Action: String {
        case trash, unregister, unavailable
        var title: String {
            switch self {
            case .trash: return "Move to Trash"
            case .unregister: return "Remove from Stark"
            case .unavailable: return "Removal unavailable"
            }
        }
    }
    let action: Action
    let label: String
    let message: String

    init?(_ value: Any?) {
        guard let raw = value as? [String: Any], SupportMetadata.schemaOne(raw),
              let action = (raw["action"] as? String).flatMap(Action.init(rawValue:)),
              let label = SupportMetadata.string(raw["label"], maximum: 64),
              let message = SupportMetadata.string(raw["message"]) else { return nil }
        self.action = action; self.label = label; self.message = message
    }
}

struct InstalledModel: Identifiable, Equatable {
    let id: String
    let name: String
    let path: String
    let apiID: String
    let isAvailable: Bool
    let display: InstalledModelDisplay?
    let artifactMode: ModelArtifactMode?
    let removal: InstalledModelRemoval?
    let source: String?
    let decisionOnly: Bool

    var displayName: String { ModelsInventory.readableName(name, display: display) }

    // JevK5 uses the Qwen text runtime for both scoring and generation.
    var prefersDecisionMetrics: Bool {
        decisionOnly || source == "huggingface:alibiserikbay/JevK5" || display?.groupID == "repo:alibiserikbay/JevK5"
    }

    init(id: String, name: String, path: String, apiID: String, isAvailable: Bool = true, display: InstalledModelDisplay? = nil,
         artifactMode: ModelArtifactMode? = .text, removal: InstalledModelRemoval? = nil, source: String? = nil,
         decisionOnly: Bool = false) {
        self.id = id; self.name = name; self.path = path; self.apiID = apiID; self.isAvailable = isAvailable; self.display = display
        self.artifactMode = artifactMode; self.removal = removal; self.source = source
        self.decisionOnly = decisionOnly || artifactMode == .decision
    }
}

struct ChatMessage: Identifiable {
    let id = UUID()
    let text: String
    let isUser: Bool
    var image: ImageAttachment? = nil
}

enum PlaygroundMode: String, CaseIterable, Identifiable {
    case chat, decision
    var id: String { rawValue }
    var title: String { self == .chat ? "Chat" : "Decision" }
}

struct DecisionResult {
    let answers: [String]
    let probabilities: [Double]
    let choiceIndex: Int
    var choice: String { answers[choiceIndex] }
}

struct RequestMetrics {
    enum Work: Equatable {
        case questions(Int)
        case outputTokens(Int)
    }

    let responseSeconds: Double
    let inputTokens: Int
    let work: Work

    init?(_ event: [String: Any]) {
        guard let seconds = GenerationTimingProgress.seconds(event["response_seconds"]),
              let tokens = GenerationTimingProgress.count(event["input_tokens"]) else { return nil }
        switch event["event"] as? String {
        case "decision_metrics":
            guard let count = GenerationTimingProgress.count(event["questions"]), count > 0 else { return nil }
            work = .questions(count)
        case "metrics":
            guard let count = GenerationTimingProgress.count(event["output_tokens"]) else { return nil }
            work = .outputTokens(count)
        default: return nil
        }
        responseSeconds = seconds
        inputTokens = tokens
    }

    static func duration(_ seconds: Double) -> String {
        if seconds < 1 { return String(format: "%.0f ms", seconds * 1000) }
        return GenerationTimingProgress.duration(seconds)
    }
}

struct ChatOptions {
    static let minimumThinkingBudgetOutputTokens = 4
    static let suggestedOutputLimit = 1_024
    static let suggestedThinkingBudget = 1_024

    var useModelSystemPrompt = true
    var systemPrompt = ""
    var contextTokens = 0
    var maxNewTokens = 0
    var thinking = false
    var thinkingBudgetTokens: Int?

    static func defaults(contextLimit: Int, outputLimit _: Int, thinkingBudgetTokens: Int? = nil) -> ChatOptions {
        var options = ChatOptions()
        options.contextTokens = contextLimit
        options.maxNewTokens = 0
        options.thinkingBudgetTokens = thinkingBudgetTokens
        return options
    }
}

struct TokenLimitDraft {
    let suggested: Int
    var isEnabled: Bool
    var customValue: String?

    init(suggested: Int, applied: Int? = nil) {
        self.suggested = suggested
        isEnabled = applied != nil
        customValue = applied.map(String.init)
    }

    func text(maximum: Int) -> String {
        customValue ?? String(min(suggested, maximum))
    }

    func tokens(maximum: Int) -> Int? {
        guard isEnabled, let value = Int(text(maximum: maximum).trimmingCharacters(in: .whitespacesAndNewlines)),
              value > 0, value <= maximum else { return nil }
        return value
    }
}

struct InstallProgress {
    var state = "waiting"
    var completedBytes: Int64 = 0
    var totalBytes: Int64?
    var transferredBytes: Int64?

    var showsProgressBar: Bool { (totalBytes ?? 0) > 0 }

    var fraction: Double {
        if state == "complete" || state == "skipped" { return 1 }
        guard let total = totalBytes, total > 0 else { return 0 }
        return min(1, max(0, Double(completedBytes) / Double(total)))
    }

    func detail(for phase: String) -> String {
        switch state {
        case "complete": return "Complete"
        case "skipped": return "Not needed"
        case "cancelled": return "Cancelled"
        case "failed": return "Failed"
        case "waiting": return "Waiting"
        default:
            if phase == "download", totalBytes == nil, let received = transferredBytes {
                return received > 0
                    ? ByteCountFormatter.string(fromByteCount: received, countStyle: .file) + " received"
                    : "Downloading…"
            }
            guard let total = totalBytes, total > 0 else {
                if phase == "download" {
                    if completedBytes > 0 {
                        return ByteCountFormatter.string(fromByteCount: completedBytes, countStyle: .file)
                    }
                    return "Downloading…"
                }
                return "Preparing…"
            }
            if completedBytes >= total { return phase == "download" ? "Verifying…" : "Finalizing…" }
            return String(format: "%.0f%%", fraction * 100)
        }
    }
}

enum ModelSupportMode: String, CaseIterable {
    case text, decision
    case visionLanguage = "vision-language"

    var title: String {
        switch self {
        case .text: return "Text"
        case .decision: return "Decision"
        case .visionLanguage: return "Image"
        }
    }

}

enum ModelModeSupport: String {
    case conditional, unsupported
}

private enum SupportMetadata {
    static let quantizationLabelMaxBytes = 256

    static func schemaOne(_ value: [String: Any]) -> Bool {
        guard let number = value["schema_version"] as? NSNumber else { return false }
        return CFGetTypeID(number) != CFBooleanGetTypeID() && number.doubleValue == 1
    }

    static func string(_ value: Any?, maximum: Int = 2_000) -> String? {
        guard let value = value as? String, !value.isEmpty, value.utf8.count <= maximum,
              !value.unicodeScalars.contains(where: { $0.value < 32 && $0 != "\n" && $0 != "\t" }) else { return nil }
        return value
    }

    static func strings(_ value: Any?, maximumCount: Int = 32) -> [String]? {
        guard let values = value as? [String], values.count <= maximumCount,
              values.allSatisfy({ string($0) != nil }) else { return nil }
        return values
    }

    static func displayCheck(_ value: String) -> String {
        switch value {
        case "tensor_and_operation_validation", "tensor_headers", "tensor_operations":
            return "Tensor layout and operations must pass validation."
        case "checkpoint_specific_execution", "native_loading", "local_execution":
            return "The checkpoint must run successfully in the native engine."
        case "direct_answer_template", "decision_template":
            return "Decision requires a direct-answer chat template."
        case "unique_single_token_labels", "single_token_labels":
            return "Decision answer labels must each map to a unique token."
        case "calibration_not_inherited", "checkpoint_calibration":
            return "Decision scores need calibration for this checkpoint and workload."
        case "qwen35_dense_bf16_geometry":
            return "Images require the supported dense BF16 geometry."
        case "reviewed_processing_programs":
            return "Images require a reviewed tokenizer, processor and chat template."
        case "local_image_checks":
            return "Images must pass checks on this Mac."
        case "tokenizer_and_template":
            return "The tokenizer and chat template must pass validation."
        default:
            if value.contains("_") && value.unicodeScalars.allSatisfy({ CharacterSet.alphanumerics.contains($0) || $0 == "_" }) {
                return value.replacingOccurrences(of: "_", with: " ").capitalized + "."
            }
            return value
        }
    }

    static func modes(_ value: Any?) -> [ModelSupportMode: ModelSupportReport.Status]? {
        guard let values = value as? [String: String], Set(values.keys) == Set(ModelSupportMode.allCases.map(\.rawValue)) else { return nil }
        var modes: [ModelSupportMode: ModelSupportReport.Status] = [:]
        for mode in ModelSupportMode.allCases {
            guard let status = values[mode.rawValue].flatMap(ModelSupportReport.Status.init(rawValue:)) else { return nil }
            modes[mode] = status
        }
        return modes
    }

    static func integer(_ value: Any?) -> Int64? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.int64Value >= 0, number.compare(NSNumber(value: number.int64Value)) == .orderedSame else { return nil }
        return number.int64Value
    }

    static func boolean(_ value: Any?) -> Bool? {
        guard let number = value as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else { return nil }
        return number.boolValue
    }

    static func revision(_ value: Any?) -> String? {
        guard let value = value as? String, value.utf8.count == 40,
              value.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else { return nil }
        return value
    }
}

struct ModelFamilyMode {
    let status: ModelModeSupport
    let message: String
    let caveats: [String]
}

struct ModelFamily: Identifiable {
    let id: String
    let name: String
    let architectureAliases: [String]
    let configClasses: [String]
    let modelKind: String
    let containers: [String]
    let sourceFormats: [String]
    let outputDtypes: [String]
    let modes: [ModelSupportMode: ModelFamilyMode]

    var displayName: String { Self.displayName(for: id) ?? name }

    static func displayName(for id: String) -> String? {
        switch id {
        case "qwen3": return "Qwen3"
        case "qwen2": return "Qwen2"
        case "qwen3_5": return "Qwen3.5 / 3.8"
        case "decider-flash-v1.3": return "Decider Flash v1.3"
        case "decider-v1.3": return "Decider v1.3"
        case "elephant-1": return "Elephant 1"
        case "qwen3_5_moe": return "Qwen3.5 MoE"
        case "qwen4_exp": return "Qwen3.8 Flash Next"
        case "qwen4_moe": return "Qwen4"
        case "glm5_next": return "GLM-5.3 Flash"
        case "hy4_flash": return "Hy4-flash"
        case "ricursive": return "Ripple-65B Preview"
        case "inkling2_loop": return "Inkling 2 Mini"
        case "llama": return "Llama"
        case "mistral": return "Mistral"
        case "gemma2": return "Gemma 2"
        case "gemma3": return "Gemma 3 images"
        case "gemma3_text": return "Gemma 3"
        case "gemma4_text": return "Gemma 4"
        case "olmo3": return "OLMo 3"
        case "phi3": return "Phi-3"
        case "granite": return "Granite"
        case "smollm3": return "SmolLM3"
        case "lfm2": return "LFM2"
        case "llamba": return "LLaMBA"
        case "modernbert": return "ModernBERT"
        default: return nil
        }
    }

    func hasAppMode(_ mode: ModelSupportMode) -> Bool { modes[mode]?.status == .conditional }

    init?(_ value: [String: Any]) {
        guard let id = SupportMetadata.string(value["family_id"], maximum: 128),
              let name = SupportMetadata.string(value["name"], maximum: 256),
              let aliases = SupportMetadata.strings(value["architecture_aliases"]),
              let classes = SupportMetadata.strings(value["config_classes"]),
              let kind = SupportMetadata.string(value["model_kind"], maximum: 128),
              let conversion = value["conversion"] as? [String: Any], conversion["status"] as? String == "implemented",
              let containers = SupportMetadata.strings(conversion["containers"]),
              let formats = SupportMetadata.strings(conversion["source_formats"]),
              let dtypes = SupportMetadata.strings(conversion["output_dtypes"]),
              let rawModes = value["modes"] as? [String: [String: Any]],
              Set(rawModes.keys) == Set(ModelSupportMode.allCases.map(\.rawValue)) else { return nil }
        var modes: [ModelSupportMode: ModelFamilyMode] = [:]
        for mode in ModelSupportMode.allCases {
            guard let raw = rawModes[mode.rawValue],
                  let status = (raw["status"] as? String).flatMap(ModelModeSupport.init(rawValue:)),
                  let message = SupportMetadata.string(raw["message"]),
                  let caveats = SupportMetadata.strings(raw["caveats"]) else { return nil }
            modes[mode] = ModelFamilyMode(status: status, message: message, caveats: caveats)
        }
        self.id = id; self.name = name; architectureAliases = aliases; configClasses = classes; modelKind = kind
        self.containers = containers; sourceFormats = formats; outputDtypes = dtypes; self.modes = modes
    }
}

struct ModelFamilyRegistry {
    let families: [ModelFamily]

    init?(_ value: [String: Any]) {
        guard SupportMetadata.schemaOne(value),
              let modes = value["modes"] as? [String], Set(modes) == Set(ModelSupportMode.allCases.map(\.rawValue)),
              modes.count == ModelSupportMode.allCases.count,
              let raw = value["families"] as? [[String: Any]], raw.count <= 128 else { return nil }
        let families = raw.compactMap(ModelFamily.init)
        guard families.count == raw.count, Set(families.map(\.id)).count == families.count else { return nil }
        self.families = families
    }
}

struct CatalogModelGroup: Equatable {
    let id: String
    let name: String
    let publisher: String

    init?(_ value: Any?) {
        guard let raw = value as? [String: Any],
              let id = SupportMetadata.string(raw["id"], maximum: 32), id.utf8.count == 32,
              id.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }),
              let name = SupportMetadata.string(raw["name"], maximum: 256),
              let publisher = SupportMetadata.string(raw["publisher"], maximum: 96),
              !publisher.contains("/"),
              [name, publisher].allSatisfy({ text in text.unicodeScalars.allSatisfy({ $0.value >= 32 && $0.value != 127 }) }) else { return nil }
        self.id = id; self.name = name; self.publisher = publisher
    }
}

/// A published score for the model a catalogue row is, or is a quantized export of.
/// It orders the catalogue; the row itself was not benchmarked.
struct CatalogReferenceScore: Equatable {
    enum Relationship: String {
        case benchmarkedModel = "benchmarked_model", reviewedExport = "reviewed_export"
        case declaredQuantization = "declared_quantization", namedQuantization = "named_quantization"
    }
    let modelID: String
    let relationship: Relationship
    let general: Double?
    let coding: Double?
    let sourceURL: URL
    let captured: String

    init?(_ value: Any?) {
        func score(_ value: Any?) -> Double?? {
            guard let value, !(value is NSNull) else { return .some(nil) }
            guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue.isFinite, abs(number.doubleValue) <= 1000 else { return nil }
            return .some(number.doubleValue)
        }
        guard let raw = value as? [String: Any],
              Set(raw.keys) == ["model_id", "relationship", "general", "coding", "source_url", "captured"],
              let modelID = SupportMetadata.string(raw["model_id"], maximum: 256), modelID.split(separator: "/").count == 2,
              let relationship = (raw["relationship"] as? String).flatMap(Relationship.init(rawValue:)),
              let general = score(raw["general"]), let coding = score(raw["coding"]), general != nil || coding != nil,
              let source = SupportMetadata.string(raw["source_url"], maximum: 256),
              source == "https://llmbench.site/summary/", let sourceURL = URL(string: source),
              let captured = SupportMetadata.string(raw["captured"], maximum: 10), captured.utf8.count == 10,
              general == nil, coding != nil else { return nil }
        self.modelID = modelID; self.relationship = relationship; self.general = general; self.coding = coding
        self.sourceURL = sourceURL; self.captured = captured
    }

    /// The model-level coding summary score a sort order ranks by and shows.
    func score(for sort: ModelBrowserSort) -> (value: Double, task: String)? {
        switch sort {
        case .ratingGeneral: return nil
        case .ratingCoding: return coding.map { ($0, "coding score") }
        default: return coding.map { ($0, "coding score") }
        }
    }
}

enum ModelBrowserSort: String, CaseIterable {
    case ratingGeneral, ratingCoding, nameAscending, nameDescending, sizeAscending, sizeDescending

    var isRating: Bool { self == .ratingGeneral || self == .ratingCoding }

    var title: String {
        switch self {
        case .ratingGeneral: return "Top rated (legacy general)"
        case .ratingCoding: return "Coding score"
        case .nameAscending: return "Name (A–Z)"
        case .nameDescending: return "Name (Z–A)"
        case .sizeAscending: return "Size (smallest first)"
        case .sizeDescending: return "Size (largest first)"
        }
    }

    func precedes(_ firstName: String, id firstID: String, size firstSize: Double?,
                  _ secondName: String, id secondID: String, size secondSize: Double?) -> Bool {
        if self == .sizeAscending || self == .sizeDescending {
            if firstSize != secondSize {
                guard let first = firstSize else { return false }
                guard let second = secondSize else { return true }
                return self == .sizeAscending ? first < second : first > second
            }
        }
        let comparison = firstName.localizedStandardCompare(secondName)
        if comparison != .orderedSame {
            return self == .nameDescending ? comparison == .orderedDescending : comparison == .orderedAscending
        }
        return firstID < secondID
    }
}

enum ModelBrowserScope: String, CaseIterable {
    case saved, families, catalog
    var preferenceKey: String { "modelBrowser.sort." + rawValue }
    var defaultSort: ModelBrowserSort { self == .catalog ? .ratingCoding : .nameAscending }
    var sorts: [ModelBrowserSort] {
        switch self {
        case .families: return [.nameAscending, .nameDescending]
        case .saved: return [.nameAscending, .nameDescending, .sizeAscending, .sizeDescending]
        case .catalog: return [.ratingCoding, .nameAscending, .nameDescending, .sizeAscending, .sizeDescending]
        }
    }
}

enum ModelBrowserPreferences {
    static func load(_ scope: ModelBrowserScope, defaults: UserDefaults = .standard) -> ModelBrowserSort {
        guard let raw = defaults.string(forKey: scope.preferenceKey), let sort = ModelBrowserSort(rawValue: raw),
              scope.sorts.contains(sort) else { return scope.defaultSort }
        return sort
    }

    static func save(_ sort: ModelBrowserSort, for scope: ModelBrowserScope, defaults: UserDefaults = .standard) {
        guard scope.sorts.contains(sort) else { return }
        defaults.set(sort.rawValue, forKey: scope.preferenceKey)
    }

    static let hideUnsupportedKey = "modelBrowser.catalog.hideUnsupported"

    /// Family detail hides rows Stark cannot download unless the user chose to see them.
    static func hidesUnsupported(defaults: UserDefaults = .standard) -> Bool {
        guard let stored = defaults.object(forKey: hideUnsupportedKey) as? NSNumber,
              CFGetTypeID(stored) == CFBooleanGetTypeID() else { return true }
        return stored.boolValue
    }

    static func saveHidesUnsupported(_ hides: Bool, defaults: UserDefaults = .standard) {
        defaults.set(hides, forKey: hideUnsupportedKey)
    }
}

enum ModelBrowserSearch {
    private static func normalized(_ value: String) -> String {
        value.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: .current)
            .unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }.map(String.init).joined()
    }

    static func matches(_ query: String, fields: [String]) -> Bool {
        let query = query.replacingOccurrences(of: "(?i)\\b([48])[-_ ]*bits?\\b", with: "$1bit", options: .regularExpression)
        let terms = query.split(whereSeparator: \.isWhitespace).map { normalized(String($0)) }.filter { !$0.isEmpty }
        guard !terms.isEmpty else { return true }
        if terms.contains("qwen3"), !fields.contains(where: {
            $0.range(
                of: #"(?i)(?<![a-z0-9])qwen[-_. ]*3(?![0-9]|\.[0-9]|_[0-9])"#,
                options: .regularExpression
            ) != nil
        }) {
            return false
        }
        let text = fields.map(normalized).joined(separator: " ")
        return terms.allSatisfy { text.contains($0) }
    }
}

struct FamilyModelCatalog {
    enum Status: String { case ready, offline, error }
    struct Item: Identifiable {
        let id: String
        let repo: String
        let revision: String
        let downloadRevision: String?
        let name: String
        let sizeLabel: String?
        let parameterCount: Int64?
        let weightBytes: Int64?
        let quantization: String
        let quantizationName: String?
        let artifactModes: [ModelArtifactMode]
        let defaultArtifactMode: ModelArtifactMode
        let downloadable: Bool
        let unavailableReason: String?
        let installedIDs: [String]
        let modelGroup: CatalogModelGroup?
        let referenceScore: CatalogReferenceScore?
        /// The repository an export Stark cannot import says it was made from.
        let originalRepo: String?
        let familyID: String?

        init?(_ raw: [String: Any]) {
            guard let id = SupportMetadata.string(raw["id"], maximum: 512),
                  let repo = SupportMetadata.string(raw["repo"], maximum: 256),
                  let revision = SupportMetadata.revision(raw["revision"]),
                  let name = SupportMetadata.string(raw["name"], maximum: 256),
                  let quantization = SupportMetadata.string(raw["quantization"], maximum: SupportMetadata.quantizationLabelMaxBytes),
                  let modes = raw["artifact_modes"] as? [String], !modes.isEmpty, modes.count <= 2,
                  Set(modes).count == modes.count,
                  let defaultMode = (raw["default_artifact_mode"] as? String).flatMap(ModelArtifactMode.init(rawValue:)),
                  modes.contains(defaultMode.rawValue),
                  let downloadable = SupportMetadata.boolean(raw["downloadable"]),
                  let installedIDs = SupportMetadata.strings(raw["installed_ids"], maximumCount: 128),
                  installedIDs.allSatisfy({ $0.utf8.count <= 128 }), Set(installedIDs).count == installedIDs.count else { return nil }
            let artifactModes = modes.compactMap(ModelArtifactMode.init(rawValue:))
            guard artifactModes.count == modes.count else { return nil }
            let unavailableReason = SupportMetadata.string(raw["unavailable_reason"], maximum: 240)
            guard downloadable ? raw["unavailable_reason"] == nil : unavailableReason != nil else { return nil }
            if let value = raw["download_revision"] {
                guard downloadable, let parsed = SupportMetadata.revision(value) else { return nil }
                downloadRevision = parsed
            } else {
                downloadRevision = nil
            }
            if let size = raw["size_label"], !(size is NSNull), SupportMetadata.string(size, maximum: 64) == nil { return nil }
            for key in ["parameter_count", "weight_bytes"] {
                if let value = raw[key], !(value is NSNull), SupportMetadata.integer(value) == nil { return nil }
            }
            self.id = id; self.repo = repo; self.revision = revision; self.name = name
            sizeLabel = raw["size_label"] as? String; parameterCount = SupportMetadata.integer(raw["parameter_count"])
            weightBytes = SupportMetadata.integer(raw["weight_bytes"]); self.quantization = quantization
            quantizationName = SupportMetadata.string(raw["quantization_name"], maximum: SupportMetadata.quantizationLabelMaxBytes)
                .flatMap { name in name.unicodeScalars.allSatisfy { $0.value >= 32 && $0.value != 127 } ? name : nil }
            self.artifactModes = artifactModes; defaultArtifactMode = defaultMode
            self.downloadable = downloadable; self.installedIDs = installedIDs
            self.unavailableReason = unavailableReason
            modelGroup = CatalogModelGroup(raw["model_group"])
            if let reference = raw["reference_score"], !(reference is NSNull) {
                guard let parsed = CatalogReferenceScore(reference) else { return nil }
                referenceScore = parsed
            } else { referenceScore = nil }
            if let original = raw["original_repo"], !(original is NSNull) {
                // Only a row that cannot be downloaded may point at another repository.
                guard !downloadable, let parsed = SupportMetadata.string(original, maximum: 193),
                      parsed.range(of: "^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$",
                                   options: .regularExpression) != nil,
                      parsed.lowercased() != repo.lowercased() else { return nil }
                originalRepo = parsed
            } else { originalRepo = nil }
            if let value = raw["family_id"], !(value is NSNull) {
                guard let parsed = SupportMetadata.string(value, maximum: 128) else { return nil }
                familyID = parsed
            } else { familyID = nil }
        }

        /// The pinned Hy4 GGUF streams weights, so its file size is not a comparable memory estimate.
        var hasComparableMemoryEstimate: Bool {
            !(repo == "AngelSlim/Hy4-flash-GGUF" &&
              revision == "c50d4dd30be42f2b91138e5731de0e2f32ad56b2" && quantization == "Q3_K")
        }

        /// Whether the weights alone fit the guide's memory budget: 85% of physical
        /// memory with 2 GiB held back. Context and working state need more, so
        /// this only rules out models that are clearly too large.
        func fits(physicalMemory: UInt64?) -> Bool {
            guard let bytes = weightBytes, let memory = physicalMemory else { return true }
            return UInt64(bytes) + 2 * 1024 * 1024 * 1024 <= memory / 100 * 85
        }

        var installationMode: ModelArtifactMode {
            if artifactModes.contains(.decision) { return .decision }
            return artifactModes.contains(.visionLanguage) ? .visionLanguage : .text
        }

        var detailLabels: [String] {
            [sizeLabel, quantization, weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) }]
                .compactMap { $0 }
        }

        var quantizationLabel: String { quantizationName ?? quantization }

        var numericSize: Double? {
            if let label = sizeLabel?.uppercased(), !label.isEmpty {
                let scale: [Character: Double] = ["K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12]
                let multiplier = label.last.flatMap { scale[$0] }
                let value = multiplier == nil ? Double(label) : Double(label.dropLast())
                if let value = value, value.isFinite, value > 0 {
                    let amount = value * (multiplier ?? 1)
                    if amount.isFinite { return amount }
                }
            }
            return parameterCount.flatMap { $0 > 0 ? Double($0) : nil }
        }
    }
    let familyID: String
    let status: Status
    let message: String
    let items: [Item]
    let hasMore: Bool
    let offset: Int64
    let nextOffset: Int64?

    init?(_ raw: [String: Any]) {
        guard SupportMetadata.schemaOne(raw),
              let familyID = SupportMetadata.string(raw["family_id"], maximum: 128),
              let status = (raw["status"] as? String).flatMap(Status.init(rawValue:)),
              let message = raw["message"] as? String, message.isEmpty || SupportMetadata.string(message) != nil,
              let rawItems = raw["items"] as? [[String: Any]],
              rawItems.count <= (familyID == EngineController.universalSearchFamilyID ? 38 : 30),
              let hasMore = SupportMetadata.boolean(raw["has_more"]) else { return nil }
        let items = rawItems.compactMap(Item.init)
        guard items.count == rawItems.count, Set(items.map(\.id)).count == items.count else { return nil }
        let offset = raw["offset"].flatMap(SupportMetadata.integer) ?? 0
        if let value = raw["offset"], SupportMetadata.integer(value) == nil { return nil }
        let nextOffset = raw["next_offset"].flatMap(SupportMetadata.integer)
        if let value = raw["next_offset"], !(value is NSNull), nextOffset == nil { return nil }
        if let nextOffset, (!hasMore || status != .ready || nextOffset <= offset) { return nil }
        if raw["next_offset"] != nil, hasMore != (nextOffset != nil) { return nil }
        self.familyID = familyID; self.status = status; self.message = message; self.hasMore = hasMore
        self.items = items; self.offset = offset; self.nextOffset = nextOffset
    }

    /// Merges a page into the rows already shown. A partial page carries rows
    /// checked so far, so it keeps the continuation position already known.
    init(page: Self, previous: Self?, partial: Bool = false) {
        let paging = partial ? (previous ?? page) : page
        familyID = page.familyID; status = page.status; message = page.message
        hasMore = paging.hasMore; offset = paging.offset; nextOffset = paging.nextOffset
        var combined = previous?.items ?? []
        var positions = Dictionary(uniqueKeysWithValues: combined.enumerated().map { ($0.element.id, $0.offset) })
        for item in page.items {
            if let index = positions[item.id] { combined[index] = item }
            else { positions[item.id] = combined.count; combined.append(item) }
        }
        items = combined
    }
}

enum CatalogQuantizationFilter: Hashable {
    case all
    case quantization(String)

    var title: String {
        switch self { case .all: return "All models"; case .quantization(let value): return value }
    }

    static func tabs(for items: [FamilyModelCatalog.Item]) -> [Self] {
        [.all] + Set(items.map(\.quantization)).sorted {
            let order = $0.localizedStandardCompare($1)
            return order == .orderedSame ? $0 < $1 : order == .orderedAscending
        }.map(Self.quantization)
    }

    func resolved(for items: [FamilyModelCatalog.Item]) -> Self {
        Self.tabs(for: items).contains(self) ? self : .all
    }

    func matches(_ item: FamilyModelCatalog.Item) -> Bool {
        switch self { case .all: return true; case .quantization(let value): return item.quantization == value }
    }

    func title(in items: [FamilyModelCatalog.Item]) -> String {
        guard case .quantization(let value) = self else { return title }
        // Different publishers can supply the same format. Keep their names on the individual rows.
        let labels = Set(items.filter { matches($0) }.map(\.quantizationLabel))
        if labels.count == 1, let label = labels.first { return label }
        return value
    }
}

struct CatalogBrowserInventory {
    struct Group: Identifiable {
        let id: String
        let name: String
        let publisher: String
        let items: [FamilyModelCatalog.Item]
        /// Exports of the shown rows that Stark cannot import, folded under them.
        var exports: [FamilyModelCatalog.Item] = []
        /// The search matched one of `exports` and none of the group's own rows.
        var foundByExport = false

        func size(for sort: ModelBrowserSort) -> Double? {
            let values = items.compactMap(\.numericSize)
            return sort == .sizeDescending ? values.max() : values.min()
        }
    }
    let groups: [Group]

    /// Exports that restate a listed, downloadable model in a format Stark cannot
    /// import, keyed by that model's lowercased repository. The link is the export
    /// publisher's own declaration, so it only moves a row that could never be
    /// downloaded under one that can; it never changes what a download fetches.
    static func foldedExports(_ items: [FamilyModelCatalog.Item]) -> [String: [FamilyModelCatalog.Item]] {
        let downloadable = Set(items.filter(\.downloadable).map { $0.repo.lowercased() })
        var folded: [String: [FamilyModelCatalog.Item]] = [:]
        for item in items where !item.downloadable {
            guard let original = item.originalRepo?.lowercased(), downloadable.contains(original) else { continue }
            folded[original, default: []].append(item)
        }
        return folded
    }

    static let maximumNamedExports = 6

    /// One sentence naming a model's folded exports, each linked to its repository.
    static func exportSummary(_ exports: [FamilyModelCatalog.Item]) -> AttributedString {
        let named = Array(exports.prefix(maximumNamedExports)), more = exports.count - named.count
        var text = AttributedString("Also published as ")
        for (index, export) in named.enumerated() {
            if index > 0 { text += AttributedString(index == named.count - 1 && more == 0 ? " and " : ", ") }
            var link = AttributedString(export.quantization + " by " + export.repo.components(separatedBy: "/")[0])
            link.link = URL(string: "https://huggingface.co/" + export.repo)
            text += link
        }
        if more > 0 { text += AttributedString(" and \(more) more") }
        text += AttributedString(exports.count == 1
            ? ". Stark cannot import that format, so this original is listed instead."
            : ". Stark cannot import those formats, so this original is listed instead.")
        return text
    }

    /// The rows family detail lists. A folded export is shown under its original and
    /// never as a row. Any other row that cannot be downloaded, whether for an
    /// unsupported format or another stated reason, is left out when hiding.
    static func listed(_ items: [FamilyModelCatalog.Item], hidingUnsupported: Bool) -> [FamilyModelCatalog.Item] {
        let folded = Set(foldedExports(items).values.joined().map(\.id))
        return items.filter { !folded.contains($0.id) && (!hidingUnsupported || $0.downloadable) }
    }

    /// Top-rated order: rows that can be downloaded and fit this Mac first, then the
    /// higher score, with unscored rows last and the smaller download breaking ties.
    static func ratingPrecedes(_ first: FamilyModelCatalog.Item, _ second: FamilyModelCatalog.Item,
                               sort: ModelBrowserSort, physicalMemory: UInt64?) -> Bool? {
        if first.downloadable != second.downloadable { return first.downloadable }
        let fits = (first.fits(physicalMemory: physicalMemory), second.fits(physicalMemory: physicalMemory))
        if fits.0 != fits.1 { return fits.0 }
        let scores = (first.referenceScore?.score(for: sort)?.value, second.referenceScore?.score(for: sort)?.value)
        if scores.0 != scores.1 {
            guard let firstScore = scores.0 else { return false }
            guard let secondScore = scores.1 else { return true }
            return firstScore > secondScore
        }
        if first.weightBytes != second.weightBytes {
            guard let firstBytes = first.weightBytes else { return false }
            guard let secondBytes = second.weightBytes else { return true }
            return firstBytes < secondBytes
        }
        return nil
    }

    init(items: [FamilyModelCatalog.Item], query: String = "", sort: ModelBrowserSort = .sizeAscending,
         quantization: CatalogQuantizationFilter = .all, physicalMemory: UInt64? = nil,
         exports: [String: [FamilyModelCatalog.Item]] = [:]) {
        let quantization = quantization.resolved(for: items)
        func makeGroup(id: String, name: String, publisher: String, items: [FamilyModelCatalog.Item]) -> Group? {
            var visible = items.filter {
                quantization.matches($0) && ModelBrowserSearch.matches(query, fields: [name, publisher, $0.name, $0.repo, $0.revision,
                                                           $0.sizeLabel ?? "", $0.quantization, $0.quantizationLabel] + $0.artifactModes.map(\.title))
            }
            var foundByExport = false
            if visible.isEmpty, !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                // A search for an export Stark cannot import lands on the model it was made from.
                let matched = Set(items.filter { quantization.matches($0) && $0.downloadable }.compactMap { item in
                    (exports[item.repo.lowercased()] ?? []).contains {
                        ModelBrowserSearch.matches(query, fields: [$0.name, $0.repo, $0.quantization])
                    } ? item.id : nil
                })
                visible = items.filter { matched.contains($0.id) }
                foundByExport = !visible.isEmpty
            }
            let shownRepos = Set(visible.map { $0.repo.lowercased() })
            let folded = shownRepos.flatMap { exports[$0] ?? [] }.sorted {
                let order = $0.quantization.localizedStandardCompare($1.quantization)
                return order == .orderedSame ? $0.repo < $1.repo : order == .orderedAscending
            }
            visible.sort { first, second in
                if sort.isRating, let rated = Self.ratingPrecedes(first, second, sort: sort, physicalMemory: physicalMemory) {
                    return rated
                }
                let rowSort: ModelBrowserSort = sort == .sizeDescending ? .sizeDescending : .sizeAscending
                if first.numericSize != second.numericSize {
                    return rowSort.precedes(first.name, id: first.id, size: first.numericSize,
                                            second.name, id: second.id, size: second.numericSize)
                }
                let quantization = first.quantization.localizedStandardCompare(second.quantization)
                if quantization != .orderedSame { return quantization == .orderedAscending }
                return ModelBrowserSort.nameAscending.precedes(first.repo, id: first.id, size: nil,
                                                               second.repo, id: second.id, size: nil)
            }
            return visible.isEmpty ? nil : Group(id: id, name: name, publisher: publisher, items: visible,
                                                 exports: folded, foundByExport: foundByExport)
        }
        let candidates = Dictionary(grouping: items) { $0.modelGroup.map { "group:" + $0.id } ?? "repo:" + $0.repo }
        groups = candidates.flatMap { id, entries -> [Group] in
            let first = entries[0]
            let name = first.modelGroup?.name ?? first.name
            let publisher = first.modelGroup?.publisher ?? first.repo.components(separatedBy: "/")[0]
            if !entries.allSatisfy({ $0.modelGroup == first.modelGroup && ($0.modelGroup != nil || $0.name == first.name) }) {
                return entries.compactMap { item in
                    makeGroup(id: "item:" + item.id, name: item.name, publisher: item.repo.components(separatedBy: "/")[0], items: [item])
                }
            }
            return makeGroup(id: id, name: name, publisher: publisher, items: entries).map { [$0] } ?? []
        }.sorted { first, second in
            // A group ranks by its best row, which sorts first within it.
            if sort.isRating, let best = first.items.first, let other = second.items.first,
               let rated = Self.ratingPrecedes(best, other, sort: sort, physicalMemory: physicalMemory) {
                return rated
            }
            return sort.precedes(first.name, id: first.id, size: first.size(for: sort),
                                 second.name, id: second.id, size: second.size(for: sort))
        }
    }
}

struct CatalogModelInstallation {
    let requestID: String
    let catalogRequestID: String
    let entryID: String
    let name: String
    let artifactMode: ModelArtifactMode
    let progressKey: String
}

struct ModelRemovalConfirmation: Identifiable {
    let id: String
    let action: InstalledModelRemoval.Action
    let message: String

    init?(model: InstalledModel, details: [String], isRunning: Bool) {
        guard let removal = model.removal, removal.action != .unavailable else { return nil }
        id = model.id; action = removal.action
        var parts = ["“" + model.name + "”"]
        if !details.isEmpty { parts.append(details.joined(separator: " · ")) }
        parts.append(removal.message)
        if isRunning { parts.append("This model is running and will be stopped.") }
        message = parts.joined(separator: "\n\n")
    }
}

// Frozen shared-benchmark calculation; provenance and limitations:
// docs/benchmarks/2026-11-14-catalog-coding-ranking.md
struct TopModelRanking: Identifiable {
    struct SearchChoice: Identifiable {
        let title: String
        let query: String
        var id: String { query }
    }

    let id: String
    let name: String
    let index: Double
    let modelCount: Int
    let benchmarkCount: Int
    let searchChoices: [SearchChoice]

    init(id: String, name: String, index: Double, modelCount: Int, benchmarkCount: Int,
         searchChoices: [SearchChoice]? = nil) {
        self.id = id
        self.name = name
        self.index = index
        self.modelCount = modelCount
        self.benchmarkCount = benchmarkCount
        self.searchChoices = searchChoices ?? [
            SearchChoice(title: Self.searchableName(name), query: Self.searchableName(name))
        ]
    }

    private static func searchableName(_ name: String) -> String {
        name.replacingOccurrences(of: " dense", with: "", options: .caseInsensitive)
            .replacingOccurrences(of: " text", with: "", options: .caseInsensitive)
    }

    static let entries: [Self] = [
        .init(id: "qwen4_exp", name: "Qwen3.8 Flash Next", index: 100.0, modelCount: 1, benchmarkCount: 5),
        .init(id: "glm5_next", name: "GLM-5.3 Flash", index: 97.3, modelCount: 1, benchmarkCount: 8),
        .init(id: "qwen3_5", name: "Qwen3.5 / 3.8 dense", index: 61.1, modelCount: 6, benchmarkCount: 18,
              searchChoices: [
                  .init(title: "Qwen3.5 dense", query: "Qwen3.5"),
                  .init(title: "Qwen3.6 dense", query: "Qwen3.6-27B"),
                  .init(title: "Qwen3.8 dense", query: "Qwen3.8-27B"),
              ]),
        .init(id: "qwen3", name: "Qwen3 dense", index: 48.3, modelCount: 3, benchmarkCount: 6),
        .init(id: "qwen2", name: "Qwen2 dense", index: 41.0, modelCount: 6, benchmarkCount: 17),
        .init(id: "phi3", name: "Phi-3 dense", index: 34.9, modelCount: 1, benchmarkCount: 4),
        .init(id: "gemma3_text", name: "Gemma 3 text", index: 25.2, modelCount: 3, benchmarkCount: 9),
        .init(id: "mistral", name: "Mistral dense", index: 18.3, modelCount: 3, benchmarkCount: 5),
        .init(id: "llama", name: "Llama dense", index: 13.3, modelCount: 3, benchmarkCount: 13),
        .init(id: "gemma2", name: "Gemma 2 dense", index: 1.3, modelCount: 1, benchmarkCount: 3),
    ]

    var rank: Int { (Self.entries.firstIndex(where: { $0.id == id }) ?? 0) + 1 }

    static func matching(_ query: String) -> [Self] {
        entries.filter { ModelBrowserSearch.matches(query, fields: [$0.name, $0.id]) }
    }
}

enum ModelsSheetTab: String, CaseIterable {
    case installed, topModels, download, installModel
    static let initial = Self.installed

    func title(modelCount: Int) -> String {
        switch self {
        case .installed: return "Installed (\(modelCount))"
        case .topModels: return "Top Models"
        case .download: return "Model Catalog"
        case .installModel: return "Add from Source"
        }
    }

    var emptyTitle: String {
        switch self {
        case .installed: return "No models yet"
        case .topModels: return "No ranked families"
        case .download: return "No families available"
        case .installModel: return "Install a model"
        }
    }
    var emptyMessage: String {
        switch self {
        case .installed: return "Install a model to add it here."
        case .topModels: return "Ranked model families will appear here."
        case .download: return "No model families are available in this version of Stark."
        case .installModel: return "Choose a repository or local folder."
        }
    }
}

final class ModelManagementState: ObservableObject {
    @Published var tab = ModelsSheetTab.initial
    @Published var installKind = "huggingface"
    @Published var installSource = ""
    @Published var visionConversion = false
}

struct ModelsInventory {
    static func readableName(_ savedName: String, display: InstalledModelDisplay?) -> String {
        if let display, display.familyID == "qwen4_moe", display.repositoryURL != nil {
            return display.groupName
        }
        let generatedSuffix = "-[0-9a-f]{8,40}$"
        let generated = savedName.range(of: generatedSuffix, options: .regularExpression) != nil
        let savedBase = savedName.replacingOccurrences(of: generatedSuffix, with: "", options: .regularExpression)
        func sourceKey(_ name: String) -> String {
            name.replacingOccurrences(of: "(?i)-MLX(?:-Serve)?(?=-|$)", with: "", options: .regularExpression)
                .lowercased().filter { $0.isLetter || $0.isNumber }
        }
        var title = savedName
        if let display, display.repositoryURL != nil, sourceKey(savedBase) == sourceKey(display.groupName) {
            title = display.groupName
        } else if generated, savedBase.range(of: "^qwen38-flash-next-(?:mixed-4-8bit|lily-q4-xl)$",
                                            options: .regularExpression) != nil {
            // Legacy native installs used these preparation names plus a revision.
            title = savedBase
        }
        // Packaging and precision already have their own metadata columns.
        if display?.quantization != nil {
            title = title.replacingOccurrences(
                of: "(?i)-(?:MLX(?:-Serve)?-)?(?:mixed-[48][_-][48]bit|lily-q4-xl|[48]-?bit|bf16|fp16|gguf)$",
                with: "", options: .regularExpression)
        }
        title = title.replacingOccurrences(of: "(?i)-MLX(?:-Serve)?(?=-|$)", with: "", options: .regularExpression)
        title = title.replacingOccurrences(of: "(?i)^qwen38(?=-|$)", with: "Qwen3.8", options: .regularExpression)
        title = title.replacingOccurrences(of: "(?i)^qwen(?=[0-9])", with: "Qwen", options: .regularExpression)
        title = title.replacingOccurrences(of: "(?i)^glm(?=-|[0-9])", with: "GLM", options: .regularExpression)
        let words = title.replacingOccurrences(of: "_", with: "-").split(separator: "-")
        let readable = words.map { word in
            if word.range(of: "^(?:[0-9]+(?:\\.[0-9]+)?[bB]|[qQ][0-9]+)$", options: .regularExpression) != nil {
                return word.uppercased()
            }
            return word.prefix(1).uppercased() + word.dropFirst()
        }.joined(separator: " ")
        return readable.isEmpty ? savedName : readable.replacingOccurrences(
            of: "(?i)Mixed 4 8bit$", with: "(Mixed 4/8-bit)", options: .regularExpression)
    }

    struct Model: Identifiable {
        let id: String
        let name: String
        let displayName: String
        let isRunning: Bool
        let isAvailable: Bool
        let quantization: String?
        let quantizationName: String?
        let variantLabel: String?
        let weightBytes: Int64?
        let sourceRevision: String?
        let removal: InstalledModelRemoval?
        let artifactMode: ModelArtifactMode?
        let sourceName: String
        let repositoryURL: URL?
        let toolSupport: ModelToolSupport

        var detailLabels: [String] {
            [quantizationName, quantization,
             weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) },
             artifactMode == .text ? nil : artifactMode?.title,
             artifactMode == .decision ? nil : toolSupport.title,
             sourceRevision.map { "Version " + $0.prefix(7) }].compactMap { $0 }
        }
    }
    struct Group: Identifiable {
        let id: String
        let name: String
        let family: String?
        let models: [Model]

        var totalBytes: Double? {
            guard models.allSatisfy({ $0.weightBytes != nil }) else { return nil }
            return models.reduce(0) { $0 + Double($1.weightBytes!) }
        }
    }
    struct Family: Identifiable {
        let id: String
        let name: String
    }
    let models: [Model]
    let groups: [Group]
    let runningGroup: Group?
    let otherGroups: [Group]
    let families: [Family]?

    init(models: [InstalledModel], loadedID: String, registry: ModelFamilyRegistry?,
         query: String = "", sort: ModelBrowserSort = .nameAscending) {
        func row(_ model: InstalledModel) -> Model {
            Model(id: model.id, name: model.name, displayName: model.displayName,
                  isRunning: !loadedID.isEmpty && model.id == loadedID,
                  isAvailable: model.isAvailable,
                  quantization: model.display?.quantization, quantizationName: model.display?.quantizationName,
                  variantLabel: model.display?.variantLabel,
                  weightBytes: model.display?.weightBytes,
                  sourceRevision: model.display?.sourceRevision, removal: model.removal, artifactMode: model.artifactMode,
                  sourceName: model.display?.groupID ?? model.apiID, repositoryURL: model.display?.repositoryURL,
                  toolSupport: model.display?.toolSupport ?? .unchecked)
        }
        let allModels = models.map(row).sorted { Self.ordered($0.displayName, $1.displayName, $0.id, $1.id) }
        let candidates = Dictionary(grouping: models) { model in model.display.map { "source:" + $0.groupID } ?? "model:" + model.id }
        let allGroups = candidates.flatMap { key, entries -> [Group] in
            let first = entries[0]
            let consistent = entries.allSatisfy { $0.display?.groupName == first.display?.groupName && $0.display?.familyID == first.display?.familyID }
            if !consistent {
                return entries.map { Group(id: "model:" + $0.id, name: $0.name, family: nil, models: [row($0)]) }
            }
            let rows = entries.map(row).sorted(by: Self.variantOrder)
            return [Group(id: key, name: first.display?.groupName ?? first.name,
                          family: first.display?.familyID.flatMap(ModelFamily.displayName(for:)), models: rows)]
        }
        func groupOrder(_ first: Group, _ second: Group) -> Bool {
            let firstName = first.models.count == 1 ? first.models[0].displayName : first.name
            let secondName = second.models.count == 1 ? second.models[0].displayName : second.name
            return sort.precedes(firstName, id: first.id, size: first.totalBytes,
                                 secondName, id: second.id, size: second.totalBytes)
        }
        let hasSearchQuery = !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        groups = allGroups.compactMap { group in
            var visible = group.models.filter { model in
                !hasSearchQuery ||
                ModelBrowserSearch.matches(query, fields: [group.name, group.family ?? "", model.name, model.displayName, model.sourceName,
                                                           model.sourceRevision ?? "", model.artifactMode?.title ?? "",
                                                           model.isRunning ? "Running" : ""] + model.detailLabels)
            }
            if sort == .sizeAscending || sort == .sizeDescending {
                visible.sort { first, second in
                    sort.precedes(first.displayName, id: first.id, size: first.weightBytes.map(Double.init),
                                  second.displayName, id: second.id, size: second.weightBytes.map(Double.init))
                }
            }
            return visible.isEmpty ? nil : Group(id: group.id, name: group.name, family: group.family, models: visible)
        }.sorted(by: groupOrder)
        runningGroup = groups.compactMap { group -> Group? in
            guard let active = group.models.first(where: \.isRunning) else { return nil }
            return Group(id: group.id, name: group.name, family: group.family, models: [active])
        }.first
        otherGroups = groups.compactMap { group -> Group? in
            let remaining = group.models.filter { !$0.isRunning }
            return remaining.isEmpty ? nil : Group(id: group.id, name: group.name, family: group.family, models: remaining)
        }.sorted(by: groupOrder)
        let visibleIDs = Set(groups.flatMap { $0.models.map(\.id) })
        self.models = allModels.filter { visibleIDs.contains($0.id) }
        families = registry?.families.filter { family in ModelSupportMode.allCases.contains(where: family.hasAppMode) }
            .sorted { Self.ordered($0.displayName, $1.displayName, $0.id, $1.id) }
            .map { Family(id: $0.id, name: $0.displayName) }
    }

    private static func ordered(_ first: String, _ second: String, _ firstID: String, _ secondID: String) -> Bool {
        let comparison = first.localizedStandardCompare(second)
        return comparison == .orderedSame ? firstID < secondID : comparison == .orderedAscending
    }

    private static func variantOrder(_ first: Model, _ second: Model) -> Bool {
        if first.quantization != second.quantization {
            guard let firstLabel = first.quantization else { return false }
            guard let secondLabel = second.quantization else { return true }
            let comparison = firstLabel.localizedStandardCompare(secondLabel)
            return comparison == .orderedSame ? firstLabel < secondLabel : comparison == .orderedAscending
        }
        if first.weightBytes != second.weightBytes {
            guard let firstBytes = first.weightBytes else { return false }
            guard let secondBytes = second.weightBytes else { return true }
            return firstBytes < secondBytes
        }
        if first.sourceRevision != second.sourceRevision { return (first.sourceRevision ?? "~") < (second.sourceRevision ?? "~") }
        if first.artifactMode != second.artifactMode {
            guard let firstMode = first.artifactMode else { return false }
            guard let secondMode = second.artifactMode else { return true }
            return firstMode.rawValue < secondMode.rawValue
        }
        return ordered(first.name, second.name, first.id, second.id)
    }
}

struct ModelSupportReport {
    enum Status: String { case conditional, unsupported, inconclusive }
    let status: Status
    let mode: ModelSupportMode
    let message: String
    let reasons: [String]
    let warnings: [String]
    let pendingChecks: [String]
    let modes: [ModelSupportMode: Status]

    init?(_ value: [String: Any]) {
        guard SupportMetadata.schemaOne(value),
              let status = (value["status"] as? String).flatMap(Status.init(rawValue:)),
              let mode = (value["mode"] as? String).flatMap(ModelSupportMode.init(rawValue:)),
              let message = SupportMetadata.string(value["message"]),
              let reasons = SupportMetadata.strings(value["reasons"]),
              let warnings = SupportMetadata.strings(value["warnings"]),
              let checks = SupportMetadata.strings(value["pending_checks"]),
              let modes = SupportMetadata.modes(value["modes"]) else { return nil }
        self.status = status; self.mode = mode; self.message = message; self.reasons = reasons; self.warnings = warnings
        pendingChecks = checks; self.modes = modes
    }

    var details: [String] {
        var seen = Set<String>()
        return (warnings + pendingChecks).map(SupportMetadata.displayCheck).filter { $0 != message && seen.insert($0).inserted }
    }

    var alternativeModes: [ModelSupportMode] {
        ModelSupportMode.allCases.filter { $0 != mode && modes[$0] == .conditional }
    }
}

struct GenerationTimingProgress {
    let sampledTokens: Int
    let outputTokenBudget: Int
    let elapsedSeconds: Double
    let firstTokenSeconds: Double?
    let firstTokenRange: ClosedRange<Double>?
    let remainingRange: ClosedRange<Double>?
    let calibrated: Bool
    // Prompt counts are optional; reuse appears only from workers that retain a prefix.
    let inputTokens: Int?
    let reusedInputTokens: Int?
    let receivedAt: Date

    init?(_ event: [String: Any], receivedAt: Date = Date()) {
        guard let phase = event["phase"] as? String,
              let sampled = Self.count(event["sampled_tokens"]),
              let budget = Self.count(event["output_token_budget"]), budget > 0, sampled <= budget,
              phase == (sampled == 0 ? "prefill" : "decode"),
              let elapsed = Self.seconds(event["elapsed_seconds"]),
              let calibration = event["calibrated"] as? NSNumber,
              CFGetTypeID(calibration) == CFBooleanGetTypeID() else { return nil }
        for key in ["ttft_seconds", "ttft_lower_seconds", "ttft_upper_seconds",
                    "remaining_lower_seconds", "remaining_upper_seconds"] {
            guard event[key] == nil || event[key] is NSNull || Self.seconds(event[key]) != nil else { return nil }
        }
        let first = Self.seconds(event["ttft_seconds"])
        let input = Self.count(event["input_tokens"]), reused = Self.count(event["reused_input_tokens"])
        guard (sampled == 0 && first == nil) || (sampled > 0 && first != nil && first! <= elapsed),
              event["input_tokens"] == nil || input != nil,
              event["reused_input_tokens"] == nil || (reused != nil && input != nil && reused! < input!),
              Self.validRange(event["ttft_lower_seconds"], event["ttft_upper_seconds"]),
              Self.validRange(event["remaining_lower_seconds"], event["remaining_upper_seconds"]) else { return nil }
        sampledTokens = sampled; outputTokenBudget = budget; elapsedSeconds = elapsed
        firstTokenSeconds = first
        firstTokenRange = Self.range(event["ttft_lower_seconds"], event["ttft_upper_seconds"])
        remainingRange = Self.range(event["remaining_lower_seconds"], event["remaining_upper_seconds"])
        calibrated = calibration.boolValue; inputTokens = input; reusedInputTokens = reused
        self.receivedAt = receivedAt
    }

    var promptDetail: String? { inputTokens.map { Self.promptDetail($0, reused: reusedInputTokens) } }

    // Live rates follow the worker's metrics: input over the time to the first
    // token, output over the tokens sampled after it.
    var inputSpeed: Double? {
        guard let input = inputTokens, let first = firstTokenSeconds, first > 0 else { return nil }
        return Double(input - (reusedInputTokens ?? 0)) / first
    }

    var outputSpeed: Double? {
        guard let first = firstTokenSeconds, sampledTokens > 1, elapsedSeconds > first else { return nil }
        return Double(sampledTokens - 1) / (elapsedSeconds - first)
    }

    func follows(_ previous: Self?) -> Bool {
        guard let previous else { return true }
        return elapsedSeconds >= previous.elapsedSeconds
            && sampledTokens >= previous.sampledTokens
            && outputTokenBudget == previous.outputTokenBudget
            && inputTokens == previous.inputTokens
            && reusedInputTokens == previous.reusedInputTokens
            && (previous.firstTokenSeconds == nil || firstTokenSeconds == previous.firstTokenSeconds)
    }

    // Elapsed time against the middle of a calibrated completion estimate. The
    // bar is omitted while uncalibrated or once elapsed time passes the estimate.
    func time(at now: Date) -> (detail: String, fraction: Double?) {
        let elapsed = elapsedSeconds + age(at: now)
        guard calibrated, let remaining = remainingRange else { return (Self.duration(elapsed), nil) }
        let total = elapsedSeconds + (remaining.lowerBound + remaining.upperBound) / 2
        guard total > 0, elapsed <= total else { return (Self.duration(elapsed), nil) }
        return (Self.duration(elapsed) + " of ~" + Self.duration(total), elapsed / total)
    }

    static func promptDetail(_ input: Int, reused: Int?) -> String {
        guard let reused else { return input.formatted() }
        return input.formatted() + " (" + reused.formatted() + " reused)"
    }

    static func duration(_ seconds: Double) -> String {
        if seconds < 60 { return String(format: seconds < 10 ? "%.1f s" : "%.0f s", seconds) }
        if seconds < 3600 { return String(format: "%.1f min", seconds / 60) }
        return String(format: "%.1f hr", seconds / 3600)
    }

    private func age(at now: Date) -> Double { max(0, now.timeIntervalSince(receivedAt)) }

    static func seconds(_ value: Any?) -> Double? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.doubleValue.isFinite, number.doubleValue >= 0 else { return nil }
        return number.doubleValue
    }

    static func count(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.int64Value >= 0, number.compare(NSNumber(value: number.int64Value)) == .orderedSame,
              let result = Int(exactly: number.int64Value) else { return nil }
        return result
    }

    private static func validRange(_ lower: Any?, _ upper: Any?) -> Bool {
        let lowerMissing = lower == nil || lower is NSNull, upperMissing = upper == nil || upper is NSNull
        return (lowerMissing && upperMissing) || range(lower, upper) != nil
    }

    private static func range(_ lower: Any?, _ upper: Any?) -> ClosedRange<Double>? {
        guard let lower = seconds(lower), let upper = seconds(upper), lower <= upper else { return nil }
        return lower...upper
    }
}

struct GenerationSlotMetrics: Identifiable {
    let slot: Int
    let requestID: String
    var progress: GenerationTimingProgress?
    var id: Int { slot }
}

private struct GenerationDecodeWindow {
    static let seconds: TimeInterval = 5
    private static let bucketSeconds: TimeInterval = 0.25
    private static let windowBuckets = Int(seconds / bucketSeconds)

    private struct Bucket {
        var index = -1
        var tokens = 0.0
    }

    // Keep the completed window and the bucket currently accumulating samples.
    private var buckets = Array(repeating: Bucket(), count: windowBuckets + 1)
    private var hasProgress = false

    mutating func record(_ decodedTokens: Int, at uptime: TimeInterval) {
        hasProgress = true
        guard decodedTokens > 0 else { return }
        let index = Int(uptime / Self.bucketSeconds)
        let position = index % buckets.count
        if buckets[position].index != index { buckets[position] = Bucket(index: index) }
        buckets[position].tokens += Double(decodedTokens)
    }

    func rate(at uptime: TimeInterval) -> Double? {
        guard hasProgress else { return nil }
        let end = Int(uptime / Self.bucketSeconds)
        let start = end - Self.windowBuckets
        let tokens = buckets.reduce(0.0) { total, bucket in
            start <= bucket.index && bucket.index < end ? total + bucket.tokens : total
        }
        return tokens / Self.seconds
    }
}

final class EngineController: ObservableObject {
    static let universalSearchFamilyID = "search"
    @Published var models: [InstalledModel] = []
    @Published var selectedID = UserDefaults.standard.string(forKey: "selectedModel") ?? "" {
        didSet { if selectedID != oldValue { clearDecisionAttachment(); clearDecision() } }
    }
    @Published var loadedID = "" {
        didSet {
            if loadedID != oldValue {
                lastRequestMetrics = nil
                activeGenerationSlots.removeAll()
                generationDecodeWindow = GenerationDecodeWindow()
                supportsMTP = false; mtpEnabled = false
                supportsThinkingBudget = false; defaultThinkingBudgetTokens = nil; options.thinkingBudgetTokens = nil
                pendingOptions = nil; pendingOptionsModelID = nil
            }
        }
    }
    @Published var state = "idle" {
        didSet {
            if ["idle", "error", "stopping"].contains(state) { gpuMemoryBytes = nil }
            if ["idle", "error", "stopping", "loading"].contains(state) { supportsTools = false; toolParser = "" }
            if ["idle", "error", "stopping", "loading"].contains(state) {
                supportsMTP = false; mtpEnabled = false
                supportsThinkingBudget = false; defaultThinkingBudgetTokens = nil
            }
            if ["idle", "error", "stopping", "loading"].contains(state) {
                decisionModel = false; decisionCalibrated = false; lastRequestMetrics = nil
                generationDecodeWindow = GenerationDecodeWindow()
            }
            if ["idle", "error", "stopping", "loading"].contains(state) { pendingOptions = nil; pendingOptionsModelID = nil }
            if state != "generating" {
                playgroundGenerationProgress = nil
                activeGenerationSlots.removeAll()
            }
        }
    }
    @Published var message = "Starting Stark…"
    @Published var errorMessage: String? {
        didSet { installErrorMessage = nil }
    }
    @Published private(set) var installErrorMessage: String?
    @Published var apiBaseURL = ""
    @Published var apiKey = ""
    @Published var apiMessage = "Starting the local API…"
    @Published private(set) var apiCredentialBusy = false
    @Published private(set) var apiPort: Int
    @Published private(set) var supportsTools = false
    @Published private(set) var toolParser = ""
    @Published private(set) var supportsThinkingBudget = false
    @Published private(set) var defaultThinkingBudgetTokens: Int?
    @Published private(set) var supportsMTP = false
    @Published private(set) var mtpEnabled = false
    private var mtpVerificationPolicy = ""
    @Published var apiContextTokens = 0
    @Published var apiMaxNewTokens = 0
    @Published var messages: [ChatMessage] = []
    @Published var draft = ""
    @Published private(set) var draftImage: ImageAttachment?
    @Published private(set) var conversationImage: ImageAttachment?
    @Published private(set) var decisionImage: ImageAttachment?
    @Published private(set) var decisionModel = false
    @Published private(set) var decisionCalibrated = false
    @Published private(set) var supportsImages = false {
        didSet { if !supportsImages { imageLimits = nil } }
    }
    @Published private(set) var imageLimits: ModelImageLimits?
    @Published private(set) var imageVerification = "unverified"
    @Published private(set) var imageProgress = ""
    @Published private(set) var attachmentLoading = false
    @Published private(set) var mode = PlaygroundMode(rawValue: UserDefaults.standard.string(forKey: "playgroundMode") ?? "") ?? .chat
    @Published private(set) var loadedMode: PlaygroundMode?
    @Published var decisionText = ""
    @Published var decisionQuestion = ""
    @Published var decisionAnswers = "Yes, No"
    @Published private(set) var decisionResult: DecisionResult?
    @Published private(set) var lastRequestMetrics: RequestMetrics?
    @Published var finishReason = ""
    @Published private(set) var replyHasNoAnswer = false
    @Published var inputSpeed: Double?
    @Published var outputSpeed: Double?
    @Published private(set) var firstTokenSeconds: Double?
    @Published private(set) var generationSeconds: Double?
    @Published private(set) var reusedInputTokens: Int?
    @Published private var playgroundGenerationProgress: GenerationTimingProgress?
    @Published private(set) var activeGenerationSlots: [GenerationSlotMetrics] = []
    private var generationDecodeWindow = GenerationDecodeWindow()
    @Published private(set) var gpuMemoryBytes: Int64?
    @Published var inputTokens = 0
    @Published var outputTokens = 0
    @Published var downloadProgress = InstallProgress()
    @Published var conversionProgress = InstallProgress()
    @Published private(set) var modelFamilies: ModelFamilyRegistry?
    @Published private(set) var installSupportReport: ModelSupportReport?
    @Published private(set) var installSupportIsPreview = false
    @Published private(set) var installSuccessMessage: String?
    @Published private(set) var catalog: FamilyModelCatalog?
    @Published private(set) var catalogFamilyID: String?
    @Published private(set) var catalogLoading = false
    @Published private(set) var catalogError: String?
    @Published private(set) var catalogInstallation: CatalogModelInstallation?
    @Published private var catalogDownloadProgress: [String: InstallProgress] = [:]
    @Published private(set) var catalogInstallMessage: String?
    @Published private(set) var catalogInstallFailed = false
    @Published private(set) var removingModelID: String?
    @Published private(set) var removalError: String?
    @Published private(set) var beginnerReport: BeginnerModelReport?
    @Published private(set) var beginnerChoicesLoading = false
    @Published private(set) var beginnerChoicesError: String?
    @Published private(set) var beginnerInstallChoice: BeginnerModelReport.Item?
    @Published private(set) var beginnerInstalledResultID: String?
    @Published private(set) var beginnerInstallState = "idle"
    @Published private(set) var beginnerInstallError: String?
    @Published private(set) var beginnerCancelPending = false
    @Published var options = ChatOptions()
    @Published var contextLimit = 0
    @Published var contextCapacityKnown = false
    @Published var outputLimit = 512
    var onInstalled: (() -> Void)?
    var onModelInventory: (() -> Void)?
    private var process: Process?
    private var input: FileHandle?
    private var output: FileHandle?
    private var pending = Data()
    // Older backends omit budget metadata. Current backends supply their
    // memory-derived allowance before accepting content commands.
    private let legacyWorkerWireBytes = 6 * 64 * 1024 * 1024 + 2 * 1024 * 1024
    private var maxWorkerWireBytes = 6 * 64 * 1024 * 1024 + 2 * 1024 * 1024
    private let workerWireLimitLock = NSLock()
    private let reader = DispatchQueue(label: "stark.desktop.reader")
    private var shuttingDown = false
    private var systemNotificationCenter: NotificationCenter?
    private var systemNotificationObservers: [NSObjectProtocol] = []
    private var pendingMessageID: UUID?
    private var pendingOptions: ChatOptions?
    private var pendingOptionsModelID: String?
    private var pendingDecisionAnswers: [String]?
    private var pendingDecisionID: UUID?
    private var attachmentStaging: AttachmentStaging?
    private var attachmentSelection = UUID()
    private var pendingSupportRequestID: String?
    private var activeSourceCheckRequestID: String?
    private enum InstallRetryRequest {
        case source(String, String, String?)
        case catalog(String, String)
    }
    @Published private var installRetryRequest: InstallRetryRequest?
    private var catalogRequestID: String?
    private var pendingCatalogOffset: Int64?
    // Rows shown before the pending page was requested; its own partial rows are not counted.
    private var catalogPageKnownIDs = Set<String>()
    private var loadRemainingCatalog = false
    private var stoppedModel: (id: String, mode: PlaygroundMode)?
    private var activeInstallRequestID: String? {
        didSet { if activeInstallRequestID == nil { activeInstallModelName = nil } }
    }
    private var activeInstallModelName: String?
    private var beginnerRequestID: String?
    private var beginnerInstallRequestID: String?
    private var beginnerInstallRecommendationID: String?
    private var beginnerRunRequestID: String?
    private var beginnerRunBackup: (selectedID: String, mode: PlaygroundMode, state: String, message: String,
                                   tools: Bool, parser: String, gpu: Int64?)?
    private var removalRequestID: String?
    private var removalAction: InstalledModelRemoval.Action?
    private let gpuMemoryBudgetBytes: UInt64?
    private let apiCredentials: APICredentialStore
    private let apiPreferences: APIConnectionPreferences
    private let apiCredentialQueue = DispatchQueue(label: "stark.api.credentials", qos: .userInitiated)
    private var apiCredentialOperation: UUID?
    lazy var piConnection = PiConnectionController()
    lazy var openWorkerConnection = OpenWorkerConnectionController(service: apiCredentials.service) {
        [weak self] value in self?.send(value) ?? false
    }

    lazy var desktopConnections = DesktopConnections(service: apiCredentials.service,
        send: { [weak self] value in self?.send(value) ?? false },
        snapshot: { [weak self] in
            guard let self else { return ["api_base_url": "", "models": []] }
            var served: [[String: Any]] = []
            if let model = self.activeModel, !model.decisionOnly, !self.decisionModel, !self.apiBaseURL.isEmpty {
                served = [["id": model.apiID, "name": model.name,
                           "context_length": self.contextCapacityKnown ? self.apiContextTokens as Any : NSNull(),
                           "context_capacity_known": self.contextCapacityKnown,
                           "max_output_tokens": self.apiMaxNewTokens, "tool_calling": self.supportsTools]]
            }
            return ["api_base_url": self.apiBaseURL, "models": served]
        })

    init(apiCredentials: APICredentialStore = APICredentialStore(), apiDefaults: UserDefaults = .standard,
         gpuMemoryBudgetBytes: UInt64? = MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize) {
        self.apiCredentials = apiCredentials
        // The worker samples allocations on this same system-default Metal device.
        self.gpuMemoryBudgetBytes = gpuMemoryBudgetBytes
        apiPreferences = APIConnectionPreferences(service: apiCredentials.service, defaults: apiDefaults)
        apiPort = apiPreferences.port
    }

    deinit { stopObservingSystemSleep() }

    private func observeSystemSleep(center: NotificationCenter = NSWorkspace.shared.notificationCenter) {
        stopObservingSystemSleep()
        systemNotificationCenter = center
        for (notification, command) in [(NSWorkspace.willSleepNotification, "system_sleep"),
                                        (NSWorkspace.didWakeNotification, "system_wake")] {
            systemNotificationObservers.append(center.addObserver(forName: notification, object: nil, queue: .main) { [weak self] _ in
                guard let self, !self.shuttingDown, self.input != nil else { return }
                self.send(["command": command])
            })
        }
    }

    private func stopObservingSystemSleep() {
        for observer in systemNotificationObservers { systemNotificationCenter?.removeObserver(observer) }
        systemNotificationObservers.removeAll()
        systemNotificationCenter = nil
    }

    var busy: Bool {
        ["loading", "generating", "deciding", "installing", "checking", "stopping", "configuring", "removing"].contains(state) ||
            catalogInstallation != nil || removingModelID != nil
    }
    var canInstallSource: Bool {
        guard !busy else { return false }
        return installSupportReport?.status != .unsupported && installSupportReport?.status != .inconclusive
    }
    var hasPlaygroundGeneration: Bool {
        mode == .chat && loadedMode == .chat && state == "generating" && pendingMessageID != nil
            && activeGenerationSlots.isEmpty
    }
    var chatFinishNotice: String? {
        switch finishReason {
        case "length":
            if replyHasNoAnswer {
                return "The model reached its output budget before answering. Edit your message and try again."
            }
            return options.maxNewTokens > 0
                ? "Reply reached your output limit. Increase it or turn it off in Advanced Options."
                : "Reply reached the available context or execution budget."
        case "context":
            if replyHasNoAnswer {
                return "The model reached the context limit before answering. Shorten your message or start a new chat."
            }
            return "Reply reached the current context limit. Review Advanced Options or start a new chat for more room."
        default:
            return nil
        }
    }
    // Playground generation is exclusive. Connected applications can share the worker.
    var hasAPIGeneration: Bool {
        !activeGenerationSlots.isEmpty
            || (loadedMode == .chat && !loadedID.isEmpty && state == "generating" && pendingMessageID == nil)
    }
    var usesGenerationSlotTable: Bool { activeGenerationSlots.count > 1 }
    func totalDecodeRate(at uptime: TimeInterval) -> Double? { generationDecodeWindow.rate(at: uptime) }
    var generationProgress: GenerationTimingProgress? {
        if let slot = activeGenerationSlots.first { return slot.progress }
        return playgroundGenerationProgress
    }
    // The readout follows the running request, then keeps the last finished one.
    var readoutIsLive: Bool { hasPlaygroundGeneration || hasAPIGeneration }
    var readoutInputSpeed: Double? { readoutIsLive ? generationProgress?.inputSpeed : inputSpeed }
    var readoutOutputSpeed: Double? { readoutIsLive ? generationProgress?.outputSpeed : outputSpeed }
    var readoutFirstToken: Double? { readoutIsLive ? generationProgress?.firstTokenSeconds : firstTokenSeconds }
    var readoutPrompt: String? {
        if readoutIsLive { return generationProgress?.promptDetail }
        return inputTokens > 0 ? GenerationTimingProgress.promptDetail(inputTokens, reused: reusedInputTokens) : nil
    }
    func readoutTime(at now: Date) -> (detail: String, fraction: Double?)? {
        if readoutIsLive { return generationProgress?.time(at: now) }
        return generationSeconds.map { (GenerationTimingProgress.duration($0), nil) }
    }
    var modelReady: Bool { state == "ready" && !busy && !loadedID.isEmpty && loadedID == selectedID && loadedMode == mode }
    var modelControlID: String {
        if loadedMode == nil && (state == "loading" || state == "stopping") { return selectedID }
        return loadedID
    }
    var activeModel: InstalledModel? { models.first { $0.id == loadedID } }
    var activeName: String { activeModel?.name ?? "No model running" }
    var headerModel: InstalledModel? { activeModel ?? startableModel }
    var headerModelSubtitle: String? { headerModel?.display?.quantizationName }
    var unavailableStartableModel: InstalledModel? {
        guard state == "idle", loadedID.isEmpty, let model = startableModel, !model.isAvailable else { return nil }
        return model
    }
    var selectedDecisionOnly: Bool { models.first { $0.id == selectedID }?.decisionOnly == true }
    var showsDecisionMetrics: Bool {
        if let loadedMode { return loadedMode == .decision || activeModel?.prefersDecisionMetrics == true }
        guard let model = startableModel else { return mode == .decision }
        if model.prefersDecisionMetrics { return true }
        if model.artifactMode == .visionLanguage { return false }
        if let stoppedModel, stoppedModel.id == model.id { return stoppedModel.mode == .decision }
        return mode == .decision
    }
    var selectedChatOnly: Bool { models.first { $0.id == selectedID }?.artifactMode == .visionLanguage }
    var canUseChatMode: Bool { !selectedDecisionOnly && !(loadedID == selectedID && decisionModel) }
    var canUseDecisionMode: Bool { !selectedChatOnly && !(loadedID == selectedID && supportsImages && !decisionModel) }
    var defaultMTPEnabled: Bool {
        if mtpVerificationPolicy.hasPrefix("gemma4-") { return false }
        guard let display = activeModel?.display else { return true }
        return !(display.familyID?.hasPrefix("gemma") == true
            || ((display.groupID == "repo:Qwen/Qwen3.5-0.8B" || activeModel?.source == "huggingface:Qwen/Qwen3.5-0.8B")
                && display.quantization == "BF16"))
    }
    var startableModel: InstalledModel? {
        if let stoppedModel, let model = models.first(where: { $0.id == stoppedModel.id }) { return model }
        return models.first { $0.id == selectedID }
    }
    var canStartModel: Bool {
        !busy && loadedID.isEmpty && startableModel?.isAvailable == true
    }
    var canStopCurrentModel: Bool { canStopModel(id: modelControlID) }

    func startModel() {
        guard canStartModel, let model = startableModel else { return }
        let resuming = stoppedModel?.id == model.id
        selectedID = model.id
        if let stoppedModel, resuming { changeMode(stoppedModel.mode) }
        runModel(id: model.id, preservingMode: resuming)
    }

    var runningAppModelID: String {
        guard !decisionModel, !["idle", "error", "loading", "stopping"].contains(state),
              let model = activeModel, !model.decisionOnly else { return "" }
        return model.apiID
    }

    var startableAppChatModel: InstalledModel? {
        guard canStartModel, let model = startableModel, !model.decisionOnly else { return nil }
        return model
    }

    func startAppChatModel() {
        guard let model = startableAppChatModel else { return }
        selectedID = model.id
        changeMode(.chat)
        runModel(id: model.id, preservingMode: true)
    }

    var openCodeReconnectModel: InstalledModel? {
        guard let model = startableAppChatModel else { return nil }
        let resumeMode = stoppedModel?.id == model.id ? stoppedModel?.mode : mode
        guard resumeMode == .chat else { return nil }
        return model
    }

    func connectOpenCode() {
        let connection = desktopConnections.openCode
        let target = connection.approved ? openCodeReconnectModel?.id : nil
        connection.connect { [weak self] in
            guard let self, let target, self.openCodeReconnectModel?.id == target else { return }
            self.startModel()
        }
    }
    var gpuMemoryFraction: Double? {
        guard let bytes = gpuMemoryBytes, let budget = gpuMemoryBudgetBytes, budget > 0 else { return nil }
        return Double(bytes) / Double(budget)
    }
    var gpuMemoryColor: Color {
        guard let fraction = gpuMemoryFraction else { return .secondary }
        if fraction >= 0.9 { return .red }
        if fraction >= 0.75 { return .orange }
        return .green
    }
    var gpuMemoryText: String {
        if let fraction = gpuMemoryFraction {
            return "GPU memory " + fraction.formatted(.percent.precision(.fractionLength(0)).rounded(rule: .down))
        }
        guard let bytes = gpuMemoryBytes else { return "GPU memory —" }
        return "GPU memory " + ByteCountFormatter.string(fromByteCount: bytes, countStyle: .memory)
    }
    // Compact "58 GB / 96 GB" for the menu-bar model card.
    var gpuMemoryCompactText: String {
        guard let bytes = gpuMemoryBytes else { return "—" }
        let used = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .memory)
        guard let budget = gpuMemoryBudgetBytes, budget > 0 else { return used }
        let total = ByteCountFormatter.string(fromByteCount: Int64(clamping: budget), countStyle: .memory)
        return used + " / " + total
    }
    var gpuMemoryHelp: String {
        guard let bytes = gpuMemoryBytes else { return "GPU memory measurement unavailable." }
        let allocated = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .memory)
        let scope = "Stark’s model worker only; excludes CPU-only allocations and other apps. Refreshes about once a second."
        guard let budget = gpuMemoryBudgetBytes, budget > 0 else {
            return "\(allocated) allocated. Metal’s recommended memory budget is unavailable. \(scope)"
        }
        let total = ByteCountFormatter.string(fromByteCount: Int64(clamping: budget), countStyle: .memory)
        return "\(allocated) of Metal’s \(total) recommended memory budget. Apple silicon uses shared memory. \(scope)"
    }
    var activeVersionDetails: String {
        guard let display = activeModel?.display else { return "" }
        return [display.quantization,
                display.weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) }]
            .compactMap { $0 }.joined(separator: " · ")
    }
    var canAttachImage: Bool {
        modelReady && supportsImages && (mode == .decision ? decisionModel : conversationImage == nil)
    }
    var hasConversation: Bool { !messages.isEmpty || draftImage != nil || conversationImage != nil }
    var canSendMessage: Bool {
        modelReady && mode == .chat && !attachmentLoading &&
            (!draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || draftImage != nil)
    }
    var statusColor: Color {
        if state == "error" { return .red }
        if state == "ready" { return .green }
        if unavailableStartableModel != nil { return .red }
        return busy ? .orange : .red
    }
    var statusMessage: String {
        if let model = unavailableStartableModel {
            return "\(model.displayName) is unavailable in this Stark build."
        }
        return message
    }

    func start(resourceURL: URL? = Bundle.main.resourceURL, dataDirectory: URL? = nil) {
        guard process == nil, let resources = resourceURL else { return }
        clearInstallSupport()
        modelFamilies = nil
        clearBrowserRequests()
        let runtime = resources.appendingPathComponent("runtime")
        let python = runtime.appendingPathComponent("libexec/python/bin/python3.13")
        let data = dataDirectory ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Stark", isDirectory: true)
        do { attachmentStaging = try AttachmentStaging() }
        catch { state = "error"; message = "Cannot prepare private image storage. Quit and reopen Stark."; return }
        let child = Process()
        child.executableURL = python
        child.arguments = ["-I", "-B", "-m", "stark_convert.desktop", "--worker",
                           runtime.appendingPathComponent("libexec/stark-generate").path,
                           "--score-worker", runtime.appendingPathComponent("libexec/stark-score").path,
                           "--decide-worker", runtime.appendingPathComponent("libexec/stark-decide").path,
                           "--data-dir", data.path,
                           "--attachment-root", attachmentStaging!.root.path]
        let incoming = Pipe()
        let outgoing = Pipe()
        child.standardInput = incoming
        child.standardOutput = outgoing
        child.standardError = FileHandle.nullDevice
        // Keep native diagnostics and Python history out of inherited capture paths.
        child.environment = ProcessInfo.processInfo.environment.filter {
            !$0.key.hasPrefix("STARK_CAPTURE_") && !$0.key.hasPrefix("UZU_CAPTURE_") &&
            !["PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONINSPECT"].contains($0.key)
        }
        child.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                guard let self = self, !self.shuttingDown else { return }
                if self.state == "installing" { self.endInstallProgress("failed") }
                self.state = "error"
                self.message = "Stark stopped. Quit and reopen the app to restart."
                self.loadedID = ""
                self.apiBaseURL = ""
                self.openWorkerConnection.receiveConnection([:])
                self.apiKey = ""
                self.apiMessage = "Stark stopped. Reopen the app to reconnect."
                self.loadedMode = nil
                self.supportsImages = false
                self.imageVerification = "unverified"
                self.pendingOptions = nil
                self.clearInstallSupport()
                self.modelFamilies = nil
                self.clearBrowserRequests()
                self.input = nil
                self.stopObservingSystemSleep()
                self.discardPendingMessage()
                self.clearConversation()
                self.clearDecision()
                self.attachmentStaging = nil
            }
        }
        observeBackendOutput(outgoing.fileHandleForReading)
        do {
            try child.run()
            process = child
            input = incoming.fileHandleForWriting
            observeSystemSleep()
            retryAPI()
            send(["command": "list"])
        } catch {
            output?.readabilityHandler = nil
            state = "error"
            message = "Cannot start the bundled runtime. Reinstall Stark."
            attachmentStaging = nil
        }
    }

    private func observeBackendOutput(_ handle: FileHandle) {
        output = handle
        handle.readabilityHandler = { [weak self] handle in
            guard let bytes = WorkerPipeReader.readChunk(from: handle), !bytes.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            self?.reader.async { [weak self] in self?.receive(bytes) }
        }
    }

    private func receive(_ bytes: Data) {
        pending.append(bytes)
        while let boundary = pending.firstIndex(of: 10) {
            let line = pending.prefix(upTo: boundary)
            pending.removeSubrange(...boundary)
            guard line.count + 1 <= workerWireLimit() else {
                pending.removeAll()
                DispatchQueue.main.async { self.stop(); self.message = "Worker reply exceeded the size limit." }
                return
            }
            guard let value = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { continue }
            let receivedUptime = ProcessInfo.processInfo.systemUptime
            DispatchQueue.main.async { [weak self] in self?.apply(value, receivedUptime: receivedUptime) }
        }
        guard pending.count <= workerWireLimit() else {
            pending.removeAll()
            DispatchQueue.main.async { self.stop(); self.message = "Worker reply exceeded the size limit." }
            return
        }
    }

    private func apply(_ event: [String: Any], receivedUptime: TimeInterval = ProcessInfo.processInfo.systemUptime) {
        switch event["event"] as? String {
        case "connection":
            apiBaseURL = event["base_url"] as? String ?? ""
            apiMessage = event["message"] as? String ?? "Local API is available on this Mac."
            desktopConnections.receiveConnection(event)
            openWorkerConnection.receiveConnection(event)
        case "api_client":
            desktopConnections.receiveAcknowledgement(event)
            openWorkerConnection.receiveAcknowledgement(event)
        case "models":
            models = (event["models"] as? [[String: Any]] ?? []).compactMap {
                guard let id = $0["id"] as? String, let name = $0["name"] as? String,
                      let path = $0["path"] as? String else { return nil }
                return InstalledModel(id: id, name: name, path: path, apiID: $0["api_id"] as? String ?? name,
                                      isAvailable: $0["available"] as? Bool ?? true,
                                      display: InstalledModelDisplay($0["display"]),
                                      artifactMode: $0["artifact_mode"] == nil ? .text : ModelArtifactMode(rawValue: $0["artifact_mode"] as? String ?? ""),
                                      removal: InstalledModelRemoval($0["removal"]), source: $0["source"] as? String,
                                      decisionOnly: $0["decision_only"] as? Bool == true)
            }
            if !models.contains(where: { $0.id == selectedID }) && !(catalogInstallation != nil && selectedID.isEmpty) {
                selectedID = models.first?.id ?? ""
            }
            onModelInventory?()
        case "guided_models":
            guard let expected = beginnerRequestID, event["request_id"] as? String == expected else { return }
            beginnerChoicesLoading = false
            guard let raw = event["report"] as? [String: Any], let report = BeginnerModelReport(raw) else {
                beginnerChoicesError = "Could not check starting models. Try again or use Advanced."
                beginnerReport = nil
                return
            }
            beginnerReport = report
            beginnerChoicesError = report.items.isEmpty ? report.message : nil
        case "install_cancelled":
            guard let expected = beginnerInstallRequestID, event["request_id"] as? String == expected,
                  expected == activeInstallRequestID else { return }
            beginnerCancelPending = false; beginnerInstallState = "cancelled"
            beginnerInstallRequestID = nil; activeInstallRequestID = nil; pendingSupportRequestID = nil
            endInstallProgress("cancelled")
        case "install_cancel_error":
            guard let expected = beginnerInstallRequestID, event["request_id"] as? String == expected else { return }
            beginnerCancelPending = false
            beginnerInstallError = modelFailure(event["message"] as? String ?? "Could not cancel setup. Wait for it to finish.", name: activeInstallModelName)
        case "model_families":
            guard let raw = event["report"] as? [String: Any], let registry = ModelFamilyRegistry(raw) else { return }
            modelFamilies = registry
        case "model_support":
            guard ["installing", "checking"].contains(state), let expected = pendingSupportRequestID,
                  event["request_id"] as? String == expected,
                  let raw = event["report"] as? [String: Any], let report = ModelSupportReport(raw) else { return }
            installSupportReport = report
            message = report.message
        case "model_catalog":
            guard let expected = catalogRequestID, event["request_id"] as? String == expected,
                  event["family_id"] as? String == catalogFamilyID,
                  let raw = event["report"] as? [String: Any], let result = FamilyModelCatalog(raw),
                  let pendingOffset = pendingCatalogOffset, catalogLoading,
                  result.familyID == catalogFamilyID, result.offset == pendingOffset else { return }
            let shown = catalog?.familyID == result.familyID && catalog?.status == .ready ? catalog : nil
            if event["partial"] as? Bool == true {
                // Rows checked so far for the pending page. The page stays pending until its full report.
                guard result.status == .ready, !result.items.isEmpty else { return }
                catalog = FamilyModelCatalog(page: result, previous: shown, partial: true)
                return
            }
            let addedItems = result.items.contains { !catalogPageKnownIDs.contains($0.id) }
            if result.status == .ready {
                catalog = FamilyModelCatalog(page: result, previous: pendingOffset > 0 ? catalog : nil)
            } else if pendingOffset == 0, shown == nil { catalog = result }
            catalogLoading = false; pendingCatalogOffset = nil
            catalogError = result.status == .ready ? nil : (result.message.isEmpty ? "Could not load these models. Try again." : result.message)
            if result.status == .ready, result.nextOffset != nil, loadRemainingCatalog || !addedItems {
                requestMoreModelCatalog(loadRemaining: loadRemainingCatalog)
            }
        case "model_removed", "model_remove_error":
            guard let expected = removalRequestID, event["request_id"] as? String == expected,
                  event["model_id"] as? String == removingModelID else { return }
            if event["event"] as? String == "model_remove_error" {
                removalError = modelFailure(event["message"] as? String ?? "Could not remove this model. Try again.",
                                            name: models.first { $0.id == removingModelID }?.displayName)
            } else {
                guard event["action"] as? String == removalAction?.rawValue else { return }
                removalError = nil
            }
            if let stopped = event["stopped_model_id"] as? String, stopped == loadedID {
                loadedID = ""; loadedMode = nil; supportsImages = false; imageVerification = "unverified"
                gpuMemoryBytes = nil
                discardPendingMessage(); clearConversation(); clearDecision()
            }
            removalRequestID = nil; removingModelID = nil; removalAction = nil
            if state == "removing" { state = loadedID.isEmpty ? "idle" : "ready"; message = loadedID.isEmpty ? "Stopped" : "Ready" }
        case "status":
            state = event["state"] as? String ?? "idle"
            if !["installing", "checking"].contains(state) { pendingSupportRequestID = nil }
            if state != "checking" { activeSourceCheckRequestID = nil }
            message = event["message"] as? String ?? ""
            if state == "idle" || state == "error" {
                loadedID = ""
                loadedMode = nil
                discardPendingMessage()
                clearConversation()
                clearDecision()
                supportsImages = false
                imageVerification = "unverified"
            }
        case "gpu_memory":
            guard event["model_id"] as? String == modelControlID, !modelControlID.isEmpty,
                  event["mode"] as? String == mode.rawValue,
                  !["idle", "error", "stopping"].contains(state) else { return }
            gpuMemoryBytes = SupportMetadata.integer(event["gpu_memory_bytes"])
        case "ready":
            if let expected = beginnerRunRequestID {
                guard event["request_id"] as? String == expected else { return }
            }
            guard let readyMode = PlaygroundMode(rawValue: event["mode"] as? String ?? "chat"), readyMode == mode,
                  event["model_id"] as? String == selectedID, state != "stopping" else { return }
            guard applyResourceBudget(event) else {
                state = "error"
                message = "The runtime reported an invalid request budget. Quit and reopen Stark."
                errorMessage = message
                beginnerRunRequestID = nil; beginnerRunBackup = nil
                return
            }
            if beginnerRunRequestID != nil {
                clearConversation(); clearDecision()
                beginnerRunRequestID = nil; beginnerRunBackup = nil
                UserDefaults.standard.set(selectedID, forKey: "selectedModel")
                UserDefaults.standard.set(mode.rawValue, forKey: "playgroundMode")
            }
            loadedID = event["model_id"] as? String ?? selectedID
            apiContextTokens = event["api_context_tokens"] as? Int ?? event["max_context_tokens"] as? Int ?? 0
            // The worker's native output ceiling can exceed the guide's API
            // context. Connector metadata must advertise the API-specific cap.
            let apiOutput = event["api_max_output_tokens"] as? Int ?? event["max_output_tokens"] as? Int ?? 0
            apiMaxNewTokens = max(0, min(apiOutput, apiContextTokens > 0 ? apiContextTokens - 1 : 0))
            loadedMode = readyMode
            applyLimits(event)
            applyImageCapabilities(event)
            applyMTPCapabilities(event)
            state = "ready"
            message = "Ready"
            if readyMode == .chat { desktopConnections.openCode.scheduleRecovery() }
        case "runtime_ready":
            // External requests can change the native protocol while the
            // Playground keeps its selected mode and in-memory decision inputs.
            guard event["model_id"] as? String == loadedID, !loadedID.isEmpty,
                  state != "stopping" else { return }
            if event["mode"] as? String == "chat" {
                applyLimits(event)
                apiMaxNewTokens = event["api_max_output_tokens"] as? Int ?? 0
            }
            supportsTools = event["tools"] as? Bool == true
            toolParser = event["tool_parser"] as? String ?? ""
        case "configured":
            guard let configured = pendingOptions,
                  pendingOptionsModelID == loadedID, loadedMode == .chat, mode == .chat,
                  event["model_id"] == nil || event["model_id"] as? String == loadedID else { return }
            options = configured
            pendingOptions = nil
            pendingOptionsModelID = nil
            applyLimits(event)
            applyImageCapabilities(event)
            applyMTPCapabilities(event)
            clearConversation()
            if state == "configuring" {
                state = "ready"
                message = "Ready"
            }
        case "installed":
            if let requestID = event["support_request_id"] as? String {
                guard requestID == activeInstallRequestID else { return }
            } else if catalogInstallation != nil { return }
            if let expected = beginnerInstallRequestID {
                guard event["support_request_id"] as? String == expected,
                      expected == activeInstallRequestID,
                      let model = event["model"] as? [String: Any], let id = model["id"] as? String else { return }
                beginnerInstalledResultID = id; beginnerInstallState = "installed"; beginnerCancelPending = false
                beginnerInstallRequestID = nil; activeInstallRequestID = nil; pendingSupportRequestID = nil
                // Installation does not select or load a different model.
                return
            }
            pendingSupportRequestID = nil
            activeInstallRequestID = nil
            if let completed = catalogInstallation {
                catalogDownloadProgress.removeValue(forKey: completed.progressKey)
                catalogInstallation = nil
                catalogInstallMessage = "Downloaded"; catalogInstallFailed = false
                if let familyID = catalogFamilyID { requestModelCatalog(familyID: familyID) }
                else { send(["command": "catalog_cancel", "request_id": completed.catalogRequestID]) }
                return
            }
            if let model = event["model"] as? [String: Any], let id = model["id"] as? String {
                selectedID = id
                UserDefaults.standard.set(id, forKey: "selectedModel")
            }
            installSuccessMessage = event["message"] as? String ?? "Model added to Installed."
            onInstalled?()
        case "reply":
            guard mode == .chat, loadedMode == .chat, pendingMessageID != nil,
                  let text = event["text"] as? String else { return }
            if let requestID = event["request_id"] as? String,
               UUID(uuidString: requestID) != pendingMessageID { return }
            finishReason = event["finish_reason"] as? String ?? ""
            replyHasNoAnswer = ["length", "context"].contains(finishReason)
                && SupportMetadata.boolean(event["answer_missing"]) == true
            if replyHasNoAnswer {
                discardPendingMessage()
            } else {
                messages.append(ChatMessage(text: text, isUser: false))
                if conversationImage == nil, let id = pendingMessageID {
                    conversationImage = messages.first { $0.id == id }?.image
                }
                pendingMessageID = nil
                playgroundGenerationProgress = nil
                imageProgress = ""
                attachmentStaging?.clear()
            }
            applyMetrics(event)
        case "metrics":
            if let modelID = event["model_id"] as? String {
                guard modelID == loadedID, !loadedID.isEmpty, loadedMode != nil,
                      !["idle", "loading", "stopping", "error"].contains(state) else { return }
                if activeModel?.prefersDecisionMetrics == true, let metrics = RequestMetrics(event) {
                    lastRequestMetrics = metrics
                }
            }
            applyMetrics(event)
        case "decision_metrics":
            guard loadedMode == .decision, state == "deciding", !loadedID.isEmpty,
                  event["model_id"] as? String == loadedID, let metrics = RequestMetrics(event) else { return }
            lastRequestMetrics = metrics
        case "generation_slot":
            guard state == "generating", !loadedID.isEmpty, event["model"] as? String == loadedID,
                  let id = event["id"] as? String, Self.apiProgressIdentifier(id),
                  let slot = GenerationTimingProgress.count(event["slot"]), slot > 0,
                  let active = SupportMetadata.boolean(event["active"]) else { return }
            if active {
                guard !activeGenerationSlots.contains(where: { $0.slot == slot || $0.requestID == id }) else { return }
                let index = activeGenerationSlots.firstIndex(where: { $0.slot > slot }) ?? activeGenerationSlots.endIndex
                activeGenerationSlots.insert(GenerationSlotMetrics(slot: slot, requestID: id), at: index)
            } else if let index = activeGenerationSlots.firstIndex(where: { $0.slot == slot && $0.requestID == id }) {
                activeGenerationSlots.remove(at: index)
            }
        case "generation_progress":
            guard state == "generating", let id = event["id"] as? String,
                  !loadedID.isEmpty, event["model"] as? String == loadedID,
                  let progress = GenerationTimingProgress(event) else { return }
            if event["source"] as? String == "api" {
                guard let index = activeGenerationSlots.firstIndex(where: { $0.requestID == id }) else { return }
                let previous = activeGenerationSlots[index].progress
                guard progress.follows(previous) else { return }
                // The first sampled token belongs to prefill, as in the per-request decode rate.
                let decoded = max(0, progress.sampledTokens - 1)
                let previousDecoded = max(0, (previous?.sampledTokens ?? 0) - 1)
                generationDecodeWindow.record(decoded - previousDecoded, at: receivedUptime)
                activeGenerationSlots[index].progress = progress
            } else {
                guard event["source"] == nil, hasPlaygroundGeneration, let expected = pendingMessageID,
                      UUID(uuidString: id) == expected, progress.follows(playgroundGenerationProgress) else { return }
                playgroundGenerationProgress = progress
            }
        case "image_progress":
            let deciding = mode == .decision && state == "deciding" && pendingDecisionAnswers != nil
            guard (state == "generating" && pendingMessageID != nil) || deciding else { return }
            if deciding, let requestID = event["request_id"] as? String,
               UUID(uuidString: requestID) != pendingDecisionID { return }
            if event["phase"] as? String == "preparing" { imageProgress = "Preparing image…" }
            if event["phase"] as? String == "generating" || event["phase"] as? String == "deciding" {
                imageProgress = deciding ? "Evaluating image…" : "Generating reply…"
            }
        case "image_check":
            guard state == "installing", event["state"] as? String == "checking" else { return }
            loadedID = ""; loadedMode = nil; supportsImages = false; imageVerification = "unverified"
            gpuMemoryBytes = nil
            clearConversation(); clearDecision()
            message = "Loading model…"
        case "decision":
            guard mode == .decision, loadedMode == .decision, state == "deciding",
                  let expected = pendingDecisionAnswers else { return }
            if let requestID = event["request_id"] as? String, UUID(uuidString: requestID) != pendingDecisionID { return }
            guard let answers = event["answers"] as? [String], answers == expected,
                  let probabilities = event["probabilities"] as? [Double], probabilities.count == answers.count,
                  let index = event["choice_index"] as? Int, answers.indices.contains(index),
                  probabilities.allSatisfy({ $0.isFinite && (0...1).contains($0) }),
                  abs(probabilities.reduce(0, +) - 1) <= 0.0001,
                  probabilities[index] == probabilities.max() else {
                clearDecision()
                clearDecisionAttachment()
                errorMessage = modelFailure("Stark returned an invalid decision. Run the model again.", name: activeModel?.displayName)
                stopAfterInvalidDecision()
                return
            }
            decisionResult = DecisionResult(answers: answers, probabilities: probabilities, choiceIndex: index)
            pendingDecisionAnswers = nil
            pendingDecisionID = nil
            imageProgress = ""
            attachmentStaging?.clear()
        case "error":
            let requestID = event["request_id"] as? String
            if let expected = activeSourceCheckRequestID, requestID == expected {
                activeSourceCheckRequestID = nil
                pendingSupportRequestID = nil
                installErrorMessage = event["message"] as? String ?? "Could not check this model source."
                state = loadedID.isEmpty ? "idle" : "ready"
                message = loadedID.isEmpty ? "Stopped" : "Ready"
                return
            }
            if let expected = beginnerRunRequestID, requestID == expected {
                let failedModelName = models.first { $0.id == selectedID }?.displayName
                if let previous = beginnerRunBackup {
                    selectedID = previous.selectedID; mode = previous.mode
                    supportsTools = previous.tools; toolParser = previous.parser; gpuMemoryBytes = previous.gpu
                }
                beginnerRunRequestID = nil; beginnerRunBackup = nil
                errorMessage = modelFailure(event["message"] as? String ?? "Could not start this model. Try again.", name: failedModelName)
                return
            }
            if requestID == beginnerRequestID, beginnerRequestID != nil {
                beginnerChoicesLoading = false; beginnerReport = nil
                beginnerChoicesError = event["message"] as? String ?? "Could not check starting models. Try again."
                return
            }
            if let expected = beginnerInstallRequestID, requestID == expected {
                beginnerInstallError = modelFailure(event["message"] as? String ?? "Could not prepare this model. Try again.", name: activeInstallModelName)
                beginnerInstallState = "failed"; beginnerCancelPending = false
                beginnerInstallRequestID = nil; activeInstallRequestID = nil; pendingSupportRequestID = nil
                endInstallProgress("failed")
                // The backend restores ready/idle without replacing the loaded model.
                return
            }
            if let requestID = requestID, requestID == removalRequestID {
                removalError = modelFailure(event["message"] as? String ?? "Could not remove this model. Try again.",
                                            name: models.first { $0.id == removingModelID }?.displayName)
                removalRequestID = nil; removingModelID = nil; removalAction = nil
                if state == "removing" { state = loadedID.isEmpty ? "idle" : "ready"; message = loadedID.isEmpty ? "Stopped" : "Ready" }
                return
            }
            if let requestID = requestID, let pending = pendingMessageID, UUID(uuidString: requestID) == pending {
                // The backend settles the worker state with a following status event
                // or, for a rejected send, with the running operation's own status.
                errorMessage = modelFailure(event["message"] as? String ?? "Unable to complete the operation.", name: activeModel?.displayName)
                discardPendingMessage()
                return
            }
            if let requestID, let pending = pendingDecisionID, UUID(uuidString: requestID) == pending {
                errorMessage = modelFailure(event["message"] as? String ?? "Unable to complete the decision.", name: activeModel?.displayName)
                clearDecision(); clearDecisionAttachment()
                state = loadedID.isEmpty ? "idle" : "ready"
                message = loadedID.isEmpty ? "Stopped" : "Ready"
                return
            }
            if let requestID = requestID, requestID != activeInstallRequestID { return }
            let matchingInstallError = requestID != nil && requestID == activeInstallRequestID
            let installOwned = requestID != nil || state == "installing" || (activeInstallRequestID != nil && catalogInstallation == nil)
            pendingSupportRequestID = nil
            let failedModelName = installOwned ? activeInstallModelName :
                models.first { $0.id == (state == "loading" || loadedID.isEmpty ? selectedID : loadedID) }?.displayName
            let failure = modelFailure(event["message"] as? String ?? "Unable to complete the operation.",
                                       name: failedModelName)
            if installOwned {
                installErrorMessage = failure
                activeInstallRequestID = nil
                endInstallProgress("failed")
                if let failed = catalogInstallation {
                    catalogInstallMessage = failure; catalogInstallFailed = true; catalogInstallation = nil
                    if catalogFamilyID == nil { send(["command": "catalog_cancel", "request_id": failed.catalogRequestID]) }
                }
            } else {
                errorMessage = failure
            }
            discardPendingMessage()
            pendingOptions = nil
            clearDecision()
            clearDecisionAttachment()
            if state == "configuring" || state == "deciding" || (matchingInstallError && state == "installing") {
                state = loadedID.isEmpty ? "idle" : "ready"
                message = loadedID.isEmpty ? "Stopped" : "Ready"
            }
        case "progress":
            if let requestID = event["request_id"] as? String, requestID != activeInstallRequestID { return }
            if beginnerInstallRequestID != nil && event["request_id"] as? String != beginnerInstallRequestID { return }
            guard let phase = event["phase"] as? String, ["download", "conversion"].contains(phase),
                  let progressState = event["state"] as? String,
                  ["waiting", "running", "complete", "skipped", "cancelled", "failed"].contains(progressState),
                  let completed = event["completed_bytes"] as? Int64, completed >= 0 else { return }
            let total = event["total_bytes"] as? Int64
            guard total == nil || (total! >= 0 && completed <= total!) else { return }
            let transferred = SupportMetadata.integer(event["transferred_bytes"])
            if event["transferred_bytes"] != nil {
                guard phase == "download", let transferred, transferred >= 0 else { return }
            }
            let progress = InstallProgress(state: progressState, completedBytes: completed, totalBytes: total,
                                           transferredBytes: transferred)
            if phase == "download" {
                downloadProgress = progress
                if let installation = catalogInstallation { catalogDownloadProgress[installation.progressKey] = progress }
            } else { conversionProgress = progress }
        default: break
        }
    }

    private func applyMetrics(_ event: [String: Any]) {
        inputTokens = event["input_tokens"] as? Int ?? 0
        outputTokens = event["output_tokens"] as? Int ?? 0
        inputSpeed = rate(event["input_tokens_per_second"])
        outputSpeed = rate(event["output_tokens_per_second"])
        firstTokenSeconds = GenerationTimingProgress.seconds(event["prefill_seconds"])
        generationSeconds = GenerationTimingProgress.seconds(event["generation_seconds"])
        reusedInputTokens = GenerationTimingProgress.count(event["reused_input_tokens"]).flatMap { $0 < inputTokens ? $0 : nil }
    }

    private static func apiProgressIdentifier(_ value: String) -> Bool {
        value.utf8.count == 32 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    private func rate(_ value: Any?) -> Double? {
        guard let number = value as? Double, number.isFinite, number >= 0 else { return nil }
        return number
    }

    private func applyLimits(_ event: [String: Any]) {
        contextLimit = event["max_context_tokens"] as? Int ?? contextLimit
        contextCapacityKnown = event["context_capacity_known"] as? Bool
            ?? (contextLimit > 0 && contextLimit != 0xFFFFFFFF)
        outputLimit = event["max_output_tokens"] as? Int ?? outputLimit
        options.contextTokens = event["context_tokens"] as? Int ?? options.contextTokens
        options.maxNewTokens = event["max_new_tokens"] as? Int ?? options.maxNewTokens
        supportsThinkingBudget = loadedMode == .chat && SupportMetadata.boolean(event["thinking_budget_supported"]) == true
        func thinkingBudget(_ field: String) -> Int? {
            guard supportsThinkingBudget, let budget = SupportMetadata.integer(event[field]),
                  budget > 0, budget <= outputLimit else { return nil }
            return Int(budget)
        }
        defaultThinkingBudgetTokens = thinkingBudget("default_thinking_budget_tokens")
        options.thinkingBudgetTokens = thinkingBudget("thinking_budget_tokens")
        if let budget = SupportMetadata.integer(event["api_context_tokens"]), budget > 0, budget <= Int64(UInt32.max) {
            apiContextTokens = Int(budget)
        }
    }

    private func applyMTPCapabilities(_ event: [String: Any]) {
        guard loadedMode == .chat, let capability = event["mtp"] as? [String: Any],
              SupportMetadata.boolean(capability["supported"]) == true,
              let maximum = SupportMetadata.integer(capability["max_drafts"]), maximum > 0,
              let recommended = SupportMetadata.integer(capability["recommended_drafts"]),
              recommended > 0, recommended <= maximum,
              let operations = capability["operations"] as? [String], operations.contains("generate"),
              let enabled = SupportMetadata.boolean(event["mtp_enabled"]) else {
            supportsMTP = false; mtpEnabled = false; mtpVerificationPolicy = ""
            return
        }
        mtpVerificationPolicy = capability["verification"] as? String ?? ""
        supportsMTP = true; mtpEnabled = enabled
    }

    private func applyImageCapabilities(_ event: [String: Any]) {
        decisionModel = mode == .decision && event["decision_model"] as? Bool == true
        decisionCalibrated = decisionModel && event["decision_calibration"] as? String == "checkpoint_temperature"
        supportsTools = !decisionModel && activeModel?.decisionOnly != true && event["tools"] as? Bool == true
        toolParser = supportsTools ? event["tool_parser"] as? String ?? "" : ""
        let decisionImages = decisionModel && event["decision_images"] as? Bool == true
        supportsImages = (mode == .chat || decisionImages) && event["images"] as? Bool == true &&
            event["image_attachment_transport"] as? String == "private-file-v1" &&
            event["max_image_bytes"] as? Int == ImageAttachment.maximumBytes
        let verification = event["image_verification"] as? String ?? "unverified"
        imageVerification = supportsImages && ["locally_tested", "reference_verified"].contains(verification)
            ? verification : "unverified"
        imageLimits = supportsImages ? ModelImageLimits(event["image_limits"]) : nil
        if !supportsImages {
            draftImage = nil; conversationImage = nil; attachmentSelection = UUID(); attachmentLoading = false
            clearDecisionAttachment()
        }
    }

    func selectImage() {
        guard canAttachImage else { return }
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        if panel.runModal() == .OK, let url = panel.url { attachImage(url) }
    }

    func attachImage(_ url: URL) {
        guard canAttachImage else { return }
        do { try attachImage(bytes: ImageAttachment.read(url).bytes) }
        catch { imageError(error) }
    }

    func attachImage(bytes: Data) throws {
        guard canAttachImage else { throw ImageAttachmentError.unavailable }
        let image = try ImageAttachment(bytes: bytes)
        attachmentSelection = UUID()
        attachmentLoading = false
        if mode == .decision { decisionImage = image; clearDecision() }
        else { draftImage = image }
        errorMessage = nil
    }

    func removeImage() {
        guard canAttachImage else { return }
        attachmentSelection = UUID()
        attachmentLoading = false
        if mode == .decision { decisionImage = nil; clearDecision() }
        else { draftImage = nil }
    }

    @discardableResult
    func acceptImageProviders(_ providers: [NSItemProvider]) -> Bool {
        guard canAttachImage else { return false }
        guard providers.count == 1, let provider = providers.first else {
            errorMessage = mode == .decision ? "Attach one image per decision." : "Attach one image per conversation."
            return false
        }
        let selection = UUID()
        attachmentSelection = selection
        attachmentLoading = true
        let receive: (Result<ImageAttachment, Error>) -> Void = { [weak self] result in
            DispatchQueue.main.async {
                guard let self = self, self.attachmentSelection == selection, self.canAttachImage else { return }
                self.attachmentLoading = false
                do {
                    let image = try result.get()
                    if self.mode == .decision { self.decisionImage = image; self.clearDecision() }
                    else { self.draftImage = image }
                    self.errorMessage = nil
                }
                catch { self.imageError(error) }
            }
        }
        if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            provider.loadDataRepresentation(forTypeIdentifier: UTType.fileURL.identifier) { data, _ in
                guard let data = data, let url = URL(dataRepresentation: data, relativeTo: nil) else {
                    receive(.failure(ImageAttachmentError.unavailable)); return
                }
                receive(Result { try ImageAttachment.read(url) })
            }
            return true
        }
        for type in [UTType.png, .jpeg] where provider.hasItemConformingToTypeIdentifier(type.identifier) {
            provider.loadFileRepresentation(forTypeIdentifier: type.identifier) { url, _ in
                guard let url = url else { receive(.failure(ImageAttachmentError.unavailable)); return }
                receive(Result { try ImageAttachment.read(url) })
            }
            return true
        }
        errorMessage = "Choose one PNG or JPEG image."
        attachmentLoading = false
        return false
    }

    private func imageError(_ error: Error) {
        if mode == .decision { clearDecisionAttachment(); clearDecision() }
        errorMessage = (error as? ImageAttachmentError)?.message ?? ImageAttachmentError.unavailable.message
    }

    @discardableResult
    func configure(_ updated: ChatOptions, mtpEnabled: Bool? = nil, modelID: String? = nil) -> Bool {
        guard modelReady, mode == .chat else { return false }
        if let modelID, modelID != loadedID { return false }
        if mtpEnabled != nil && !supportsMTP { return false }
        if let budget = updated.thinkingBudgetTokens,
           !supportsThinkingBudget || budget < 1 || budget > outputLimit ||
           (updated.maxNewTokens != 0 && updated.maxNewTokens < ChatOptions.minimumThinkingBudgetOutputTokens) { return false }
        errorMessage = nil
        var payload: [String: Any] = [
            "command": "configure", "context_tokens": updated.contextTokens,
            "max_new_tokens": updated.maxNewTokens, "thinking": updated.thinking,
            "system_prompt": updated.useModelSystemPrompt ? NSNull() : updated.systemPrompt as Any
        ]
        if supportsThinkingBudget || mtpEnabled != nil {
            payload["model_id"] = loadedID
        }
        if let budget = updated.thinkingBudgetTokens {
            payload["thinking_budget_tokens"] = budget
        }
        if let mtpEnabled {
            payload["mtp_enabled"] = mtpEnabled
        }
        guard send(payload) else { return false }
        pendingOptions = updated
        pendingOptionsModelID = loadedID
        state = "configuring"
        message = "Applying advanced options…"
        return true
    }

    @discardableResult
    func send(_ value: [String: Any]) -> Bool {
        guard let input = input, var bytes = try? JSONSerialization.data(withJSONObject: value) else {
            state = "error"; message = "Cannot reach the runtime. Quit and reopen Stark."
            return false
        }
        guard bytes.count + 1 <= workerWireLimit() else {
            errorMessage = "The prompt is too large. Send a shorter message."
            state = loadedID.isEmpty ? "idle" : "ready"
            message = loadedID.isEmpty ? "Stopped" : "Ready"
            return false
        }
        bytes.append(10)
        do { try input.write(contentsOf: bytes); return true }
        catch { state = "error"; message = "Cannot reach the runtime. Quit and reopen Stark."; return false }
    }

    private func applyResourceBudget(_ event: [String: Any]) -> Bool {
        guard let budget = event["resource_budget"] as? [String: Any] else {
            setWorkerWireLimit(legacyWorkerWireBytes)
            return true
        }
        guard let requestMiBValue = SupportMetadata.integer(budget["request_budget_mib"]),
              let requestMiB = Int(exactly: requestMiBValue),
              requestMiB >= 1,
              // Match the shared budget's largest derived allocation. This
              // bound prevents integer overflow without capping host capacity.
              requestMiB <= (Int.max - 32 * 1024 * 1024) / (32 * 1024 * 1024),
              let inputBytesValue = SupportMetadata.integer(budget["input_bytes"]),
              let inputBytes = Int(exactly: inputBytesValue),
              inputBytes == requestMiB * 1024 * 1024,
              let maxRequestBytesValue = SupportMetadata.integer(budget["max_request_bytes"]),
              let maxRequestBytes = Int(exactly: maxRequestBytesValue),
              maxRequestBytes == 6 * inputBytes + 2 * 1024 * 1024 else { return false }
        setWorkerWireLimit(maxRequestBytes)
        return true
    }

    private func workerWireLimit() -> Int {
        workerWireLimitLock.lock()
        defer { workerWireLimitLock.unlock() }
        return maxWorkerWireBytes
    }

    private func setWorkerWireLimit(_ value: Int) {
        workerWireLimitLock.lock()
        maxWorkerWireBytes = value
        workerWireLimitLock.unlock()
    }

    /// Credential bytes travel only over the private app/backend pipe.
    func retryAPI() {
        guard !apiCredentialBusy else { return }
        guard input != nil else { apiMessage = "Reopen Stark to restart the local API."; return }
        guard (1...65535).contains(apiPort) else {
            apiMessage = "The saved API port is invalid. Enter a port from 1 to 65535 and choose Apply Port."
            return
        }
        performAPICredentialOperation(regenerate: false)
    }

    func configureAPIPort(_ value: String) {
        guard !apiCredentialBusy else { return }
        guard let port = Int(value), (1...65535).contains(port) else {
            apiMessage = "Enter a port from 1 to 65535."
            return
        }
        do { try apiPreferences.save(port: port); apiPort = port; retryAPI() }
        catch { apiMessage = "The API port could not be saved. Try again." }
    }

    func regenerateAPIKey() {
        guard !apiCredentialBusy else { return }
        guard input != nil else { apiMessage = "Reopen Stark before regenerating its API key."; return }
        guard (1...65535).contains(apiPort) else {
            apiMessage = "Choose a valid saved port before regenerating the API key."
            return
        }
        performAPICredentialOperation(regenerate: true)
    }

    private func performAPICredentialOperation(regenerate: Bool) {
        guard !apiCredentialBusy, let privateInput = input else { return }
        let operation = UUID()
        let port = apiPort
        let credentials = apiCredentials
        apiCredentialOperation = operation
        apiCredentialBusy = true
        apiMessage = regenerate ? "Saving the replacement API key in Keychain…" : "Reading the API credential from Keychain…"
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.apiCredentialOperation == operation,
                  self.input === privateInput, !self.shuttingDown else { return }
            self.apiMessage = regenerate
                ? "Waiting for macOS Keychain to finish replacing the API key. Check Keychain Access or an access prompt, including approval after an app upgrade. The replacement is still pending; Stark's other features remain available. If it remains pending, quit and reopen Stark after approving access, then view the stored key before updating connected apps."
                : "Waiting for macOS Keychain access. Unlock your login Keychain or approve Stark's Local API item in Keychain Access, including access approval after an app upgrade. Stark's other features remain available. If it remains pending, quit and reopen Stark after approving access."
        }
        // Never enqueue another operation while one is running. Security IPC can
        // block even with interaction disabled; a timeout cannot safely cancel
        // SecItemUpdate or declare that a pending replacement did not commit.
        apiCredentialQueue.async { [weak self] in
            let result: Result<String, Error> = Result {
                if regenerate { return try credentials.regenerate() }
                return try credentials.loadOrCreate()
            }
            DispatchQueue.main.async {
                guard let self, self.apiCredentialOperation == operation else { return }
                self.apiCredentialOperation = nil
                self.apiCredentialBusy = false
                guard self.input === privateInput, !self.shuttingDown else { return }
                switch result {
                case .success(let key):
#if STARK_CONNECTION_VALIDATION
                    ConnectionPrivacyAudit.remember(key)
#endif
                    self.apiKey = key
                    self.apiMessage = regenerate
                        ? "API key replaced. Update connected apps with the replacement key."
                        : "Connecting the local API on port \(port)…"
                    if !self.send(["command": "configure_api", "api_key": key, "port": port]) {
                        self.apiMessage = regenerate
                            ? "API key saved in Keychain. Reopen Stark, then update connected apps with the replacement key."
                            : "Cannot configure the local API. Reopen Stark. Your stored API key has not changed."
                    }
                case .failure(let error):
                    // Preserve the active credential on every completed storage failure.
                    self.apiMessage = (error as? APICredentialError)?.message ?? APICredentialError.storage.message
                }
            }
        }
    }

    @discardableResult
    func run(preservingMode: Bool = false) -> Bool {
        guard !selectedID.isEmpty, !busy else { return false }
        guard models.first(where: { $0.id == selectedID })?.isAvailable != false else {
            let name = models.first(where: { $0.id == selectedID })?.displayName
            errorMessage = modelFailure(
                "This saved model is incomplete or unsupported by this Stark build.",
                name: name
            )
            return false
        }
        if selectedDecisionOnly {
            mode = .decision
            UserDefaults.standard.set(mode.rawValue, forKey: "playgroundMode")
        } else if selectedChatOnly || !preservingMode {
            mode = .chat
            UserDefaults.standard.set(mode.rawValue, forKey: "playgroundMode")
        }
        // A new run becomes the restart target even if loading later fails.
        stoppedModel = nil
        UserDefaults.standard.set(selectedID, forKey: "selectedModel")
        errorMessage = nil
        clearConversation()
        clearDecision()
        loadedMode = nil
        gpuMemoryBytes = nil
        supportsImages = false
        imageVerification = "unverified"
        state = "loading"; message = "Loading model…"
        return send(["command": "run", "model_id": selectedID, "mode": mode.rawValue])
    }

    @discardableResult
    func runModel(id: String, preservingMode: Bool = false) -> Bool {
        guard !busy, let model = models.first(where: { $0.id == id }) else { return false }
        selectedID = id
        guard model.isAvailable else {
            errorMessage = modelFailure(
                "This saved model is incomplete or unsupported by this Stark build.",
                name: model.displayName
            )
            return false
        }
        if modelReady {
            UserDefaults.standard.set(id, forKey: "selectedModel")
            return true
        }
        return run(preservingMode: preservingMode)
    }

    func canStopModel(id: String) -> Bool {
        !id.isEmpty && id == modelControlID && models.contains(where: { $0.id == id }) &&
            state != "stopping" && state != "installing" && state != "removing" &&
            catalogInstallation == nil && removingModelID == nil
    }

    func stopModel(id: String) {
        guard canStopModel(id: id) else { return }
        stop()
    }

    func changeMode(_ updated: PlaygroundMode) {
        guard !busy, updated != mode else { return }
        guard updated != .chat || canUseChatMode else {
            errorMessage = "This model evaluates decisions. Choose another model to use Chat."
            return
        }
        guard updated != .decision || canUseDecisionMode else {
            errorMessage = "This image-capable model supports Chat. Choose another model to use Decision."
            return
        }
        let reload = !loadedID.isEmpty
        mode = updated
        clearInstallSupport()
        UserDefaults.standard.set(updated.rawValue, forKey: "playgroundMode")
        errorMessage = nil
        clearConversation()
        clearDecision()
        gpuMemoryBytes = nil
        if reload { run(preservingMode: true) }
    }

    private func shortModelName(_ source: String) -> String? {
        let component = (source.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).lastPathComponent
        guard !component.isEmpty, component != ".", component != "/" else { return nil }
        return ModelsInventory.readableName(component, display: nil)
    }

    private func modelFailure(_ message: String, name: String?) -> String {
        guard let name, !name.isEmpty else { return message }
        let prefix = name + ": "
        return message.hasPrefix(prefix) ? message : prefix + message
    }

    func install(source: String, kind: String, artifactMode: String? = nil) {
        guard !busy else { return }
        errorMessage = nil
        resetInstallProgress(kind: kind)
        installSupportIsPreview = false
        installRetryRequest = .source(source, kind, artifactMode)
        let requestID = UUID().uuidString.lowercased()
        pendingSupportRequestID = requestID
        activeInstallRequestID = requestID
        activeInstallModelName = shortModelName(source)
        catalogInstallation = nil; catalogInstallMessage = nil; catalogInstallFailed = false
        let purpose = artifactMode == "decision" ? "decision" :
            (artifactMode == "vision-language" ? "vision-language" : (mode == .decision ? "decision" : "text"))
        state = "installing"; message = "Checking model support…"
        var payload: [String: Any] = ["command": "install", "source": source, "kind": kind,
                                      "support_mode": purpose, "support_request_id": requestID]
        if let artifactMode = artifactMode { payload["artifact_mode"] = artifactMode }
        if !send(payload) { pendingSupportRequestID = nil; activeInstallRequestID = nil; endInstallProgress("failed") }
    }

    func checkSource(source: String, kind: String, artifactMode: String? = nil) {
        guard !busy else { return }
        let selectedSource = source.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !selectedSource.isEmpty else { return }
        resetInstallProgress(kind: kind)
        let requestID = UUID().uuidString.lowercased()
        pendingSupportRequestID = requestID
        activeSourceCheckRequestID = requestID
        installSupportIsPreview = true
        state = "checking"
        message = "Checking model compatibility…"
        let purpose = artifactMode == "decision" ? "decision" :
            (artifactMode == "vision-language" ? "vision-language" : (mode == .decision ? "decision" : "text"))
        if !send([
            "command": "check_model_source",
            "source": selectedSource,
            "kind": kind,
            "artifact_mode": artifactMode as Any? ?? NSNull(),
            "support_mode": purpose,
            "support_request_id": requestID,
        ]) {
            pendingSupportRequestID = nil
            activeSourceCheckRequestID = nil
            state = loadedID.isEmpty ? "idle" : "ready"
            installErrorMessage = "Could not start the model compatibility check. Try again."
        }
    }

    func cancelSourceCheck() {
        guard state == "checking", let requestID = activeSourceCheckRequestID else { return }
        if !send(["command": "cancel_model_source_check", "support_request_id": requestID]) {
            pendingSupportRequestID = nil
            activeSourceCheckRequestID = nil
            state = loadedID.isEmpty ? "idle" : "ready"
            installErrorMessage = "Could not cancel the model compatibility check. Try again."
        }
    }

    func requestBeginnerModels(task: String, excludingModelID: String? = nil, preference: String = "quality") {
        guard ["general", "coding"].contains(task) else { return }
        guard ["speed", "quality"].contains(preference) else { return }
        let requestID = UUID().uuidString.lowercased()
        beginnerRequestID = requestID; beginnerChoicesLoading = true; beginnerChoicesError = nil
        beginnerReport = nil
        let device = MTLCreateSystemDefaultDevice()
        // Native Metal data only narrows the backend's independently measured RAM/storage checks.
        let hardware: [String: Any] = ["gpu_available": device != nil,
            "gpu_name": device?.name ?? "Unavailable", "unified_memory": device?.hasUnifiedMemory ?? false,
            "gpu_memory_budget_bytes": device?.recommendedMaxWorkingSetSize ?? 0,
            "cpu_cores": ProcessInfo.processInfo.processorCount]
        var payload: [String: Any] = ["command": "guided_models", "request_id": requestID, "task": task,
                                      "preference": preference, "hardware": hardware]
        if let id = excludingModelID, !id.isEmpty { payload["excluded_model_ids"] = [id] }
        if !send(payload) {
            beginnerChoicesLoading = false
            beginnerChoicesError = "Could not check starting models. Reopen Stark and try again."
        }
    }

    @discardableResult
    func installBeginnerModel(recipeID: String) -> Bool {
        guard !busy else {
            errorMessage = "Wait for the current request to finish, then try setting up this model again."
            return false
        }
        guard let recommendation = beginnerRequestID,
              let choice = beginnerReport?.items.first(where: { $0.id == recipeID }),
              choice.installedIDs.allSatisfy({ id in !models.contains(where: { $0.id == id }) }) else {
            errorMessage = "This starting choice changed. Check the recommendation again before downloading it."
            return false
        }
        resetInstallProgress(kind: "huggingface")
        errorMessage = nil; beginnerInstallError = nil; beginnerCancelPending = false
        let requestID = UUID().uuidString.lowercased()
        beginnerInstallChoice = choice; beginnerInstalledResultID = nil; beginnerInstallState = "installing"
        beginnerInstallRecommendationID = recommendation; beginnerInstallRequestID = requestID
        activeInstallRequestID = requestID; pendingSupportRequestID = requestID
        activeInstallModelName = shortModelName(choice.name)
        state = "installing"; message = "Checking the starting model…"
        if !send(["command": "install_guided", "recommendation_request_id": recommendation,
                  "recipe_id": recipeID, "support_request_id": requestID]) {
            beginnerInstallState = "failed"
            beginnerInstallError = modelFailure("Could not start setup. Reopen Stark and try again.", name: activeInstallModelName)
            beginnerInstallRequestID = nil; activeInstallRequestID = nil; pendingSupportRequestID = nil
            endInstallProgress("failed")
            state = loadedID.isEmpty ? "idle" : "ready"
            return false
        }
        return true
    }

    func cancelBeginnerInstallation() {
        guard let requestID = beginnerInstallRequestID, requestID == activeInstallRequestID,
              !beginnerCancelPending else { return }
        beginnerCancelPending = true
        if !send(["command": "cancel_install", "request_id": requestID]) {
            beginnerCancelPending = false
            beginnerInstallError = modelFailure("Could not cancel setup. Reopen Stark if it stops responding.", name: activeInstallModelName)
        }
    }

    @discardableResult
    func startBeginnerModel(recipeID: String, modelID: String) -> Bool {
        guard !busy else {
            errorMessage = "Wait for the current request to finish, then try starting this model again."
            return false
        }
        guard models.contains(where: { $0.id == modelID }) else {
            errorMessage = "This model is no longer installed. Check the recommendation again."
            return false
        }
        let recommendation: String?
        if beginnerReport?.items.contains(where: { $0.id == recipeID && $0.installedIDs.contains(modelID) }) == true {
            recommendation = beginnerRequestID
        } else if beginnerInstallChoice?.id == recipeID, beginnerInstalledResultID == modelID {
            recommendation = beginnerInstallRecommendationID
        } else { recommendation = nil }
        guard let recommendation else {
            errorMessage = "This starting choice changed. Check the recommendation again before starting it."
            return false
        }
        let requestID = UUID().uuidString.lowercased()
        beginnerRunBackup = (selectedID, mode, state, message, supportsTools, toolParser, gpuMemoryBytes)
        beginnerRunRequestID = requestID
        mode = .chat; selectedID = modelID; errorMessage = nil
        state = "loading"; message = "Checking and starting the selected model…"
        if !send(["command": "run_guided", "request_id": requestID,
                  "recommendation_request_id": recommendation, "recipe_id": recipeID, "model_id": modelID]) {
            if let previous = beginnerRunBackup {
                selectedID = previous.selectedID; mode = previous.mode; state = previous.state; message = previous.message
                supportsTools = previous.tools; toolParser = previous.parser; gpuMemoryBytes = previous.gpu
            }
            beginnerRunBackup = nil; beginnerRunRequestID = nil
            errorMessage = modelFailure("Could not start this model. Reopen Stark and try again.",
                                        name: models.first { $0.id == modelID }?.displayName)
            return false
        }
        return true
    }

    func requestModelCatalog(familyID: String) {
        guard SupportMetadata.string(familyID, maximum: 128) != nil else { return }
        let changedFamily = catalogFamilyID != familyID
        cancelModelCatalog()
        if changedFamily && catalogInstallation == nil {
            catalogInstallMessage = nil
            catalogInstallFailed = false
            if !busy { resetInstallProgress(kind: "huggingface") }
        }
        let requestID = UUID().uuidString.lowercased()
        catalogRequestID = requestID; catalogFamilyID = familyID; catalogLoading = true; pendingCatalogOffset = 0
        catalogPageKnownIDs = []
        if !send(["command": "catalog", "family_id": familyID, "request_id": requestID]) {
            catalogLoading = false; pendingCatalogOffset = nil
            catalogError = "Could not reach Stark. Reopen the app and try again."
        }
    }

    func requestUniversalModelSearch(query: String) {
        let value = query.trimmingCharacters(in: .whitespacesAndNewlines)
        cancelModelCatalog()
        guard !value.isEmpty else { return }
        guard value.utf8.count <= 256 else {
            catalogError = "Keep the model search to 256 bytes or fewer."
            return
        }
        let requestID = UUID().uuidString.lowercased()
        catalogRequestID = requestID
        catalogFamilyID = Self.universalSearchFamilyID
        catalogLoading = true
        pendingCatalogOffset = 0
        catalogPageKnownIDs = []
        if !send(["command": "catalog_search", "query": value, "request_id": requestID]) {
            catalogLoading = false
            pendingCatalogOffset = nil
            catalogError = "Could not reach Stark. Reopen the app and try again."
        }
    }

    func cancelUniversalModelSearch() {
        guard catalogFamilyID == Self.universalSearchFamilyID else { return }
        cancelModelCatalog()
    }

    func requestMoreModelCatalog(loadRemaining: Bool = true) {
        guard !catalogLoading, (!busy || loadRemainingCatalog), let requestID = catalogRequestID, let familyID = catalogFamilyID,
              let catalog, catalog.familyID == familyID, catalog.status == .ready,
              let offset = catalog.nextOffset else { return }
        loadRemainingCatalog = loadRemaining
        catalogLoading = true; pendingCatalogOffset = offset; catalogError = nil
        catalogPageKnownIDs = Set(catalog.items.map(\.id))
        if !send(["command": "catalog", "family_id": familyID, "request_id": requestID, "offset": offset]) {
            catalogLoading = false; pendingCatalogOffset = nil
            catalogError = "Could not reach Stark. Reopen the app and try again."
        }
    }

    func retryModelCatalog() {
        guard let familyID = catalogFamilyID else { return }
        if catalog?.familyID == familyID, catalog?.status == .ready, catalog?.nextOffset != nil {
            requestMoreModelCatalog()
        } else {
            requestModelCatalog(familyID: familyID)
        }
    }

    func cancelModelCatalog() {
        if let requestID = catalogRequestID, catalogInstallation?.catalogRequestID != requestID {
            send(["command": "catalog_cancel", "request_id": requestID])
        }
        catalogRequestID = nil; catalogFamilyID = nil; catalog = nil; catalogLoading = false; catalogError = nil; pendingCatalogOffset = nil
        loadRemainingCatalog = false
    }

    func catalogItemIsDownloaded(_ item: FamilyModelCatalog.Item, artifactMode: ModelArtifactMode) -> Bool {
        models.contains {
            ($0.display?.groupID == "repo:" + item.repo && $0.display?.sourceRevision == item.revision
                || item.installedIDs.contains($0.id)) && $0.artifactMode == artifactMode
        }
    }

    private func catalogProgressKey(_ item: FamilyModelCatalog.Item) -> String {
        [item.repo, item.revision, item.installationMode.rawValue].joined(separator: "|")
    }

    func retainedCatalogDownloadProgress(for item: FamilyModelCatalog.Item) -> InstallProgress? {
        let key = catalogProgressKey(item)
        guard catalogInstallation?.progressKey != key,
              !catalogItemIsDownloaded(item, artifactMode: item.installationMode) else { return nil }
        return catalogDownloadProgress[key]
    }

    func installCatalogItem(id: String) {
        guard !busy, let requestID = catalogRequestID, let catalog = catalog, catalog.status == .ready,
              let item = catalog.items.first(where: { $0.id == id }), item.downloadable,
              !catalogItemIsDownloaded(item, artifactMode: item.installationMode) else { return }
        let artifactMode = item.installationMode
        errorMessage = nil; resetInstallProgress(kind: "huggingface")
        installRetryRequest = .catalog(requestID, id)
        let supportID = UUID().uuidString.lowercased()
        pendingSupportRequestID = supportID; activeInstallRequestID = supportID
        activeInstallModelName = shortModelName(item.name)
        catalogInstallation = CatalogModelInstallation(requestID: supportID, catalogRequestID: requestID,
                                                       entryID: id, name: item.name, artifactMode: artifactMode,
                                                       progressKey: catalogProgressKey(item))
        catalogInstallMessage = nil; catalogInstallFailed = false
        state = "installing"; message = "Checking model support…"
        if !send(["command": "install_catalog", "catalog_request_id": requestID, "entry_id": id,
                  "artifact_mode": artifactMode.rawValue, "support_request_id": supportID]) {
            catalogInstallMessage = modelFailure("Could not start the download. Reopen the app and try again.", name: activeInstallModelName)
            catalogInstallation = nil; activeInstallRequestID = nil; pendingSupportRequestID = nil
            catalogInstallFailed = true
            endInstallProgress("failed")
        }
    }

    func removeModel(id: String, expectedAction: InstalledModelRemoval.Action) {
        guard !busy else { return }
        guard let model = models.first(where: { $0.id == id }), let removal = model.removal,
              removal.action == expectedAction, expectedAction != .unavailable else {
            removalError = "This model changed. Reopen the list and try again."
            return
        }
        let requestID = UUID().uuidString.lowercased()
        removalRequestID = requestID; removingModelID = id; removalAction = expectedAction; removalError = nil
        state = "removing"; message = "Removing model…"
        if !send(["command": "remove_model", "model_id": id, "request_id": requestID, "action": expectedAction.rawValue]) {
            removalRequestID = nil; removingModelID = nil; removalAction = nil
            removalError = "Could not remove this model. Reopen the app and try again."
        }
    }

    private func clearBrowserRequests(preservingCatalog: Bool = false) {
        if !preservingCatalog {
            catalogRequestID = nil; catalogFamilyID = nil; catalog = nil; catalogLoading = false; catalogError = nil; pendingCatalogOffset = nil
        }
        activeInstallRequestID = nil; catalogInstallation = nil; catalogInstallMessage = nil; catalogInstallFailed = false
        removalRequestID = nil; removingModelID = nil; removalAction = nil; removalError = nil
        beginnerRequestID = nil; beginnerChoicesLoading = false; beginnerReport = nil
        if beginnerInstallRequestID != nil { beginnerInstallState = "cancelled" }
        beginnerInstallRequestID = nil; beginnerCancelPending = false
        beginnerRunRequestID = nil; beginnerRunBackup = nil
    }

    func generate() {
        let text = draft
        guard canSendMessage, mode == .chat else { return }
        attachmentSelection = UUID()
        let image = conversationImage ?? draftImage
        if image != nil && !supportsImages { errorMessage = "The running model does not support image attachments."; return }
        errorMessage = nil
        let entry = ChatMessage(text: text, isUser: true, image: conversationImage == nil ? draftImage : nil)
        var payload: [String: Any] = ["command": "generate", "text": text,
                                      "request_id": entry.id.uuidString.lowercased()]
        if let image = image {
            imageProgress = "Preparing image…"
            do {
                guard let storage = attachmentStaging else { throw ImageAttachmentError.unavailable }
                payload["image"] = try storage.stage(image)
            } catch { imageProgress = ""; imageError(error); return }
        }
        state = "generating"; message = "Generating…"; finishReason = ""; replyHasNoAnswer = false
        playgroundGenerationProgress = nil
        if send(payload) {
            messages.append(entry)
            pendingMessageID = entry.id
            draft = ""
            draftImage = nil
        } else {
            attachmentStaging?.clear()
            imageProgress = ""
        }
    }

    var parsedDecisionAnswers: [String] {
        decisionAnswers.components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
    }

    var decisionValidation: String? {
        let answers = parsedDecisionAnswers
        if attachmentLoading { return "Wait for the image to load." }
        if decisionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !(decisionModel && supportsImages && decisionImage != nil) {
            return decisionModel && supportsImages ? "Enter text or attach an image to evaluate." : "Enter text to evaluate."
        }
        if decisionQuestion.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "Enter a question." }
        if !(2...16).contains(answers.count) { return "Enter between 2 and 16 answers." }
        if answers.contains(where: { $0.isEmpty }) { return "Each answer must have a label." }
        if Set(answers.map { $0.lowercased() }).count != answers.count { return "Use distinct answers." }
        return nil
    }

    func decide() {
        guard modelReady, mode == .decision else { return }
        if let validation = decisionValidation { errorMessage = validation; return }
        let answers = parsedDecisionAnswers
        attachmentSelection = UUID()
        errorMessage = nil
        clearDecision()
        let identifier = UUID()
        var payload: [String: Any] = ["command": "decide", "text": decisionText,
                                      "question": decisionQuestion, "answers": answers,
                                      "request_id": identifier.uuidString.lowercased()]
        if let image = decisionImage {
            guard decisionModel && supportsImages else {
                clearDecisionAttachment()
                errorMessage = "The running model does not support images in Decision mode."
                return
            }
            do {
                guard let storage = attachmentStaging else { throw ImageAttachmentError.unavailable }
                payload["image"] = try storage.stage(image)
                imageProgress = "Preparing image…"
            } catch { clearDecisionAttachment(); imageError(error); return }
        }
        state = "deciding"; message = "Deciding…"
        if send(payload) {
            pendingDecisionAnswers = answers
            pendingDecisionID = identifier
        } else {
            clearDecisionAttachment()
        }
    }

    func clearDecision() {
        decisionResult = nil
        pendingDecisionAnswers = nil
        pendingDecisionID = nil
    }

    private func clearDecisionAttachment() {
        decisionImage = nil
        if mode == .decision {
            attachmentSelection = UUID()
            attachmentLoading = false
            imageProgress = ""
            attachmentStaging?.clear()
        }
    }

    private func stopAfterInvalidDecision() {
        state = "stopping"; message = "Stopping…"
        send(["command": "stop"])
    }

    func reset() {
        guard !busy else { return }
        errorMessage = nil
        if send(["command": "reset"]) { clearConversation(); clearDecision(); lastRequestMetrics = nil; draft = "" }
    }

    func stop() {
        let preserveCatalog = catalogInstallation != nil && catalogRequestID != nil
        let browsingFamilyID = catalogFamilyID
        if let model = models.first(where: { $0.id == modelControlID }) {
            stoppedModel = (model.id, loadedMode ?? mode)
        }
        errorMessage = nil
        clearInstallSupport()
        if state == "installing" { endInstallProgress("cancelled") }
        clearBrowserRequests(preservingCatalog: preserveCatalog)
        discardPendingMessage()
        clearConversation()
        clearDecision()
        supportsImages = false
        imageVerification = "unverified"
        state = "stopping"; message = "Stopping…"
        if preserveCatalog { send(["command": "stop", "preserve_catalog": true]) }
        else if send(["command": "stop"]), let familyID = browsingFamilyID {
            requestModelCatalog(familyID: familyID)
        }
    }

    func resetInstallProgress(kind: String) {
        guard state != "installing" else { return }
        clearInstallSupport()
        installRetryRequest = nil
        downloadProgress = InstallProgress(state: kind == "local" ? "skipped" : "waiting")
        conversionProgress = InstallProgress()
    }

    private func clearInstallSupport() {
        installErrorMessage = nil
        installSuccessMessage = nil
        pendingSupportRequestID = nil
        activeSourceCheckRequestID = nil
        installSupportReport = nil
        installSupportIsPreview = false
    }

    func clearInstallFeedback() {
        guard !busy else { return }
        clearInstallSupport()
        installRetryRequest = nil
    }

    var canRetryInstallation: Bool {
        guard !busy, installErrorMessage != nil, let request = installRetryRequest else { return false }
        switch request {
        case .source: return true
        case .catalog(let requestID, let id):
            return catalogRequestID == requestID && catalog?.status == .ready &&
                catalog?.items.contains(where: { $0.id == id && $0.downloadable &&
                    !catalogItemIsDownloaded($0, artifactMode: $0.installationMode) }) == true
        }
    }

    func retryInstallation() {
        guard canRetryInstallation, let request = installRetryRequest else { return }
        switch request {
        case .source(let source, let kind, let artifactMode):
            install(source: source, kind: kind, artifactMode: artifactMode)
        case .catalog(_, let id): installCatalogItem(id: id)
        }
    }

    func requestModelFamilies() { send(["command": "support"]) }

    private func endInstallProgress(_ state: String) {
        if ["waiting", "running"].contains(downloadProgress.state) { downloadProgress.state = state }
        if ["waiting", "running"].contains(conversionProgress.state) { conversionProgress.state = state }
        if let installation = catalogInstallation, var progress = catalogDownloadProgress[installation.progressKey] {
            if ["waiting", "running"].contains(progress.state) { progress.state = state }
            catalogDownloadProgress[installation.progressKey] = progress
        }
    }

    private func discardPendingMessage() {
        imageProgress = ""
        playgroundGenerationProgress = nil
        attachmentStaging?.clear()
        guard let id = pendingMessageID else { return }
        if let entry = messages.first(where: { $0.id == id }) { draft = entry.text; draftImage = entry.image }
        messages.removeAll { $0.id == id }
        pendingMessageID = nil
    }

    private func clearConversation() {
        clearDecisionAttachment()
        messages.removeAll(); pendingMessageID = nil
        finishReason = ""; replyHasNoAnswer = false; inputSpeed = nil; outputSpeed = nil
        playgroundGenerationProgress = nil; activeGenerationSlots.removeAll()
        generationDecodeWindow = GenerationDecodeWindow()
        firstTokenSeconds = nil; generationSeconds = nil; reusedInputTokens = nil
        inputTokens = 0; outputTokens = 0
        draftImage = nil; conversationImage = nil; imageProgress = ""
        attachmentLoading = false
        attachmentSelection = UUID()
        attachmentStaging?.clear()
    }

    func shutdown() {
        shuttingDown = true
        stopObservingSystemSleep()
        desktopConnections.shutdown()
        openWorkerConnection.shutdown()
#if STARK_CONNECTION_VALIDATION
        ConnectionPrivacyAudit.finish()
#endif
        gpuMemoryBytes = nil
        clearInstallSupport()
        clearBrowserRequests()
        modelFamilies = nil
        output?.readabilityHandler = nil
        send(["command": "quit"])
        try? input?.close()
        if let child = process, child.isRunning {
            let deadline = Date().addingTimeInterval(5)
            while child.isRunning && Date() < deadline { Thread.sleep(forTimeInterval: 0.02) }
            if child.isRunning { child.terminate() }
        }
        process = nil
        clearConversation()
        clearDecision()
        supportsImages = false
        imageVerification = "unverified"
        attachmentStaging = nil
    }
}

struct StatusLine: View {
    @ObservedObject var engine: EngineController
    var body: some View {
        HStack(spacing: 7) {
            Circle().fill(engine.statusColor).frame(width: 7, height: 7)
            Text(engine.statusMessage).font(.callout).lineLimit(3).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            if engine.busy { ProgressView().controlSize(.small) }
        }.accessibilityElement(children: .combine)
    }
}

struct ModelMetricsView: View {
    @ObservedObject var engine: EngineController
    var body: some View {
        Group {
            if engine.usesGenerationSlotTable { generationSlotTable }
            else if engine.showsDecisionMetrics { decision }
            else { generation }
        }
        .padding(12)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }

    private var decision: some View {
        let metrics = engine.lastRequestMetrics
        return VStack(alignment: .leading, spacing: 8) {
            Text("Last request").font(.caption.weight(.medium))
            HStack(alignment: .top, spacing: 12) {
                metric("Response time", metrics.map { RequestMetrics.duration($0.responseSeconds) })
                metric("Input tokens", metrics?.inputTokens.formatted())
                switch metrics?.work {
                case .questions(let count):
                    metric("Questions scored", count.formatted())
                case .outputTokens(let count):
                    metric("Output tokens", count.formatted())
                case nil:
                    metric(engine.mode == .decision || engine.selectedDecisionOnly ? "Questions scored" : "Output tokens", nil)
                }
            }
        }
        .help("The last completed request from the Playground or a connected application. Response time includes preparation, inference and any API queue wait. For scored requests, input tokens are summed across all questions.")
    }

    private var generation: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                metric("Input", engine.readoutInputSpeed.map { String(format: "%.1f", $0) }, unit: "tok/s")
                Divider().frame(height: 40)
                metric("Output", engine.readoutOutputSpeed.map { String(format: "%.1f", $0) }, unit: "tok/s")
            }
            // Every row is always present, so the panel keeps its size as requests start and finish.
            VStack(alignment: .leading, spacing: 4) {
                detail("First token", engine.readoutFirstToken.map(GenerationTimingProgress.duration))
                detail("Prompt tokens", engine.readoutPrompt)
                TimelineView(.animation(minimumInterval: 0.5, paused: !engine.readoutIsLive)) { timeline in
                    let time = engine.readoutTime(at: timeline.date)
                    // An overlay keeps the bar from changing the row's height.
                    detail("Time", time?.detail).frame(maxWidth: .infinity, alignment: .leading)
                        .overlay(alignment: .trailing) {
                            if let fraction = time?.fraction {
                                ProgressView(value: fraction).progressViewStyle(.linear).frame(width: 90)
                            }
                        }
                }
            }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
        .help("The running request, or else the last one, from the Playground or a connected application. Input uses time to first token, including setup. Output measures subsequent sampled tokens. While a request runs, Time compares elapsed time with an estimate that adjusts as tokens arrive. A dash means no measurement is available.")
    }

    private var generationSlotTable: some View {
        TimelineView(.animation(minimumInterval: 0.5)) { timeline in
            let decodeRate = engine.totalDecodeRate(at: ProcessInfo.processInfo.systemUptime)
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 16) {
                    metric("Active slots", engine.activeGenerationSlots.count.formatted())
                    metric("Total decode", decodeRate?.formatted(.number.precision(.fractionLength(1))), unit: "tok/s")
                }
                if engine.activeGenerationSlots.count > 6 {
                    ScrollView { generationSlotGrid(at: timeline.date) }.frame(height: 260)
                } else {
                    generationSlotGrid(at: timeline.date)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Active generation slots")
        .help("Total decode counts tokens sampled after the first across all slots over the last five seconds. Each row shows an active request. Input uses time to first token, including setup. Output measures subsequent sampled tokens. Time shows elapsed time and an estimate when available.")
    }

    private func generationSlotGrid(at now: Date) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 4) {
            GridRow(alignment: .top) {
                Text("Slot").gridColumnAlignment(.leading)
                Text("Input\ntok/s").fixedSize(horizontal: false, vertical: true)
                Text("Output\ntok/s").fixedSize(horizontal: false, vertical: true)
                Text("First token")
                Text("Prompt tokens")
                Text("Time")
            }
            .fontWeight(.medium)
            .foregroundStyle(.secondary)
            Divider().gridCellUnsizedAxes(.horizontal)
            ForEach(engine.activeGenerationSlots) { slot in
                let progress = slot.progress
                let time = progress?.time(at: now)
                GridRow(alignment: .center) {
                    Text(slot.slot.formatted()).frame(width: 25, alignment: .leading)
                        .accessibilityLabel("Slot \(slot.slot)")
                    slotValue(progress?.inputSpeed.map { String(format: "%.1f", $0) }, width: 47)
                    slotValue(progress?.outputSpeed.map { String(format: "%.1f", $0) }, width: 47)
                    slotValue(progress?.firstTokenSeconds.map(GenerationTimingProgress.duration), width: 54)
                    slotValue(progress?.promptDetail?.replacingOccurrences(of: " (", with: "\n("), width: 83)
                    VStack(alignment: .trailing, spacing: 2) {
                        slotValue(time?.detail, width: 110)
                        if let fraction = time?.fraction {
                            ProgressView(value: fraction).progressViewStyle(.linear).frame(width: 65)
                                .accessibilityHidden(true)
                        }
                    }.frame(height: 36)
                }
                .monospacedDigit()
            }
        }
        .font(.caption)
        .multilineTextAlignment(.trailing)
    }

    private func slotValue(_ value: String?, width: CGFloat) -> some View {
        Text(value ?? "—").lineLimit(2).frame(width: width, alignment: .trailing)
    }

    private func detail(_ title: String, _ value: String?) -> some View {
        Text(title + ": " + (value ?? "—"))
    }
    private func metric(_ title: String, _ value: String?, unit: String? = nil) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(value ?? "—").font(.title3.monospacedDigit().weight(.medium))
                if let unit { Text(unit).font(.caption).foregroundStyle(.secondary) }
            }
        }.frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .combine)
    }
}

struct ModelQuantizationCaption: View {
    let name: String

    var body: some View {
        Text(name).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}

struct RunningModelLabel: View {
    @ObservedObject var engine: EngineController
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(engine.headerModel?.displayName ?? engine.activeName)
                .lineLimit(1).truncationMode(.middle)
            if let subtitle = engine.headerModelSubtitle {
                ModelQuantizationCaption(name: subtitle)
            }
        }
        .accessibilityElement(children: .combine)
        .help(engine.activeVersionDetails)
    }
}

struct MenuView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var updater: AppUpdateController
    let manage: () -> Void
    let console: () -> Void
    let connection: () -> Void
    var metricsLayoutChanged: () -> Void = {}
    var settings: () -> Void = {}

    private var statusLabel: String {
        if engine.busy { return "Working" }
        if !engine.loadedID.isEmpty { return engine.state == "generating" ? "Generating" : "Running" }
        return "Idle"
    }
    private var statusColor: Color {
        if engine.busy { return .orange }
        return engine.loadedID.isEmpty ? .secondary : .green
    }
    private var modelName: String { engine.headerModel?.displayName ?? engine.activeName }
    private var modelLoaded: Bool { !engine.loadedID.isEmpty || engine.busy }
    private var startStopTitle: String { modelLoaded ? "Stop model" : "Start model" }

    @ViewBuilder private var metricsRow: some View {
        TimelineView(.animation(minimumInterval: 0.5, paused: !engine.readoutIsLive)) { timeline in
            let time = engine.readoutTime(at: timeline.date)?.detail
                .replacingOccurrences(of: " of ~", with: " of ")
            let parts = [
                engine.readoutInputSpeed.map { Self.rate($0) + " tok/s in" },
                engine.readoutOutputSpeed.map { Self.rate($0) + " tok/s out" },
                time
            ].compactMap { $0 }
            Text(parts.isEmpty
                 ? (engine.state == "loading" ? "Starting…" : (modelLoaded ? "Ready" : "Stopped"))
                 : parts.joined(separator: " · "))
                .font(.system(size: 10)).monospacedDigit().foregroundStyle(.secondary)
                .lineLimit(1).truncationMode(.tail)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityLabel("Model speed and time")
        }
    }

    private static func rate(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0)))
    }

    private var modelCard: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button(action: manage) {
                VStack(alignment: .leading, spacing: 0) {
                    Text(modelName).font(.system(size: 12.5, weight: .semibold))
                        .lineLimit(1).truncationMode(.middle)
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        if let display = engine.headerModel?.display,
                           let quantization = display.quantizationName ?? display.quantization {
                            ModelQuantizationCaption(name: quantization)
                        }
                        Spacer(minLength: 0)
                        if let bytes = engine.headerModel?.display?.weightBytes {
                            Text(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file))
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary).lineLimit(1)
                        }
                    }
                    HStack(spacing: 7) {
                        Text("Memory").font(.system(size: 10)).foregroundStyle(.secondary)
                        GeometryReader { proxy in
                            ZStack(alignment: .leading) {
                                Capsule().fill(.quaternary)
                                if let fraction = engine.gpuMemoryFraction {
                                    Capsule().fill(engine.gpuMemoryColor)
                                        .frame(width: proxy.size.width * min(max(fraction, 0), 1))
                                }
                            }.frame(maxHeight: .infinity)
                        }.frame(height: 4)
                        Text(engine.gpuMemoryCompactText).font(.system(size: 10))
                            .monospacedDigit().foregroundStyle(.secondary)
                    }.padding(.top, 7).help(engine.gpuMemoryHelp)
                    metricsRow.padding(.top, 4)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Open Models")
            Divider().padding(.top, 8)
            HStack(spacing: 6) {
                Button(startStopTitle) {
                    if modelLoaded { engine.stop() } else { engine.startModel() }
                }
                .controlSize(.small)
                .disabled(modelLoaded ? !engine.canStopCurrentModel : !engine.canStartModel)
                .help(modelLoaded ? "Stop the running model" : (engine.startableModel.map {
                    $0.isAvailable ? "Start " + $0.displayName : "This model is unavailable in this Stark build."
                } ?? "Choose a model first"))
                Spacer(minLength: 0)
                Button("Change…", action: manage).controlSize(.small).buttonStyle(.plain)
                    .foregroundStyle(.secondary)
            }.padding(.top, 8)
        }
        .padding(10)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(.quaternary, lineWidth: 1))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 9) {
                if let art = Bundle.main.url(forResource: "Stark", withExtension: "jpg"), let image = NSImage(contentsOf: art) {
                    Image(nsImage: image).resizable().scaledToFill().frame(width: 30, height: 30)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text("Stark").font(.system(size: 14, weight: .semibold))
                    Text("Local inference").font(.system(size: 10.5)).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                HStack(spacing: 5) {
                    Circle().fill(statusColor).frame(width: 6, height: 6)
                    Text(statusLabel).font(.system(size: 10.5, weight: .semibold))
                }
                .foregroundStyle(statusColor)
                .accessibilityElement(children: .combine)
            }
            modelCard
            if let error = engine.errorMessage {
                Text(error).font(.caption).foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true).lineLimit(2)
            }
            Button(action: manage) {
                Label("Manage models", systemImage: "square.stack.3d.up")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            HStack(spacing: 7) {
                Button(action: console) { Label("Open Playground", systemImage: "play.rectangle").frame(maxWidth: .infinity) }
                Button(action: connection) { Label("Connect a harness", systemImage: "link").frame(maxWidth: .infinity) }
            }.controlSize(.small)
            Divider()
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("HARNESSES").font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .tracking(0.8).foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                    Button("Manage", action: connection).controlSize(.mini).buttonStyle(.plain)
                        .foregroundStyle(.secondary)
                }.padding(.horizontal, 2)
                HarnessListView(engine: engine, open: connection, changed: metricsLayoutChanged)
            }
            Divider()
            HStack(spacing: 8) {
                Button(action: settings) { Image(systemName: "gearshape") }
                    .buttonStyle(.plain).foregroundStyle(.secondary)
                    .help("Settings").accessibilityLabel("Settings")
                Text(updater.versionLabel).font(.caption2).foregroundStyle(.secondary)
                Button(updater.actionTitle, action: updater.performAction)
                    .buttonStyle(.link).font(.caption2).disabled(updater.busy)
                if updater.busy { ProgressView().controlSize(.mini) }
                Spacer(minLength: 0)
                Button("Quit") { NSApplication.shared.terminate(nil) }.buttonStyle(.link).font(.caption2)
            }
        }
        .padding(14)
        .frame(width: 358)
        .onChange(of: engine.showsDecisionMetrics) { metricsLayoutChanged() }
    }
}

struct HarnessListView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject private var openWork: OpenWorkConnectionController
    @ObservedObject private var openCode: OpenCodeConnectionController
    @ObservedObject private var openWorker: OpenWorkerConnectionController
    @ObservedObject private var pi: PiConnectionController
    let open: () -> Void
    var changed: () -> Void = {}

    init(engine: EngineController, open: @escaping () -> Void, changed: @escaping () -> Void = {}) {
        self.engine = engine
        self.open = open
        self.changed = changed
        _openWork = ObservedObject(wrappedValue: engine.desktopConnections.openWork)
        _openCode = ObservedObject(wrappedValue: engine.desktopConnections.openCode)
        _openWorker = ObservedObject(wrappedValue: engine.openWorkerConnection)
        _pi = ObservedObject(wrappedValue: engine.piConnection)
    }

    private struct Row: Identifiable {
        let id: String
        let name: String
        let state: String
        let active: Bool
    }

    private var rows: [Row] {
        var result: [Row] = []
        if openWork.approved {
            result.append(Row(id: "openwork", name: "OpenWork",
                              state: openWork.busy ? "Working…" : "Connected", active: true))
        }
        if openCode.approved {
            result.append(Row(id: "opencode", name: "OpenCode Desktop",
                              state: openCode.busy ? "Working…" : "Connected", active: true))
        }
        if openWorker.approved {
            result.append(Row(id: "openworker", name: "OpenWorker",
                              state: openWorker.busy ? "Working…" : "Connected", active: true))
        }
        if pi.hasSavedProfile {
            result.append(Row(id: "pi", name: "Pi",
                              state: pi.busy ? "Working…" : "Connected", active: true))
        }
        return result
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if rows.isEmpty {
                Text("No harnesses connected yet.")
                    .font(.caption).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, 8).padding(.vertical, 6)
            } else {
                ForEach(rows) { row in
                    Button(action: open) {
                        HStack(spacing: 8) {
                            Circle().fill(row.active ? Color.green : Color.secondary)
                                .frame(width: 6, height: 6)
                            Text(row.name).font(.system(size: 12))
                            Spacer(minLength: 0)
                            Text(row.state).font(.system(size: 10.5)).foregroundStyle(.secondary)
                        }
                        .padding(.horizontal, 8).padding(.vertical, 5)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(row.name + ", " + row.state)
                }
            }
        }
        .onChange(of: openCode.approved) { changed() }
        .onChange(of: openWork.approved) { changed() }
    }
}

struct InstallStageView: View {
    let title: String
    let phase: String
    let progress: InstallProgress
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(title).font(.callout.weight(.medium))
                Spacer()
                Text(progress.detail(for: phase)).font(.caption.monospacedDigit())
                    .foregroundStyle(progress.state == "failed" ? Color.red : .secondary)
            }
            if progress.showsProgressBar {
                ProgressView(value: progress.fraction)
                    .progressViewStyle(.linear)
                    .tint(progress.state == "failed" ? .red : .accentColor)
                    .accessibilityLabel("\(title) progress")
                    .accessibilityValue(progress.detail(for: phase))
            }
            if let total = progress.totalBytes, total > 0 {
                Text("\(bytes(progress.completedBytes)) of \(bytes(total))")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
            }
            if phase == "download", let received = progress.transferredBytes, progress.totalBytes != nil {
                Text("\(bytes(received)) received over network")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
    }
    private func bytes(_ count: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: count, countStyle: .file)
    }
}

struct CatalogQuantizationPicker: View {
    let choices: [CatalogQuantizationFilter]
    @Binding var selection: CatalogQuantizationFilter
    var items: [FamilyModelCatalog.Item] = []

    private var picker: some View {
        Picker("Quantization", selection: $selection) {
            ForEach(choices, id: \.self) { choice in Text(choice.title(in: items)).tag(choice) }
        }.labelsHidden().accessibilityLabel("Model quantization")
    }

    var body: some View {
        // A segmented control's minimum width includes every full label. Keep
        // that intrinsic width from expanding the fixed-size Manage Models view.
        ViewThatFits(in: .horizontal) {
            picker.pickerStyle(.segmented).fixedSize(horizontal: true, vertical: false)
            picker.pickerStyle(.menu).frame(minWidth: 0, maxWidth: .infinity)
                .help(selection.title(in: items))
        }
    }
}

struct ModelsView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var navigation: ModelManagementState
    let onDone: () -> Void
    let onRun: (String) -> Void
    var guidedSetup: () -> Void = {}
    var initialMode: StarkInterfaceMode = .advanced
    @State private var selectedFamily: ModelsInventory.Family?
    @State private var removalConfirmation: ModelRemovalConfirmation?
    @State private var universalQuery = ""
    @State private var universalSearchPending = false
    @State private var universalSearchGeneration = 0
    @State private var catalogQuery = ""
    @State private var catalogQuantization = CatalogQuantizationFilter.all
    @State private var savedSort = ModelBrowserPreferences.load(.saved)
    @State private var familiesSort = ModelBrowserPreferences.load(.families)
    @State private var catalogSort = ModelBrowserPreferences.load(.catalog)
    @State private var hideUnsupported = ModelBrowserPreferences.hidesUnsupported()
    @State private var mode = StarkInterfaceMode.advanced
    @State private var beginnerQuery = ""
    @State private var beginnerFilter = "all"
    @State private var beginnerSelection: String?
    @State private var advancedFilter = "all"
    @State private var inspectedModelID: String?
    @FocusState private var searchFocused: Bool

    init(engine: EngineController, navigation: ModelManagementState,
         onDone: @escaping () -> Void, onRun: @escaping (String) -> Void,
         guidedSetup: @escaping () -> Void = {}, initialMode: StarkInterfaceMode = .advanced) {
        _engine = ObservedObject(wrappedValue: engine)
        _navigation = ObservedObject(wrappedValue: navigation)
        self.onDone = onDone
        self.onRun = onRun
        self.guidedSetup = guidedSetup
        self.initialMode = initialMode
        _mode = State(initialValue: initialMode)
    }

    private var inventory: ModelsInventory {
        ModelsInventory(models: engine.models, loadedID: engine.modelControlID, registry: engine.modelFamilies,
                        query: selectedFamily == nil ? universalQuery : "", sort: savedSort)
    }

    private var browserScope: ModelBrowserScope {
        selectedFamily != nil ? .catalog : (navigation.tab == .installed ? .saved : .families)
    }

    private var catalogItems: [FamilyModelCatalog.Item] {
        guard let family = selectedFamily, let catalog = engine.catalog,
              catalog.familyID == family.id, catalog.status == .ready else { return [] }
        return CatalogBrowserInventory.listed(catalog.items, hidingUnsupported: hideUnsupported)
    }

    private var quantizationTabs: [CatalogQuantizationFilter] {
        CatalogQuantizationFilter.tabs(for: catalogItems)
    }

    private var quantizationBinding: Binding<CatalogQuantizationFilter> {
        Binding(get: { catalogQuantization.resolved(for: catalogItems) }, set: { catalogQuantization = $0 })
    }

    private var searchPrompt: String {
        switch browserScope {
        case .saved, .families: return "Search installed models and the model catalog"
        case .catalog: return "Search models, sizes or quantizations"
        }
    }

    private var queryBinding: Binding<String> {
        selectedFamily == nil
            ? Binding(get: { universalQuery }, set: { universalQuery = $0 })
            : $catalogQuery
    }

    private var hasUniversalSearch: Bool {
        selectedFamily == nil && !universalQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var sortBinding: Binding<ModelBrowserSort> {
        let scope = browserScope
        return Binding(get: {
            switch scope { case .saved: return savedSort; case .families: return familiesSort; case .catalog: return catalogSort }
        }, set: { order in
            switch scope { case .saved: savedSort = order; case .families: familiesSort = order; case .catalog: catalogSort = order }
            ModelBrowserPreferences.save(order, for: scope)
        })
    }

    private func visibleFamilies(_ families: [ModelsInventory.Family]) -> [ModelsInventory.Family] {
        families.filter { ModelBrowserSearch.matches("", fields: [$0.name, $0.id]) }.sorted {
            familiesSort.precedes($0.name, id: $0.id, size: nil, $1.name, id: $1.id, size: nil)
        }
    }

    private func updateUniversalSearch(_ query: String) {
        universalSearchGeneration &+= 1
        let generation = universalSearchGeneration
        engine.cancelUniversalModelSearch()
        guard navigation.tab != .installModel else {
            universalSearchPending = false
            return
        }
        let value = query.trimmingCharacters(in: .whitespacesAndNewlines)
        universalSearchPending = !value.isEmpty
        guard !value.isEmpty else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
            guard generation == universalSearchGeneration else { return }
            universalSearchPending = false
            engine.requestUniversalModelSearch(query: value)
        }
    }

    var body: some View {
        // Build once per render; the list accesses several inventory projections.
        let inventory = self.inventory
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                if let family = selectedFamily {
                    Button { leaveFamily() } label: { Label("Back", systemImage: "chevron.left") }.buttonStyle(.link)
                    Text(family.name).font(.title2.weight(.semibold))
                } else { Text("Models").font(.title2.weight(.semibold)) }
                Spacer(minLength: 0)
                Picker("Mode", selection: $mode) {
                    ForEach(StarkInterfaceMode.allCases) { Text($0.title).tag($0) }
                }.pickerStyle(.segmented).labelsHidden().frame(width: 180)
                    .accessibilityLabel("Beginner or Advanced models")
                if mode == .advanced {
                    Button { navigation.tab = .installModel } label: {
                        Label("Add model", systemImage: "plus")
                    }.buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                }
            }
            if mode == .beginner {
                beginnerBody
            } else {
            HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 10) {
            Picker("Models", selection: $navigation.tab) {
                ForEach(ModelsSheetTab.allCases, id: \.self) { choice in
                    Text(choice.title(modelCount: engine.models.count)).tag(choice)
                }
            }.pickerStyle(.segmented).labelsHidden().controlSize(.small)
            if navigation.tab == .installModel {
                InstallView(engine: engine, kind: $navigation.installKind, source: $navigation.installSource,
                            visionConversion: $navigation.visionConversion)
            } else {
                if selectedFamily != nil {
                    CatalogQuantizationPicker(choices: quantizationTabs, selection: quantizationBinding, items: catalogItems)
                }
                GeometryReader { proxy in
                    HStack(spacing: 10) {
                        Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                        TextField(searchPrompt, text: queryBinding).textFieldStyle(.roundedBorder)
                            .focused($searchFocused)
                            .onSubmit {}
                            .accessibilityLabel(searchPrompt)
                        if !queryBinding.wrappedValue.isEmpty {
                            Button { queryBinding.wrappedValue = "" } label: { Image(systemName: "xmark.circle.fill") }
                                .buttonStyle(.plain).foregroundStyle(.secondary).help("Clear search").accessibilityLabel("Clear search")
                        }
                        if !hasUniversalSearch && (navigation.tab != .topModels || selectedFamily != nil) {
                            Picker("Sort", selection: sortBinding) {
                                ForEach(browserScope.sorts, id: \.self) { Text($0.title).tag($0) }
                            }.labelsHidden().frame(width: 178).accessibilityLabel("Sort models")
                        }
                    }
                    // TextField's placeholder sets a large minimum width. Clamp
                    // the row to the width it is given so it can never stretch
                    // the window past its frame.
                    .frame(width: proxy.size.width)
                }
                .frame(height: 24)
                if navigation.tab == .installed {
                    HStack(spacing: 5) {
                        advancedFilterChip("All", value: "all")
                        advancedFilterChip("Installed", value: "installed")
                        advancedFilterChip("Text", value: "text")
                        advancedFilterChip("Vision", value: "vision")
                        advancedFilterChip("Decision", value: "decision")
                        advancedFilterChip("Tools", value: "tools")
                    }
                }
                if hasUniversalSearch {
                    Text("Results from your installed models and a bounded Hugging Face catalog search.")
                        .font(.caption).foregroundStyle(.secondary)
                } else if selectedFamily == nil && navigation.tab == .download {
                    Label("Scroll to browse all model families", systemImage: "arrow.down")
                        .font(.caption).foregroundStyle(.secondary)
                } else if selectedFamily != nil {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        if catalogSort.isRating {
                            HStack(spacing: 4) {
                                Text("Models that fit this Mac come first, ranked by the llmbench coding score. Quantized versions show their original model's score.")
                                    .fixedSize(horizontal: false, vertical: true)
                                Link("About scores", destination: URL(string: "https://llmbench.site/summary/")!).fixedSize()
                            }.font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer(minLength: 0)
                        Toggle("Hide Unsupported", isOn: $hideUnsupported).toggleStyle(.checkbox).fixedSize()
                            .help("Hides models in a format Stark cannot import and models marked Unavailable")
                    }
                }
                ScrollView {
                    if hasUniversalSearch { universalSearchContent(inventory) }
                    else if let family = selectedFamily { catalogContent(family) }
                    else if navigation.tab == .topModels { topModelsContent(inventory.families) }
                    else if navigation.tab == .installed {
                        let active = inventory.runningGroup.flatMap(filteredGroup)
                        let others = inventory.otherGroups.compactMap(filteredGroup)
                        if engine.models.isEmpty { emptyState(navigation.tab) }
                        else if active == nil && others.isEmpty { noSearchResults("No matching models") }
                        else {
                            LazyVStack(alignment: .leading, spacing: 4) {
                                if let active {
                                    Text(engine.state == "loading" ? "Starting" : (engine.state == "stopping" ? "Stopping" : "Running"))
                                        .font(.caption.weight(.semibold)).foregroundStyle(.secondary).padding(.bottom, 4)
                                    modelGroup(active)
                                    if !others.isEmpty {
                                        Divider().padding(.vertical, 10)
                                        Text("Other models").font(.caption.weight(.semibold)).foregroundStyle(.secondary).padding(.bottom, 4)
                                    }
                                }
                                ForEach(others) { group in modelGroup(group) }
                            }
                        }
                    } else if let families = inventory.families {
                        if families.isEmpty { emptyState(navigation.tab) }
                        else if visibleFamilies(families).isEmpty { noSearchResults("No matching families") }
                        else { LazyVStack(spacing: 4) {
                            ForEach(visibleFamilies(families)) { family in
                                Button {
                                    selectedFamily = family; catalogQuery = ""; catalogQuantization = .all
                                    engine.requestModelCatalog(familyID: family.id)
                                } label: {
                                    HStack {
                                        Text(family.name).font(.callout.weight(.medium))
                                        Spacer(minLength: 0)
                                        Image(systemName: "chevron.right").font(.caption).foregroundStyle(.secondary)
                                    }.frame(maxWidth: .infinity, minHeight: 28, alignment: .leading)
                                    .padding(.horizontal, 12)
                                    .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 7))
                                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(.quaternary, lineWidth: 1))
                                }.buttonStyle(.plain).accessibilityLabel("Browse \(family.name) models")
                            }
                        } }
                    } else {
                        Text("Available families will appear when Stark is ready.")
                            .foregroundStyle(.secondary).frame(maxWidth: .infinity, minHeight: 300)
                    }
                }.scrollIndicators(.visible)
                    .padding(10)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color(nsColor: .separatorColor), lineWidth: 1))
            }
            if let installation = engine.catalogInstallation {
                VStack(alignment: .leading, spacing: 9) {
                    HStack {
                        Text(installation.name).font(.callout.weight(.medium))
                        Spacer(minLength: 0)
                        Button("Stop", action: engine.stop).controlSize(.small)
                    }
                    Text(engine.message).font(.caption).foregroundStyle(.secondary).lineLimit(3)
                    InstallStageView(title: "Download", phase: "download", progress: engine.downloadProgress)
                    InstallStageView(title: "Prepare model", phase: "conversion", progress: engine.conversionProgress)
                }.padding(12).background(.quaternary.opacity(0.2), in: RoundedRectangle(cornerRadius: 10))
            } else if let result = engine.catalogInstallMessage {
                Text(result).font(.caption).foregroundStyle(engine.catalogInstallFailed ? Color.red : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let error = engine.removalError { Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            if navigation.tab != .installModel && engine.catalogInstallation == nil {
                if engine.busy || engine.state == "error" { StatusLine(engine: engine) }
                if let error = engine.errorMessage {
                    Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
                }
                if engine.state == "installing" {
                    HStack {
                        Button("Show Installation Progress") { navigation.tab = .installModel }
                        Spacer()
                        Button("Cancel Installation", action: engine.stop)
                    }
                }
            }
            HStack {
                if navigation.tab == .installModel && engine.state == "installing" && engine.catalogInstallation == nil {
                    Button("Cancel Installation", action: engine.stop)
                } else if navigation.tab == .installModel && engine.state == "checking" {
                    Button("Cancel Check", action: engine.cancelSourceCheck)
                }
                if engine.canRetryInstallation {
                    Button("Retry", action: engine.retryInstallation)
                }
                Spacer()
                Button("Done", action: onDone)
                    .keyboardShortcut(navigation.tab == .installModel || searchFocused ? nil : .defaultAction)
                if navigation.tab == .installModel {
                    Button(engine.state == "checking" ? "Checking…" : "Check Compatibility") {
                        engine.checkSource(
                            source: navigation.installSource,
                            kind: navigation.installKind,
                            artifactMode: navigation.visionConversion ? "vision-language" : nil
                        )
                    }.disabled(
                        navigation.installSource.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                        engine.busy
                    )
                    Button("Install") {
                        engine.install(source: navigation.installSource.trimmingCharacters(in: .whitespacesAndNewlines),
                                       kind: navigation.installKind, artifactMode: navigation.visionConversion ? "vision-language" : nil)
                    }.buttonStyle(.borderedProminent)
                        .disabled(
                            navigation.installSource.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                            !engine.canInstallSource
                        )
                        .keyboardShortcut(.defaultAction)
                }
            }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
            Rectangle().fill(StarkTheme.hairline).frame(width: 1)
            advancedInspector.frame(width: 300)
            }
            }
        }.padding(24).frame(width: 820, height: 610).background(StarkTheme.bg)
            .onAppear { selectedFamily = nil; catalogQuantization = .all }
            .onAppear { updateUniversalSearch(universalQuery) }
            .onAppear { if mode == .beginner { requestBeginnerRecommendations() } }
            .onChange(of: mode) { _, value in
                if value == .beginner { requestBeginnerRecommendations() }
                else { leaveFamily(); updateUniversalSearch(universalQuery) }
            }
            .onChange(of: navigation.tab) {
                leaveFamily()
                updateUniversalSearch(universalQuery)
            }
            .onChange(of: universalQuery) { updateUniversalSearch($0) }
            .onChange(of: hideUnsupported) { ModelBrowserPreferences.saveHidesUnsupported(hideUnsupported) }
            .onChange(of: quantizationTabs) {
                guard !engine.catalogLoading, engine.catalog?.status == .ready,
                      engine.catalog?.familyID == selectedFamily?.id else { return }
                catalogQuantization = catalogQuantization.resolved(for: catalogItems)
            }
            .onDisappear {
                universalSearchGeneration &+= 1
                universalSearchPending = false
                engine.cancelModelCatalog()
            }
            .alert(item: $removalConfirmation) { confirmation in
                Alert(title: Text(confirmation.action.title + "?"), message: Text(confirmation.message),
                      primaryButton: .destructive(Text(confirmation.action.title)) {
                          engine.removeModel(id: confirmation.id, expectedAction: confirmation.action)
                      }, secondaryButton: .cancel())
            }
    }

    private static let beginnerLabels = ["Best first model", "Good alternative", "Another option"]

    private func requestBeginnerRecommendations() {
        engine.requestBeginnerModels(task: "general", preference: "speed")
    }

    private func advancedFilterChip(_ title: String, value: String) -> some View {
        let selected = advancedFilter == value
        return Button { advancedFilter = value } label: {
            ZStack {
                // Reserve the semibold width so selecting a chip never reflows the row.
                Text(title).font(.system(size: 11, weight: .semibold)).hidden()
                Text(title).font(.system(size: 11, weight: selected ? .semibold : .regular))
                    .foregroundStyle(selected ? StarkTheme.surface : StarkTheme.muted)
            }
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(selected ? StarkTheme.ink : .clear, in: Capsule())
            .overlay(Capsule().strokeBorder(selected ? .clear : StarkTheme.hairline, lineWidth: 1))
        }.buttonStyle(.plain)
    }

    private func matchesAdvancedFilter(_ model: ModelsInventory.Model) -> Bool {
        switch advancedFilter {
        case "text": return model.artifactMode == .text
        case "vision": return model.artifactMode == .visionLanguage
        case "decision": return model.artifactMode == .decision
        case "tools": return model.toolSupport == .available
        default: return true
        }
    }

    private func filteredGroup(_ group: ModelsInventory.Group) -> ModelsInventory.Group? {
        let models = group.models.filter(matchesAdvancedFilter)
        guard !models.isEmpty else { return nil }
        return ModelsInventory.Group(id: group.id, name: group.name, family: group.family, models: models)
    }

    private var inspectedModel: ModelsInventory.Model? {
        if let id = inspectedModelID, let model = inventory.models.first(where: { $0.id == id }) { return model }
        if let running = inventory.models.first(where: { $0.isRunning }) { return running }
        return inventory.models.first
    }

    @ViewBuilder private var advancedInspector: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                if navigation.tab == .installModel {
                    StarkEyebrow(text: "Add a model")
                    Text("Install a model").font(.system(size: 16, weight: .bold))
                        .foregroundStyle(StarkTheme.ink).padding(.top, 3)
                    Text("Choose a model family or paste a Hugging Face repository. Stark checks compatibility before downloading weights.")
                        .font(.system(size: 11.8)).foregroundStyle(StarkTheme.muted)
                        .fixedSize(horizontal: false, vertical: true).padding(.vertical, 9)
                    StarkKeyValue(key: "Kind", value: navigation.installKind.capitalized)
                    StarkKeyValue(key: "Conversion", value: navigation.visionConversion ? "Text + Image" : "Text")
                    Text("Installed models and their memory estimates appear here when you select them.")
                        .font(.system(size: 11)).foregroundStyle(StarkTheme.muted)
                        .fixedSize(horizontal: false, vertical: true).padding(.top, 12)
                } else if let family = selectedFamily {
                    StarkEyebrow(text: "Family")
                    Text(family.name).font(.system(size: 16, weight: .bold))
                        .foregroundStyle(StarkTheme.ink).padding(.top, 3)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 5) {
                        StarkBadge(text: "Catalog")
                        if !catalogItems.isEmpty { StarkBadge(text: "\(catalogItems.count) models") }
                    }.padding(.top, 6)
                    Text("Choose a size and quantization on the left. Stark checks compatibility and memory before installing.")
                        .font(.system(size: 11.8)).foregroundStyle(StarkTheme.muted)
                        .fixedSize(horizontal: false, vertical: true).padding(.vertical, 9)
                    Toggle("Hide Unsupported", isOn: $hideUnsupported).toggleStyle(.checkbox)
                    if let catalog = engine.catalog, catalog.familyID == family.id {
                        StarkKeyValue(key: "Status", value: catalog.status.rawValue.capitalized)
                    }
                } else if let model = inspectedModel {
                    modelInspector(model)
                } else {
                    StarkEyebrow(text: "Model")
                    Text("No models yet").font(.system(size: 16, weight: .bold))
                        .foregroundStyle(StarkTheme.ink).padding(.top, 3)
                    Text("Install a model to see its details, memory estimate and actions here.")
                        .font(.system(size: 11.8)).foregroundStyle(StarkTheme.muted)
                        .fixedSize(horizontal: false, vertical: true).padding(.top, 6)
                }
            }.padding(16)
        }
    }

    private func modelInspector(_ model: ModelsInventory.Model) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            StarkEyebrow(text: model.artifactMode?.title ?? "Model")
            Text(model.displayName).font(.system(size: 16, weight: .bold))
                .foregroundStyle(StarkTheme.ink).padding(.top, 3)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 5) {
                if let mode = model.artifactMode { StarkBadge(text: mode.title) }
                if model.toolSupport == .available { StarkBadge(text: "Tools") }
                if model.isRunning { StarkBadge(text: "Running", tone: .running) }
                else { StarkBadge(text: "Installed") }
            }.padding(.top, 6)
            Text(model.sourceName).font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(StarkTheme.muted).lineLimit(1).truncationMode(.middle)
                .padding(.vertical, 9)
            StarkKeyValue(key: "Quantization", value: model.quantizationName ?? model.quantization ?? "Default")
            StarkKeyValue(key: "Weight size", value: model.weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) } ?? "Unknown")
            StarkKeyValue(key: "Tools", value: model.toolSupport.title)
            if let revision = model.sourceRevision { StarkKeyValue(key: "Version", value: String(revision.prefix(7))) }
            HStack(spacing: 6) {
                if model.isRunning {
                    Button("Stop") { engine.stopModel(id: model.id) }
                        .buttonStyle(StarkButtonStyle(small: true))
                        .disabled(!engine.canStopModel(id: model.id))
                } else {
                    Button(model.isAvailable ? "Run" : "Unavailable") { onRun(model.id) }
                        .buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                        .disabled(engine.busy || !model.isAvailable)
                }
                if let repositoryURL = model.repositoryURL {
                    Link("Source", destination: repositoryURL).font(.system(size: 11.5))
                }
                removalButton(model)
            }.padding(.top, 12)
            VStack(alignment: .leading, spacing: 6) {
                StarkEyebrow(text: "Memory estimate")
                HStack {
                    Text("Weights").font(.system(size: 11)).foregroundStyle(StarkTheme.muted)
                    Spacer()
                    Text(model.weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) } ?? "Unknown")
                        .font(.system(size: 11, design: .monospaced)).foregroundStyle(StarkTheme.ink)
                }
                if let bytes = model.weightBytes {
                    let budget = Double(ProcessInfo.processInfo.physicalMemory) / 100 * 85
                    ProgressView(value: min(1, Double(bytes) / max(budget, 1)))
                }
                Text("Plus KV cache for the context you use. Stark checks available memory before loading.")
                    .font(.system(size: 10.5)).foregroundStyle(StarkTheme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(10)
            .background(StarkTheme.ink.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
            .padding(.top, 12)
        }
    }

    @ViewBuilder private var beginnerBody: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 8) {
                    HStack(spacing: 7) {
                        Image(systemName: "magnifyingglass").font(.system(size: 12)).foregroundStyle(StarkTheme.muted)
                        TextField("Search installed models…", text: $beginnerQuery)
                            .textFieldStyle(.plain).font(.system(size: 12.5))
                    }
                    .padding(.horizontal, 9).padding(.vertical, 5)
                    .background(StarkTheme.raised, in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(StarkTheme.hairlineStrong, lineWidth: 1))
                    Button("Guided setup", action: guidedSetup).buttonStyle(StarkButtonStyle(small: true))
                        .fixedSize()
                }
                .padding(.horizontal, 12).padding(.top, 10).padding(.bottom, 8)
                HStack(spacing: 5) {
                    beginnerFilterChip("All", value: "all")
                    beginnerFilterChip("Installed", value: "installed")
                }.padding(.horizontal, 12).padding(.bottom, 8)
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        if beginnerFilter == "all", beginnerQuery.isEmpty { beginnerPicks }
                        if beginnerVisibleModels.isEmpty {
                            Text(engine.models.isEmpty ? "No models installed yet." : "No models match this search.")
                                .font(.system(size: 12)).foregroundStyle(StarkTheme.muted)
                                .frame(maxWidth: .infinity).padding(.vertical, 34)
                        } else {
                            ForEach(beginnerVisibleModels) { model in beginnerModelRow(model) }
                        }
                    }
                    .padding(.horizontal, 9).padding(.bottom, 16)
                }
            }
            beginnerInspector
        }
    }

    private var beginnerVisibleModels: [InstalledModel] {
        let query = beginnerQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return engine.models.filter { model in
            guard !query.isEmpty else { return true }
            let text = [model.displayName, model.display?.quantizationName ?? "",
                        model.display?.quantization ?? "", model.artifactMode?.rawValue ?? ""]
                .joined(separator: " ").lowercased()
            return text.contains(query)
        }
    }

    private var beginnerSelectedModel: InstalledModel? {
        if let id = beginnerSelection, let model = engine.models.first(where: { $0.id == id }) { return model }
        return engine.models.first(where: { $0.id == engine.modelControlID }) ?? engine.models.first
    }

    private func beginnerFilterChip(_ title: String, value: String) -> some View {
        let selected = beginnerFilter == value
        return Button { beginnerFilter = value } label: {
            ZStack {
                // Reserve the semibold width so selecting a chip never reflows the row.
                Text(title).font(.system(size: 11, weight: .semibold)).hidden()
                Text(title).font(.system(size: 11, weight: selected ? .semibold : .regular))
                    .foregroundStyle(selected ? StarkTheme.surface : StarkTheme.muted)
            }
            .padding(.horizontal, 8).padding(.vertical, 3)
            .background(selected ? StarkTheme.ink : .clear, in: Capsule())
            .overlay(Capsule().strokeBorder(selected ? .clear : StarkTheme.hairline, lineWidth: 1))
        }.buttonStyle(.plain)
    }

    @ViewBuilder private var beginnerPicks: some View {
        if let report = engine.beginnerReport, !report.items.isEmpty {
            Text("Recommended").font(StarkTheme.mono).tracking(0.8)
                .foregroundStyle(StarkTheme.muted).padding(.horizontal, 2).padding(.bottom, 4)
            ForEach(Array(report.items.prefix(3).enumerated()), id: \.element.id) { index, item in
                beginnerRecommendationCard(item, label: Self.beginnerLabels[min(index, 2)], report: report)
            }
            HStack(spacing: 8) {
                Text("All models").font(StarkTheme.mono).tracking(0.8).foregroundStyle(StarkTheme.muted)
                Rectangle().fill(StarkTheme.hairline).frame(height: 1)
            }.padding(.top, 8).padding(.bottom, 4)
        } else if engine.beginnerChoicesLoading {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Checking models for this Mac…").font(.system(size: 11)).foregroundStyle(StarkTheme.muted)
            }.padding(10)
        } else if let error = engine.beginnerChoicesError {
            VStack(alignment: .leading, spacing: 6) {
                Text(error).font(.system(size: 11)).foregroundStyle(StarkTheme.muted)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Try again") { requestBeginnerRecommendations() }
                    .buttonStyle(StarkButtonStyle(small: true))
            }.padding(10)
        }
    }

    private func beginnerModelRow(_ model: InstalledModel) -> some View {
        let selected = beginnerSelectedModel?.id == model.id
        let running = model.id == engine.modelControlID
        return Button { beginnerSelection = model.id } label: {
            HStack(spacing: 10) {
                Image(systemName: "shippingbox").font(.system(size: 14))
                    .foregroundStyle(selected ? StarkTheme.accentStrong : StarkTheme.muted)
                    .frame(width: 30, height: 30)
                    .background(selected ? StarkTheme.accentSoft : StarkTheme.ink.opacity(0.07),
                                in: RoundedRectangle(cornerRadius: 8))
                VStack(alignment: .leading, spacing: 1) {
                    Text(model.displayName).font(.system(size: 12.6, weight: .semibold))
                        .foregroundStyle(StarkTheme.ink).lineLimit(1)
                    Text(beginnerModelSubtitle(model)).font(.system(size: 10.5))
                        .foregroundStyle(StarkTheme.muted).lineLimit(1)
                }
                Spacer(minLength: 0)
                if running { StarkBadge(text: "Running", tone: .running) }
                else { StarkBadge(text: "Installed") }
            }
            .padding(.horizontal, 9).padding(.vertical, 7)
            .background(selected ? StarkTheme.accentSoft : .clear, in: RoundedRectangle(cornerRadius: 9))
            .overlay(RoundedRectangle(cornerRadius: 9)
                .strokeBorder(selected ? StarkTheme.accentStrong.opacity(0.35) : .clear, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(model.displayName + (running ? ", running" : ", installed"))
    }

    private func beginnerModelSize(_ model: InstalledModel) -> String {
        model.display?.weightBytes.map { ByteCountFormatter.string(fromByteCount: $0, countStyle: .file) } ?? "Size unknown"
    }

    private func beginnerModelSubtitle(_ model: InstalledModel) -> String {
        var parts = [beginnerModelSize(model)]
        if model.artifactMode == .visionLanguage { parts.append("reads images") }
        if model.decisionOnly { parts.append("decisions") }
        return parts.joined(separator: " · ")
    }

    private func beginnerDescription(_ model: InstalledModel) -> String {
        var parts = ["\(model.displayName) runs locally on your Mac."]
        if model.artifactMode == .visionLanguage { parts.append("It can read images.") }
        if model.decisionOnly { parts.append("It evaluates choices and images.") }
        else { parts.append("Chat with it in the Playground, or let a connected app use it.") }
        return parts.joined(separator: " ")
    }

    @ViewBuilder private var beginnerInspector: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let model = beginnerSelectedModel {
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        StarkEyebrow(text: "Model")
                        Text(model.displayName).font(.system(size: 16, weight: .bold))
                            .foregroundStyle(StarkTheme.ink).padding(.top, 3)
                            .fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: 5) {
                            StarkBadge(text: "Text")
                            if model.artifactMode == .visionLanguage { StarkBadge(text: "Vision") }
                            if model.decisionOnly { StarkBadge(text: "Decision") }
                            if model.id == engine.modelControlID { StarkBadge(text: "Running", tone: .running) }
                        }.padding(.top, 6)
                        Text(beginnerDescription(model)).font(.system(size: 11.8))
                            .foregroundStyle(StarkTheme.muted).fixedSize(horizontal: false, vertical: true)
                            .padding(.vertical, 9)
                        StarkKeyValue(key: "Memory needed", value: beginnerModelSize(model))
                        StarkKeyValue(key: "Reads images", value: model.artifactMode == .visionLanguage ? "Yes" : "No")
                        HStack(spacing: 6) {
                            if model.id == engine.modelControlID {
                                Button("Stop") { engine.stopModel(id: model.id) }
                                    .buttonStyle(StarkButtonStyle(small: true))
                                    .disabled(!engine.canStopModel(id: model.id))
                            } else {
                                Button("Use this model") { onRun(model.id) }
                                    .buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                                    .disabled(engine.busy || !model.isAvailable)
                            }
                        }.padding(.top, 12)
                        HStack(alignment: .top, spacing: 9) {
                            Image(systemName: "info.circle").foregroundStyle(StarkTheme.accentStrong)
                            Text("Runs on your Mac. Nothing is sent to the internet.")
                                .font(.system(size: 11.8)).foregroundStyle(StarkTheme.ink)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(10).frame(maxWidth: .infinity, alignment: .leading)
                        .background(StarkTheme.accentSoft, in: RoundedRectangle(cornerRadius: 10))
                        .padding(.top, 12)
                    }.padding(14)
                }
            } else {
                Text("Choose a model").font(.system(size: 12)).foregroundStyle(StarkTheme.muted)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(width: 235)
        .background(StarkTheme.surface)
        .overlay(alignment: .leading) { Rectangle().fill(StarkTheme.hairline).frame(width: 1) }
    }

    private func beginnerRecommendationCard(_ item: BeginnerModelReport.Item, label: String,
                                           report: BeginnerModelReport) -> some View {
        let installed = item.installedIDs.compactMap { id in engine.models.first { $0.id == id } }.first
        let installing = engine.beginnerInstallChoice?.id == item.id && engine.beginnerInstallState == "installing"
        let running = installed.map { engine.loadedID == $0.id } ?? false
        let size = installed.map(beginnerModelSize)
            ?? ByteCountFormatter.string(fromByteCount: item.downloadBytes, countStyle: .file)
        return VStack(alignment: .leading, spacing: 3) {
            Button {
                if let installed {
                    beginnerSelection = installed.id
                    if !running { onRun(installed.id) }
                } else {
                    engine.installBeginnerModel(recipeID: item.id)
                }
            } label: {
                VStack(alignment: .leading, spacing: 2) {
                    Text(label).font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .tracking(0.8).foregroundStyle(StarkTheme.accentStrong)
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(item.displayName).font(.system(size: 12.6, weight: .semibold))
                            .foregroundStyle(StarkTheme.ink).lineLimit(1)
                        Spacer(minLength: 0)
                        Text(item.quantization).font(.system(size: 10))
                            .foregroundStyle(StarkTheme.muted).lineLimit(1)
                    }
                    Text(item.beginnerSummary(availableMemoryBytes: report.availableMemoryBytes))
                        .font(.system(size: 10.8)).foregroundStyle(StarkTheme.muted)
                        .lineLimit(2).fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 8) {
                        Text(size).font(.system(size: 10)).foregroundStyle(StarkTheme.muted)
                        Spacer(minLength: 0)
                        Text(running ? "Running" : installed != nil ? "Use this model" : "Download and set up")
                            .font(.system(size: 10, weight: .semibold)).foregroundStyle(StarkTheme.accentStrong)
                    }
                }
                .padding(.horizontal, 11).padding(.vertical, 8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(running ? StarkTheme.accentSoft : StarkTheme.raised, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(running ? StarkTheme.accentStrong : StarkTheme.hairline, lineWidth: 1))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(engine.busy || installing)
            if let warning = item.diskSpaceWarning {
                Text(warning).font(.system(size: 10)).foregroundStyle(StarkTheme.warning)
                    .fixedSize(horizontal: false, vertical: true).padding(.horizontal, 2)
            }
            if installing {
                if engine.downloadProgress.state == "running" {
                    ProgressView(value: engine.downloadProgress.fraction).padding(.horizontal, 2)
                } else if engine.conversionProgress.state == "running" {
                    ProgressView(value: engine.conversionProgress.fraction).padding(.horizontal, 2)
                }
                if let error = engine.beginnerInstallError {
                    Text(error).font(.system(size: 10)).foregroundStyle(StarkTheme.danger)
                        .fixedSize(horizontal: false, vertical: true).padding(.horizontal, 2)
                }
            }
        }
        .padding(.bottom, 6)
    }

    private func emptyState(_ selection: ModelsSheetTab) -> some View {
        VStack(spacing: 7) {
            Text(selection.emptyTitle).font(.headline)
            Text(selection.emptyMessage).font(.callout).foregroundStyle(.secondary)
        }.frame(maxWidth: .infinity, minHeight: 300)
    }

    private func topModelsContent(_ families: [ModelsInventory.Family]?) -> some View {
        LazyVStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Coding index · November 14, 2026").font(.caption.weight(.semibold))
                Spacer()
                Link("llmbench.site", destination: URL(string: "https://llmbench.site/data/")!).font(.caption)
            }
            Text("Top 10 families by shared coding benchmarks. Family averages cover reference models; Flash Next = 100.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                .help("Experimental relative index, not a pass percentage. Coverage and evaluation settings vary. Publisher results do not qualify Stark's quantized models. Phi-3's scored model is Phi-4 Mini.")
                .padding(.bottom, 4)
            if TopModelRanking.matching("").isEmpty { noSearchResults("No matching top families") }
            ForEach(TopModelRanking.matching("")) { entry in
                let family = families?.first(where: { $0.id == entry.id })
                if entry.searchChoices.count > 1 {
                    Menu {
                        ForEach(entry.searchChoices) { choice in
                            Button(choice.title) { openTopModelSearch(choice) }
                        }
                    } label: {
                        topModelRow(entry)
                    }.buttonStyle(.plain).disabled(family == nil)
                        .help(family == nil ? "Family browsing will be available when Stark is ready." : "Choose which \(entry.name) models to search")
                        .accessibilityLabel("Rank \(entry.rank), \(entry.name), coding index \(entry.index.formatted(.number.precision(.fractionLength(1)))), based on \(entry.modelCount) reference \(entry.modelCount == 1 ? "model" : "models"), \(entry.benchmarkCount) shared benchmarks, choose a search")
                } else if let choice = entry.searchChoices.first {
                    Button { openTopModelSearch(choice) } label: {
                        topModelRow(entry)
                    }.buttonStyle(.plain).disabled(family == nil)
                        .help(family == nil ? "Family browsing will be available when Stark is ready." : "Browse \(entry.name) models")
                        .accessibilityLabel("Rank \(entry.rank), \(entry.name), coding index \(entry.index.formatted(.number.precision(.fractionLength(1)))), based on \(entry.modelCount) reference \(entry.modelCount == 1 ? "model" : "models"), \(entry.benchmarkCount) shared benchmarks")
                }
            }
        }
    }

    private func openTopModelSearch(_ choice: TopModelRanking.SearchChoice) {
        selectedFamily = nil
        catalogQuery = ""; catalogQuantization = .all
        universalQuery = choice.query
    }

    private func topModelRow(_ entry: TopModelRanking) -> some View {
        HStack(spacing: 10) {
            Text("\(entry.rank)").font(.callout.monospacedDigit()).foregroundStyle(.secondary).frame(width: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text(entry.name).font(.callout.weight(.medium))
                HStack(spacing: 10) {
                    Text("Based on \(entry.modelCount) reference \(entry.modelCount == 1 ? "model" : "models")")
                    Text("\(entry.benchmarkCount) shared benchmarks")
                        .help("Distinct benchmark results used in comparisons involving this family's reference models. Each benchmark counts once across the family; coverage varies by model.")
                }.font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            Text(entry.index, format: .number.precision(.fractionLength(1)))
                .font(.callout.monospacedDigit().weight(.semibold))
            Image(systemName: entry.searchChoices.count > 1 ? "chevron.down" : "chevron.right")
                .font(.caption).foregroundStyle(.secondary)
        }.frame(maxWidth: .infinity, minHeight: 38, alignment: .leading).padding(.horizontal, 10).padding(.vertical, 4)
            .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 7))
            .overlay(RoundedRectangle(cornerRadius: 7).stroke(.quaternary, lineWidth: 1))
    }

    private func noSearchResults(_ title: String) -> some View {
        VStack(spacing: 10) {
            Text(title).font(.headline)
            Button("Clear search") { queryBinding.wrappedValue = "" }
        }.frame(maxWidth: .infinity, minHeight: 220)
    }

    private func universalSearchContent(_ inventory: ModelsInventory) -> some View {
        let result = engine.catalog?.familyID == EngineController.universalSearchFamilyID ? engine.catalog : nil
        let items = result?.status == .ready
            ? CatalogBrowserInventory.listed(result?.items ?? [], hidingUnsupported: true)
            : []
        let catalogGroups = CatalogBrowserInventory(
            items: items,
            sort: catalogSort,
            physicalMemory: ProcessInfo.processInfo.physicalMemory
        ).groups
        return LazyVStack(alignment: .leading, spacing: 8) {
            if !inventory.groups.isEmpty {
                Text("Installed").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(inventory.groups) { group in modelGroup(group) }
            }
            if !catalogGroups.isEmpty {
                if !inventory.groups.isEmpty { Divider().padding(.vertical, 6) }
                Text("Model catalog").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                ForEach(catalogGroups) { group in catalogGroup(group) }
            }
            if universalSearchPending || engine.catalogLoading {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text("Searching installed models and Hugging Face…").foregroundStyle(.secondary)
                }.frame(maxWidth: .infinity, minHeight: 44)
            } else if let message = engine.catalogError {
                VStack(spacing: 7) {
                    Text(result?.status == .offline ? "You’re offline" : "Couldn’t search the model catalog")
                        .font(.headline)
                    Text(message).font(.callout).foregroundStyle(.secondary)
                    Button("Retry") {
                        engine.requestUniversalModelSearch(query: universalQuery)
                    }
                }.frame(maxWidth: .infinity, minHeight: 120)
            } else if inventory.groups.isEmpty && catalogGroups.isEmpty {
                noSearchResults("No matching models")
            }
        }
    }

    private func modelGroup(_ group: ModelsInventory.Group) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            if group.models.count > 1 {
                HStack(spacing: 8) {
                    Text(group.name).font(.caption.weight(.semibold)).lineLimit(1)
                    if let family = group.family { Text(family).font(.caption).foregroundStyle(.secondary) }
                    Spacer(minLength: 0)
                }.padding(.vertical, 6)
            }
            ForEach(group.models) { model in
                savedModelRow(model, family: group.family)
                if model.id != group.models.last?.id { Divider() }
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 4).frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.2), in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(.quaternary, lineWidth: 1))
    }

    private func savedModelRow(_ model: ModelsInventory.Model, family: String?) -> some View {
        let variantLabel = model.variantLabel
        return HStack(spacing: 10) {
            Image(systemName: "shippingbox").font(.system(size: 14))
                .foregroundStyle(model.isRunning ? StarkTheme.accentStrong : StarkTheme.muted)
                .frame(width: 30, height: 30)
                .background(model.isRunning ? StarkTheme.accentSoft : StarkTheme.ink.opacity(0.07),
                            in: RoundedRectangle(cornerRadius: 8))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Group {
                    if model.id == engine.modelControlID {
                        savedModelName(model, variantLabel: variantLabel)
                    } else {
                        Button {
                            onRun(model.id)
                        } label: {
                            savedModelName(model, variantLabel: variantLabel)
                        }
                        .buttonStyle(.plain)
                        .disabled(engine.busy || !model.isAvailable)
                        .accessibilityLabel("Run " + model.displayName)
                        .help(model.isAvailable ? "Run " + model.displayName :
                                "This saved model is unavailable in this Stark build.")
                    }
                }
                Text(savedModelSubtitle(model, family: family))
                    .font(.system(size: 10.5)).foregroundStyle(StarkTheme.muted).lineLimit(1)
            }
            Spacer(minLength: 0)
            if model.isRunning { StarkBadge(text: "Running", tone: .running) }
            else if !model.isAvailable { StarkBadge(text: "Unavailable") }
            Group {
                if model.id == engine.modelControlID {
                    Button("Stop") { engine.stopModel(id: model.id) }
                        .disabled(!engine.canStopModel(id: model.id)).accessibilityLabel("Stop " + model.name)
                } else {
                    Button("Run") { onRun(model.id) }
                        .disabled(engine.busy || !model.isAvailable).accessibilityLabel("Run " + model.name)
                        .help(model.isAvailable ? "Run " + model.displayName :
                                "This saved model is unavailable in this Stark build.")
                }
            }.controlSize(.small)
            removalButton(model)
        }.padding(.horizontal, 9).padding(.vertical, 6)
            .background(model.id == inspectedModelID ? StarkTheme.accentSoft : .clear,
                        in: RoundedRectangle(cornerRadius: 9))
            .contentShape(Rectangle())
            .onTapGesture { inspectedModelID = model.id }
            .help(savedModelHelp(model, family: family))
            .accessibilityElement(children: .contain)
            .accessibilityLabel(variantLabel.map { model.displayName + ", " + $0 } ?? model.displayName)
    }

    private func savedModelSubtitle(_ model: ModelsInventory.Model, family: String?) -> String {
        var parts: [String] = []
        if let family { parts.append(family) }
        if let quantization = model.quantization { parts.append(quantization) }
        if let bytes = model.weightBytes {
            parts.append(ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file))
        }
        if model.artifactMode == .decision { parts.append("Decision") }
        else if model.toolSupport == .available { parts.append("Tools") }
        return parts.isEmpty ? model.sourceName : parts.joined(separator: " · ")
    }

    private func savedModelName(_ model: ModelsInventory.Model, variantLabel: String?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(model.displayName)
                .font(.callout.weight(.medium))
                .lineLimit(1)
                .truncationMode(.tail)
            if let quantizationName = model.quantizationName {
                ModelQuantizationCaption(name: quantizationName).lineLimit(1)
            } else if let variantLabel {
                Text(variantLabel).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
    }

    private func savedModelHelp(_ model: ModelsInventory.Model, family: String?) -> String {
        var details = [model.name]
        if let family = family { details.append(family) }
        details.append(contentsOf: model.detailLabels.filter { !$0.hasPrefix("Version ") })
        if model.artifactMode != .decision { details.append(model.toolSupport.help) }
        if let revision = model.sourceRevision { details.append("Version " + revision) }
        return details.joined(separator: "\n")
    }

    private func removalButton(_ model: ModelsInventory.Model) -> some View {
        Group {
            if let removal = model.removal {
                Button {
                    if let saved = engine.models.first(where: { $0.id == model.id }) {
                        removalConfirmation = ModelRemovalConfirmation(model: saved, details: model.detailLabels,
                                                                       isRunning: model.id == engine.loadedID)
                    }
                } label: { Image(systemName: "trash").font(.callout).frame(width: 20, height: 22) }
                    .buttonStyle(.borderless).foregroundStyle(.secondary)
                    .disabled(engine.busy || removal.action == .unavailable)
                    .help(removal.action == .unavailable ? removal.message : removal.label)
                    .accessibilityLabel(removal.label + " " + model.name)
            }
        }
    }

    private func leaveFamily() {
        selectedFamily = nil; catalogQuantization = .all
        engine.cancelModelCatalog()
    }

    @ViewBuilder
    private func catalogContent(_ family: ModelsInventory.Family) -> some View {
        if let catalog = engine.catalog, catalog.familyID == family.id, catalog.status == .ready {
            let listed = CatalogBrowserInventory.listed(catalog.items, hidingUnsupported: hideUnsupported)
            let exports = CatalogBrowserInventory.foldedExports(catalog.items)
            // A folded export is represented by its original, so it is not counted as hidden.
            let hidden = catalog.items.count - listed.count - exports.values.reduce(0) { $0 + $1.count }
            let groups = CatalogBrowserInventory(items: listed, query: catalogQuery, sort: catalogSort,
                                                 quantization: catalogQuantization,
                                                 physicalMemory: ProcessInfo.processInfo.physicalMemory,
                                                 exports: exports).groups
            LazyVStack(spacing: 6) {
                if catalog.items.isEmpty {
                    Text(catalog.nextOffset == nil ? "No compatible models found" : "No compatible models found yet")
                        .font(.headline).frame(maxWidth: .infinity, minHeight: 180)
                } else if listed.isEmpty {
                    // Everything found so far is hidden; say so instead of looking empty.
                    VStack(spacing: 10) {
                        Text(catalog.nextOffset == nil && !engine.catalogLoading
                             ? "No supported models found" : "No supported models found yet").font(.headline)
                        Button("Show \(hidden) unsupported") { hideUnsupported = false }
                    }.frame(maxWidth: .infinity, minHeight: 180)
                } else if groups.isEmpty { noSearchResults("No matching models") }
                else {
                    ForEach(groups) { group in catalogGroup(group) }
                    if hidden > 0 {
                        Text("\(hidden) unsupported hidden").font(.caption).foregroundStyle(.secondary)
                    }
                }
                if engine.catalogLoading {
                    HStack(spacing: 10) {
                        ProgressView().controlSize(.small)
                        Text("Checking HuggingFace... \(listed.count) available so far").foregroundStyle(.secondary)
                    }
                } else if let message = engine.catalogError {
                    Text(message).font(.callout).foregroundStyle(.secondary)
                    Text("The list is incomplete. Models already found are still available.").font(.caption).foregroundStyle(.secondary)
                    Button("Retry remaining models") { engine.retryModelCatalog() }.disabled(engine.busy)
                } else if catalog.nextOffset != nil {
                    if !catalogQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        Text("Search filters the models loaded so far.").font(.caption).foregroundStyle(.secondary)
                    }
                    Button("Load more models") {
                        engine.requestMoreModelCatalog()
                    }.disabled(engine.busy)
                    Text("Checks all remaining results automatically. You can browse models as they arrive.")
                        .font(.caption).foregroundStyle(.secondary)
                } else if catalog.items.isEmpty {
                    Button("Retry") { engine.requestModelCatalog(familyID: family.id) }
                }
            }
        } else if engine.catalogLoading {
            VStack(spacing: 10) { ProgressView(); Text("Checking HuggingFace...").foregroundStyle(.secondary) }
                .frame(maxWidth: .infinity, minHeight: 220)
        } else {
            VStack(spacing: 10) {
                Text(engine.catalog?.status == .offline ? "You’re offline" : "Couldn’t load models").font(.headline)
                if let message = engine.catalogError { Text(message).font(.callout).foregroundStyle(.secondary) }
                Button("Retry") { engine.retryModelCatalog() }
            }.frame(maxWidth: .infinity, minHeight: 220)
        }
    }

    private func catalogGroup(_ group: CatalogBrowserInventory.Group) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(group.name).font(.callout.weight(.semibold)).lineLimit(1).truncationMode(.middle)
                    .help(group.name).frame(maxWidth: .infinity, alignment: .leading)
                if group.items.count == 1, let item = group.items.first,
                   let url = URL(string: "https://huggingface.co/" + item.repo) {
                    Link(destination: url) { Label(group.publisher, systemImage: "arrow.up.right") }
                        .font(.caption).fixedSize().help(item.repo)
                        .accessibilityLabel("View " + item.repo + " on Hugging Face")
                } else {
                    Text(group.publisher).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }.padding(.bottom, 6)
            ForEach(group.items) { item in
                if item.id != group.items.first?.id { Divider().padding(.vertical, 6) }
                CatalogModelRow(item: item,
                    downloaded: engine.catalogItemIsDownloaded(item, artifactMode: item.installationMode),
                    busy: engine.busy, showsRepositoryLink: group.items.count > 1,
                    downloadProgress: engine.retainedCatalogDownloadProgress(for: item),
                    score: item.referenceScore?.score(for: catalogSort),
                    exceedsMemory: item.hasComparableMemoryEstimate &&
                        !item.fits(physicalMemory: ProcessInfo.processInfo.physicalMemory)) {
                        engine.installCatalogItem(id: item.id)
                    }
            }
            // With unsupported rows hidden, the note appears only to explain a search
            // that matched an export instead of the model's own rows.
            if !group.exports.isEmpty, !hideUnsupported || group.foundByExport {
                Divider().padding(.vertical, 6)
                CatalogFoldedExports(exports: group.exports)
            }
        }.padding(.horizontal, 12).padding(.vertical, 10).frame(maxWidth: .infinity, alignment: .leading)
            .background(.quaternary.opacity(0.16), in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(.quaternary, lineWidth: 1))
    }
}

struct InstallSupportView: View {
    let report: ModelSupportReport
    var body: some View {
        HStack(alignment: .top, spacing: 9) {
            Image(systemName: icon).font(.callout.weight(.semibold)).foregroundStyle(color)
            VStack(alignment: .leading, spacing: 5) {
                Text(title).font(.callout.weight(.semibold))
                Text(report.message).font(.callout)
                ForEach(report.details, id: \.self) { detail in Text(detail).font(.caption) }
                if !report.alternativeModes.isEmpty {
                    Text("Other modes to check: \(report.alternativeModes.map(\.title).joined(separator: ", ")).")
                        .font(.caption)
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
    }

    private var title: String {
        switch report.status {
        case .conditional: return "Compatible with Add from Source"
        case .unsupported: return "This source cannot be added"
        case .inconclusive: return "Compatibility could not be confirmed"
        }
    }

    private var icon: String {
        switch report.status {
        case .conditional: return "checkmark.circle.fill"
        case .unsupported: return "xmark.circle.fill"
        case .inconclusive: return "questionmark.circle.fill"
        }
    }

    private var color: Color {
        switch report.status {
        case .conditional: return .green
        case .unsupported: return .orange
        case .inconclusive: return .secondary
        }
    }
}

struct InstallView: View {
    @ObservedObject var engine: EngineController
    @Binding var kind: String
    @Binding var source: String
    @Binding var visionConversion: Bool
    @State private var supportNotice = false
    @FocusState private var repositoryFocused: Bool
    private let sourceFieldShape = RoundedRectangle(cornerRadius: 6)

    var body: some View {
        ScrollView { form }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .onChange(of: source) { if !engine.busy { engine.resetInstallProgress(kind: kind) } }
            .onChange(of: visionConversion) { if !engine.busy { engine.resetInstallProgress(kind: kind) } }
            .onChange(of: engine.installSupportReport?.status) { _, status in
                supportNotice = status == .unsupported || status == .inconclusive
            }
            .sheet(isPresented: $supportNotice) {
                if let report = engine.installSupportReport {
                    VStack(alignment: .leading, spacing: 16) {
                        Text(report.status == .unsupported ? "This model isn’t supported" : "Model support couldn’t be verified")
                            .font(.title2.weight(.semibold))
                        InstallSupportView(report: report)
                        if engine.installSupportIsPreview {
                            Text("No model files were downloaded. Check another source, or choose a compatible model from Model Catalog.")
                                .font(.callout)
                        }
                        if report.reasons.contains("unsupported_architecture") {
                            Text("Stark needs an implemented engine and conversion path for this model family. Converting the files cannot add family support. Choose a supported family in Model Catalog.")
                                .font(.callout)
                        } else if !engine.installSupportIsPreview {
                            Text("Stark stopped this installation. Check the source and format, or choose a compatible model from Model Catalog.")
                                .font(.callout)
                        }
                        Text("Chat and tool use are checked separately. A converted model needs a working chat template; tool use also needs a format Stark recognizes. OpenWork requires tool support.")
                            .font(.callout).foregroundStyle(.secondary)
                        HStack { Spacer(); Button("OK") { supportNotice = false }.keyboardShortcut(.defaultAction) }
                    }.padding(24).frame(width: 460)
                }
            }
    }

    private var form: some View {
        VStack(alignment: .leading, spacing: 18) {
            Picker("Source", selection: $kind) {
                Text("Hugging Face").tag("huggingface")
                Text("Local Folder").tag("local")
            }.pickerStyle(.segmented).onChange(of: kind) { source = ""; engine.resetInstallProgress(kind: kind) }.disabled(engine.busy)
            if kind == "local" {
                Text("Choose a prepared Stark model folder or a supported checkpoint folder. Imported models stay in the selected folder; keep that folder available.")
                    .font(.callout).foregroundStyle(.secondary)
                HStack(spacing: 10) {
                    Button("Choose Folder…") {
                        let panel = NSOpenPanel()
                        panel.canChooseFiles = false; panel.canChooseDirectories = true; panel.allowsMultipleSelection = false
                        panel.prompt = "Choose Model"
                        if panel.runModal() == .OK { source = panel.url?.path ?? "" }
                    }.controlSize(.large).fixedSize().disabled(engine.busy)
                    Text(source.isEmpty ? "No folder selected" : source)
                        .lineLimit(2).truncationMode(.middle)
                        .foregroundStyle(source.isEmpty ? .secondary : .primary)
                        .padding(.horizontal, 10).padding(.vertical, 6)
                        .frame(maxWidth: .infinity, minHeight: 36, alignment: .leading)
                        .background(Color(nsColor: .textBackgroundColor), in: sourceFieldShape)
                        .overlay(sourceFieldShape.strokeBorder(.secondary.opacity(0.65)))
                        .help(source)
                }
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Hugging Face repository").font(.callout.weight(.semibold))
                        .accessibilityHidden(true)
                    TextField("Hugging Face repository", text: $source,
                              prompt: Text("Repository name or full Hugging Face URL"))
                        .textFieldStyle(.plain)
                        .focused($repositoryFocused)
                        .onSubmit { checkSource() }
                        .padding(.horizontal, 10)
                        .frame(minHeight: 36)
                        .background {
                            sourceFieldShape.fill(Color(nsColor: .textBackgroundColor))
                                .onTapGesture { repositoryFocused = true }
                                .allowsHitTesting(!engine.busy)
                        }
                        .overlay(sourceFieldShape.strokeBorder(
                            repositoryFocused ? Color.accentColor : Color.secondary.opacity(0.65),
                            lineWidth: repositoryFocused ? 2 : 1
                        ).allowsHitTesting(false))
                        .disabled(engine.busy)
                }
                Text("Downloads and converts a supported model. Gated repositories use your existing Hugging Face sign-in.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            VStack(alignment: .leading, spacing: 5) {
                Toggle("Enable image input when converting", isOn: $visionConversion).disabled(engine.busy)
                Text("Image input is available for compatible Qwen and Gemma models. Stark checks each model’s image support on this Mac during installation and stops the running model.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Text("Models stay on this Mac. Conversion may take several minutes.")
                .font(.caption).foregroundStyle(.secondary)
            VStack(alignment: .leading, spacing: 5) {
                Text("Chat and tool compatibility").font(.callout.weight(.medium))
                Text("Conversion prepares supported model weights and preserves the source’s chat template when available. It cannot add a missing template or teach a model to use tools. Stark enables tool use only for recognized tool formats; check the running model in Connections before using OpenWork.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if engine.catalogInstallation == nil {
                if let report = engine.installSupportReport { InstallSupportView(report: report) }
                if !engine.installSupportIsPreview {
                    VStack(spacing: 14) {
                        InstallStageView(title: "Download", phase: "download", progress: engine.downloadProgress)
                        InstallStageView(title: "Conversion", phase: "conversion", progress: engine.conversionProgress)
                    }
                    .padding(14)
                    .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 10))
                }
                if ["installing", "checking", "error"].contains(engine.state) { StatusLine(engine: engine) }
                if let success = engine.installSuccessMessage {
                    Label(success, systemImage: "checkmark.circle.fill")
                        .font(.callout.weight(.medium)).foregroundStyle(.green)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let error = engine.installErrorMessage { Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            }
        }
    }

    private func checkSource() {
        engine.checkSource(
            source: source,
            kind: kind,
            artifactMode: visionConversion ? "vision-language" : nil
        )
    }
}

struct ChatBubble: View {
    let message: ChatMessage
    var body: some View {
        HStack {
            if message.isUser { Spacer(minLength: 40) }
            VStack(alignment: .leading, spacing: 6) {
                Text(message.isUser ? "You" : "Stark").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                if let image = message.image { AttachmentPreview(image: image) }
                Text(message.text).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
            .padding(12)
            .background(message.isUser ? Color.accentColor.opacity(0.12) : Color.primary.opacity(0.045),
                        in: RoundedRectangle(cornerRadius: 12))
            if !message.isUser { Spacer(minLength: 40) }
        }.frame(maxWidth: .infinity, alignment: message.isUser ? .trailing : .leading)
    }
}

struct AttachmentPreview: View {
    let image: ImageAttachment
    var body: some View {
        HStack(spacing: 10) {
            if let thumbnail = image.thumbnail {
                Image(nsImage: thumbnail).resizable().scaledToFit().frame(width: 72, height: 72)
                    .clipShape(RoundedRectangle(cornerRadius: 6)).accessibilityLabel("Attached image preview")
            } else {
                Image(systemName: "photo").frame(width: 72, height: 72).accessibilityLabel("Attached image")
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(image.mediaType == "image/png" ? "PNG image" : "JPEG image").font(.callout)
                Text(ByteCountFormatter.string(fromByteCount: Int64(image.bytes.count), countStyle: .file))
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct AdvancedOptionsView: View {
    @ObservedObject var engine: EngineController
    @Environment(\.dismiss) private var dismiss
    @State private var useModelSystemPrompt: Bool
    @State private var systemPrompt: String
    @State private var context: String
    @State private var output: TokenLimitDraft
    @State private var thinking: Bool
    @State private var thinkingBudget: TokenLimitDraft
    @State private var mtpEnabled: Bool
    @State private var modelID: String

    init(engine: EngineController) {
        self.engine = engine
        _modelID = State(initialValue: engine.loadedID)
        _useModelSystemPrompt = State(initialValue: engine.options.useModelSystemPrompt)
        _systemPrompt = State(initialValue: engine.options.systemPrompt)
        _context = State(initialValue: String(engine.options.contextTokens))
        _output = State(initialValue: TokenLimitDraft(suggested: ChatOptions.suggestedOutputLimit,
                                                     applied: engine.options.maxNewTokens > 0 ? engine.options.maxNewTokens : nil))
        _thinking = State(initialValue: engine.options.thinking)
        _thinkingBudget = State(initialValue: TokenLimitDraft(suggested: ChatOptions.suggestedThinkingBudget,
                                                             applied: engine.options.thinkingBudgetTokens))
        _mtpEnabled = State(initialValue: engine.mtpEnabled)
    }

    private var usesRequiredReasoning: Bool {
        engine.loadedID == modelID && engine.activeModel?.display?.familyID == "glm5_next"
    }

    private var supportsThinkingBudget: Bool {
        engine.loadedID == modelID && engine.supportsThinkingBudget
    }

    private var maximumOutputForContext: Int {
        let count = min(Int(context) ?? engine.contextLimit, engine.contextLimit)
        return min(max(2, count) - 1, engine.outputLimit)
    }

    private var validation: String? {
        guard let count = Int(context), count >= 2, count <= engine.contextLimit else {
            return engine.contextCapacityKnown
                ? "Context size must be between 2 and \(engine.contextLimit) tokens."
                : "Conversation budget must be between 2 and \(engine.contextLimit) tokens (protocol range)."
        }
        let outputTokens = output.tokens(maximum: maximumOutputForContext)
        if output.isEnabled && outputTokens == nil {
            return "Enter an output limit between 1 and \(maximumOutputForContext) tokens."
        }
        if supportsThinkingBudget && thinkingBudget.isEnabled {
            guard thinkingBudget.tokens(maximum: engine.outputLimit) != nil else {
                return "Enter a thinking budget between 1 and \(engine.outputLimit) tokens."
            }
            let minimum = ChatOptions.minimumThinkingBudgetOutputTokens
            if (outputTokens ?? maximumOutputForContext) < minimum {
                return "A thinking budget requires room for at least \(minimum) output tokens."
            }
        }
        return nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Advanced Options").font(.title2.weight(.semibold))
            Text("Applying changes starts a new chat with the model still loaded.")
                .font(.callout).foregroundStyle(.secondary)
            Toggle("Use model's default system prompt", isOn: $useModelSystemPrompt)
            if !useModelSystemPrompt {
                Text("System prompt").font(.headline)
                TextEditor(text: $systemPrompt).font(.body).frame(height: 100)
                    .padding(5).overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
                    .accessibilityLabel("System prompt")
                Text("Leave empty to omit the system message.").font(.caption).foregroundStyle(.secondary)
            }
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 12) {
                GridRow {
                    Text(engine.contextCapacityKnown ? "Context size (tokens)" : "Conversation budget (tokens)")
                    TextField("Context size", text: $context).textFieldStyle(.roundedBorder)
                        .accessibilityLabel("Context size in tokens")
                }
                GridRow {
                    Toggle("Output limit (tokens)", isOn: $output.isEnabled)
                    TextField("Tokens", text: Binding(get: { output.text(maximum: maximumOutputForContext) },
                                                      set: { output.customValue = $0 }))
                        .textFieldStyle(.roundedBorder).disabled(!output.isEnabled)
                        .accessibilityLabel("Output limit in tokens")
                }
                if supportsThinkingBudget {
                    GridRow {
                        Toggle("Thinking budget (tokens)", isOn: $thinkingBudget.isEnabled)
                        TextField("Tokens", text: Binding(get: { thinkingBudget.text(maximum: engine.outputLimit) },
                                                          set: { thinkingBudget.customValue = $0 }))
                            .textFieldStyle(.roundedBorder).disabled(!thinkingBudget.isEnabled)
                            .accessibilityLabel("Thinking budget in tokens")
                    }
                }
            }
            Text("With Output limit off, Stark uses the remaining context within the model's limits and available memory.")
                .font(.caption).foregroundStyle(.secondary)
            if supportsThinkingBudget {
                Text("The thinking budget counts reasoning across the reply and leaves room for an answer.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if !engine.contextCapacityKnown {
                Text("This model uses a memory-bounded conversation budget.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Toggle(usesRequiredReasoning ? "Maximum reasoning effort" : "Thinking mode", isOn: $thinking)
            Text(usesRequiredReasoning
                 ? "GLM-5.3 Flash always reasons. Off selects Low effort; on selects Max effort."
                 : "Enables reasoning when the model supports a thinking toggle.")
                .font(.caption).foregroundStyle(.secondary)
            if engine.supportsMTP && engine.loadedID == modelID {
                Toggle("Multi-token prediction (MTP)", isOn: $mtpEnabled)
                Text(engine.defaultMTPEnabled
                     ? "Can speed up text generation by drafting and verifying extra tokens. On by default; your choice is saved for this model. Image requests run with MTP off."
                     : "Off by default for this model. You can turn it on for text generation; your choice is saved. Image requests run with MTP off.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let validation = validation { Text(validation).font(.caption).foregroundStyle(.red) }
            if let error = engine.errorMessage { Text(error).font(.caption).foregroundStyle(.red) }
            Text(engine.contextCapacityKnown
                 ? "Context defaults to the model's maximum."
                 : "A custom conversation budget sets an upper bound.")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                Button("Restore Defaults") {
                    let defaults = ChatOptions.defaults(contextLimit: engine.contextLimit, outputLimit: engine.outputLimit,
                                                       thinkingBudgetTokens: supportsThinkingBudget ? engine.defaultThinkingBudgetTokens : nil)
                    useModelSystemPrompt = defaults.useModelSystemPrompt
                    systemPrompt = defaults.systemPrompt; thinking = defaults.thinking
                    mtpEnabled = engine.defaultMTPEnabled
                    context = String(defaults.contextTokens)
                    output = TokenLimitDraft(suggested: ChatOptions.suggestedOutputLimit)
                    thinkingBudget = TokenLimitDraft(suggested: ChatOptions.suggestedThinkingBudget,
                                                    applied: defaults.thinkingBudgetTokens)
                }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Apply and New Chat") {
                    guard validation == nil, let count = Int(context) else { return }
                    var options = ChatOptions()
                    options.useModelSystemPrompt = useModelSystemPrompt
                    options.systemPrompt = systemPrompt
                    options.contextTokens = count
                    options.maxNewTokens = output.tokens(maximum: maximumOutputForContext) ?? 0
                    options.thinking = thinking
                    if supportsThinkingBudget {
                        options.thinkingBudgetTokens = thinkingBudget.tokens(maximum: engine.outputLimit)
                    }
                    if engine.configure(options, mtpEnabled: engine.supportsMTP ? mtpEnabled : nil, modelID: modelID) { dismiss() }
                }.buttonStyle(.borderedProminent)
                    .disabled(validation != nil || !engine.modelReady || engine.loadedID != modelID)
            }
        }.padding(24).frame(width: 510)
    }
}

struct GPUMemoryView: View {
    @ObservedObject var engine: EngineController

    var body: some View {
        VStack(alignment: .trailing, spacing: 4) {
            Text(engine.gpuMemoryText)
                .font(.caption).monospacedDigit().foregroundStyle(.secondary)
            ZStack(alignment: .leading) {
                Capsule().fill(.quaternary)
                if let fraction = engine.gpuMemoryFraction {
                    Capsule().fill(engine.gpuMemoryColor.gradient)
                        .frame(width: 120 * min(fraction, 1))
                }
            }.frame(width: 120, height: 5)
        }.fixedSize()
            .help(engine.gpuMemoryHelp)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(engine.gpuMemoryText)
            .accessibilityValue(engine.gpuMemoryHelp)
    }
}

private struct PlaygroundModePicker: View {
    @ObservedObject var engine: EngineController

    var body: some View {
        HStack(spacing: 10) {
            Text("Mode")
                .fixedSize()
                .accessibilityHidden(true)
            HStack(spacing: 0) {
                modeButton(.chat, available: engine.canUseChatMode)
                modeButton(.decision, available: engine.canUseDecisionMode)
            }
            .padding(2)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Mode")
        }
        .fixedSize()
    }

    private func modeButton(_ option: PlaygroundMode, available: Bool) -> some View {
        let selected = engine.mode == option
        let enabled = available && !engine.busy
        return Button {
            engine.changeMode(option)
        } label: {
            Text(option.title)
                .font(.body.weight(selected ? .semibold : .regular))
                .foregroundStyle(selected ? Color.white : Color.primary)
                .frame(width: 78, height: 24)
                .background(selected ? Color.accentColor : Color.clear, in: RoundedRectangle(cornerRadius: 6))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .opacity(enabled ? 1 : 0.55)
        .disabled(!enabled)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct PlaygroundView: View {
    @ObservedObject var engine: EngineController
    let connection: () -> Void
    let manage: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Text("Playground").font(.title3.weight(.semibold))
                Spacer(minLength: 0)
                PlaygroundModePicker(engine: engine)
            }
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                RunningModelLabel(engine: engine).font(.callout.weight(.medium))
                Spacer(minLength: 0)
                GPUMemoryView(engine: engine)
            }
            StatusLine(engine: engine)
            HStack(spacing: 8) {
                if !engine.loadedID.isEmpty || engine.busy {
                    Button("Stop", action: engine.stop).controlSize(.small)
                        .disabled(engine.state == "stopping")
                }
                Button("Change model…", action: manage).controlSize(.small)
                Button("Connections…", action: connection).controlSize(.small)
                Spacer(minLength: 0)
            }
            if let error = engine.errorMessage {
                Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            if engine.mode == .chat { ChatContentView(engine: engine) }
            else {
                ModelMetricsView(engine: engine)
                DecisionView(engine: engine)
            }
        }.padding(20).frame(minWidth: 500, minHeight: 640)
            .onChange(of: engine.selectedID) { engine.clearDecision() }
    }
}

struct DecisionView: View {
    @ObservedObject var engine: EngineController

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 7) {
                    Text(engine.supportsImages ? "Text or image to evaluate" : "Text to evaluate").font(.callout)
                    TextEditor(text: $engine.decisionText).font(.body).frame(minHeight: 100, maxHeight: 150)
                        .padding(5).overlay(RoundedRectangle(cornerRadius: 7).stroke(.quaternary))
                        .accessibilityLabel("Text to evaluate")
                }
                if engine.supportsImages {
                    VStack(alignment: .leading, spacing: 8) {
                        if let image = engine.decisionImage {
                            HStack {
                                AttachmentPreview(image: image)
                                Spacer()
                                Button("Remove Image", action: engine.removeImage)
                            }.padding(10).background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
                        }
                        HStack {
                            Button("Attach Image…", action: engine.selectImage).disabled(!engine.canAttachImage)
                                .help(engine.imageLimits?.help ?? "Attach one PNG or JPEG image, up to 4 MiB.")
                            if engine.attachmentLoading {
                                ProgressView().controlSize(.small)
                                Text("Loading image…").font(.caption).foregroundStyle(.secondary)
                                Button("Cancel", action: engine.removeImage)
                            }
                        }
                        if let limits = engine.imageLimits {
                            Text(limits.summary).font(.caption).foregroundStyle(.secondary).help(limits.help)
                        }
                    }
                }
                VStack(alignment: .leading, spacing: 7) {
                    Text("Question").font(.callout)
                    TextField("Which answer fits this input?", text: $engine.decisionQuestion)
                        .textFieldStyle(.roundedBorder).accessibilityLabel("Decision question")
                }
                VStack(alignment: .leading, spacing: 7) {
                    Text("Answers").font(.callout)
                    TextField("Billing, Support, Sales", text: $engine.decisionAnswers)
                        .textFieldStyle(.roundedBorder).accessibilityLabel("Decision answers")
                    Text("Separate 2–16 answers with commas.").font(.caption).foregroundStyle(.secondary)
                }
                HStack {
                    Text("Results stay in memory").font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button("Run decision", action: engine.decide)
                        .buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command)
                        .disabled(!engine.modelReady || engine.decisionValidation != nil)
                }
                if let result = engine.decisionResult {
                    Divider()
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Result").font(.caption).foregroundStyle(.secondary)
                        Text(result.choice).font(.title3.weight(.medium)).textSelection(.enabled)
                        ForEach(result.answers.indices, id: \.self) { index in
                            HStack(alignment: .firstTextBaseline) {
                                Text(result.answers[index]).fixedSize(horizontal: false, vertical: true)
                                Spacer(minLength: 12)
                                Text(result.probabilities[index], format: .percent.precision(.fractionLength(1)))
                                    .monospacedDigit()
                            }.font(.callout)
                        }
                        Text(engine.decisionCalibrated ? "Probabilities use the model’s saved calibration."
                             : "Shares across these answers; calibration is unverified.")
                            .font(.caption).foregroundStyle(.secondary)
                    }.accessibilityElement(children: .contain)
                }
            }.padding(.vertical, 2)
        }.disabled(engine.busy)
            .onDrop(of: [UTType.fileURL, .png, .jpeg], isTargeted: nil, perform: engine.acceptImageProviders)
            .onPasteCommand(of: [.png, .jpeg]) { _ = engine.acceptImageProviders($0) }
            if engine.state == "deciding" {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(engine.imageProgress.isEmpty ? "Evaluating input…" : engine.imageProgress)
                        .font(.callout).foregroundStyle(.secondary)
                    Spacer()
                    Button("Cancel", action: engine.stop)
                }
            }
        }
            .onChange(of: engine.decisionText) { engine.clearDecision() }
            .onChange(of: engine.decisionQuestion) { engine.clearDecision() }
            .onChange(of: engine.decisionAnswers) { engine.clearDecision() }
    }
}

struct ChatContentView: View {
    @ObservedObject var engine: EngineController
    @FocusState private var composerFocused: Bool
    @State private var advancedOptions = false
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Button("Advanced Options…") { advancedOptions = true }
                    .disabled(!engine.modelReady)
                    .help("Run a model to adjust its chat options.")
                Spacer()
                Button("New Chat") { engine.reset(); composerFocused = true }
                    .disabled(engine.busy || !engine.hasConversation || engine.loadedID != engine.selectedID)
            }
            ModelMetricsView(engine: engine)
            GeometryReader { viewport in
                ScrollViewReader { scroll in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            if engine.messages.isEmpty {
                                VStack(spacing: 10) {
                                    Image(systemName: "bubble.left.and.bubble.right").font(.system(size: 28)).foregroundStyle(.secondary)
                                    Text("Try a conversation").font(.headline)
                                    Text("Run a model in Manage Models, then send a message.")
                                        .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                                }.frame(maxWidth: .infinity).padding(.vertical, 12)
                            }
                            ForEach(engine.messages) { ChatBubble(message: $0) }
                            if engine.state == "generating" {
                                HStack(spacing: 8) {
                                    ProgressView().controlSize(.small)
                                    Text(engine.hasPlaygroundGeneration
                                         ? (engine.imageProgress.isEmpty
                                            ? (engine.generationProgress == nil ? "Preparing request…" : "Generating reply…")
                                            : engine.imageProgress)
                                         : engine.message)
                                        .font(.callout).foregroundStyle(.secondary)
                                    Button("Cancel", action: engine.stop)
                                }.padding(.horizontal, 4)
                            }
                            if !engine.messages.isEmpty {
                                Color.clear.frame(height: 1).id("latest")
                            }
                        }
                        .frame(width: max(0, viewport.size.width - 28))
                        .frame(minHeight: max(0, viewport.size.height - 28),
                               alignment: engine.messages.isEmpty ? .center : .topLeading)
                        .padding(14)
                    }
                    .onChange(of: engine.messages.count) { withAnimation(.easeOut(duration: 0.15)) { scroll.scrollTo("latest", anchor: .bottom) } }
                    .onChange(of: engine.messages.last?.text) {
                        DispatchQueue.main.async { scroll.scrollTo("latest", anchor: .bottom) }
                    }
                    .onChange(of: engine.state) { if engine.state == "generating" { scroll.scrollTo("latest", anchor: .bottom) } }
                }
            }.frame(minHeight: 180, maxHeight: .infinity)
                .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 12))
            if let notice = engine.chatFinishNotice {
                Text(notice).font(.caption).foregroundStyle(.orange)
            }
            if let image = engine.draftImage {
                HStack {
                    AttachmentPreview(image: image)
                    Spacer()
                    Button("Remove Image", action: engine.removeImage).disabled(engine.busy)
                }.padding(10).background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
            } else if engine.conversationImage != nil {
                Text("Image included with each turn. Start a new chat to change it.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if engine.attachmentLoading {
                HStack {
                    ProgressView().controlSize(.small)
                    Text("Loading image…").font(.caption).foregroundStyle(.secondary)
                    Button("Cancel") { engine.removeImage() }
                }
            }
            VStack(alignment: .leading, spacing: 5) {
                ZStack(alignment: .topLeading) {
                    if engine.draft.isEmpty { Text("Message the model…").font(.body).foregroundStyle(.tertiary).padding(.horizontal, 9).padding(.top, 4).allowsHitTesting(false) }
                    TextEditor(text: $engine.draft).font(.body).scrollContentBackground(.hidden).frame(height: 70).padding(4)
                        .focused($composerFocused).disabled(engine.busy).accessibilityLabel("Message")
                        .onKeyPress(keys: [.return], phases: .down) { press in
                            // Let the input method confirm composed text before sending.
                            guard press.modifiers.isEmpty,
                                  (NSApp.keyWindow?.firstResponder as? NSTextInputClient)?.hasMarkedText() != true
                            else { return .ignored }
                            engine.generate()
                            return .handled
                        }
                }.overlay(RoundedRectangle(cornerRadius: 8).stroke(.quaternary))
                Text("↩ to send · ⇧↩ for a newline").font(.caption).foregroundStyle(.secondary)
                    .accessibilityLabel("Return to send. Shift-Return for a newline.")
            }
            HStack {
                Button("Attach Image…", action: engine.selectImage)
                    .disabled(!engine.canAttachImage)
                    .help(engine.supportsImages ? engine.imageLimits?.help ?? "Attach one PNG or JPEG image, up to 4 MiB." : "Run a qualified vision model to attach an image.")
                Text("Conversation stays in memory").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Send") { engine.generate(); composerFocused = true }
                    .buttonStyle(.borderedProminent).keyboardShortcut(.return, modifiers: .command)
                    .disabled(!engine.canSendMessage)
            }
            if engine.supportsImages, let limits = engine.imageLimits {
                Text(limits.summary).font(.caption).foregroundStyle(.secondary).help(limits.help)
            }
        }
            .onDrop(of: [UTType.fileURL, .png, .jpeg], isTargeted: nil, perform: engine.acceptImageProviders)
            .onPasteCommand(of: [.png, .jpeg]) { _ = engine.acceptImageProviders($0) }
            .sheet(isPresented: $advancedOptions) { AdvancedOptionsView(engine: engine) }
            .onAppear { composerFocused = true }
            .onChange(of: engine.state) { if engine.state == "ready" { composerFocused = true } }
    }
}

private final class MenuPanel: NSPanel {
    var onEscape: (() -> Void)?
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
    override func cancelOperation(_ sender: Any?) { onEscape?() }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let engine: EngineController
    private let interface: StarkInterfacePreferences
    private let beginnerSession = BeginnerSetupSession()
    private let beginnerOpenWork = BeginnerOpenWorkStatus()
    private let beginnerOpenCode = BeginnerOpenWorkStatus(client: .openCode)
    private let modelManagement = ModelManagementState()
    private let updater = AppUpdateController()
    private var status: NSStatusItem!
    private let menuPanel = MenuPanel(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    private var localMenuMonitor: Any?
    private var globalMenuMonitor: Any?
    private var modelsWindow: NSWindow?
    private var promptWindow: NSWindow?
    private var connectionWindow: NSWindow?
    private var settingsWindow: NSWindow?
    private var welcomeWindow: NSWindow?
    private var beginnerWindow: NSWindow?
    private var beginnerChatWindow: NSWindow?
    private var windowParents: [ObjectIdentifier: NSWindow] = [:]
    private var terminating = false
    // The panel can be ordered out by AppKit before the status item's action
    // runs, so isVisible alone would reopen it on the same click.
    private var menuIsOpen = false
    private var menuDismissedAt = Date.distantPast

    init(engine: EngineController = EngineController(), interface: StarkInterfacePreferences? = nil) {
        self.engine = engine
        self.interface = interface ?? StarkInterfacePreferences()
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.accessory)
        let menu = NSMenu()
        let applicationItem = NSMenuItem()
        let applicationMenu = NSMenu()
        let showMenu = NSMenuItem(title: "Show Stark Menu", action: #selector(toggle), keyEquivalent: "")
        showMenu.target = self
        applicationMenu.addItem(showMenu)
        let installMenu = NSMenuItem(title: "Add from Source…", action: #selector(showInstall), keyEquivalent: "i")
        installMenu.target = self
        applicationMenu.addItem(installMenu)
        let modelsMenu = NSMenuItem(title: "Manage Models", action: #selector(showModels), keyEquivalent: "m")
        modelsMenu.target = self
        applicationMenu.addItem(modelsMenu)
        let playgroundMenu = NSMenuItem(title: "Playground", action: #selector(showPromptFromMenu), keyEquivalent: "p")
        playgroundMenu.target = self
        applicationMenu.addItem(playgroundMenu)
        let connectionsMenu = NSMenuItem(title: "Connections", action: #selector(showConnectionFromMenu), keyEquivalent: "k")
        connectionsMenu.target = self
        applicationMenu.addItem(connectionsMenu)
        let settingsMenu = NSMenuItem(title: "Settings…", action: #selector(showSettingsFromMenu), keyEquivalent: ",")
        settingsMenu.target = self
        applicationMenu.addItem(settingsMenu)
        applicationMenu.addItem(.separator())
        applicationMenu.addItem(withTitle: "Quit Stark", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        applicationItem.submenu = applicationMenu
        menu.addItem(applicationItem)
        let editItem = NSMenuItem()
        let edit = NSMenu(title: "Edit")
        for (title, action, key) in [("Undo", "undo:", "z"), ("Cut", "cut:", "x"),
                                      ("Copy", "copy:", "c"), ("Paste", "paste:", "v"),
                                      ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: title, action: Selector(action), keyEquivalent: key)
        }
        editItem.submenu = edit; menu.addItem(editItem)
        NSApplication.shared.mainMenu = menu
        status = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let url = Bundle.main.url(forResource: "MenuBarTemplate", withExtension: "png"), let icon = NSImage(contentsOf: url) {
            let ratio = icon.size.height / icon.size.width
            icon.size = NSSize(width: 24, height: 24 * ratio); icon.isTemplate = true
            status.button?.image = icon
        } else { status.button?.title = "Stark" }
        status.button?.toolTip = "Stark"
        status.button?.setAccessibilityLabel("Stark menu bar")
        status.button?.target = self; status.button?.action = #selector(toggle)
        status.button?.sendAction(on: [.leftMouseUp, .rightMouseUp])
        menuPanel.level = .popUpMenu
        menuPanel.isOpaque = false
        menuPanel.backgroundColor = .clear
        menuPanel.hasShadow = true
        menuPanel.isReleasedWhenClosed = false
        menuPanel.isRestorable = false
        menuPanel.collectionBehavior = [.transient, .moveToActiveSpace, .fullScreenAuxiliary]
        menuPanel.onEscape = { [weak self] in self?.dismissMenu() }
        menuPanel.contentViewController = NSHostingController(rootView: MenuView(
            engine: engine, updater: updater,
            manage: { [weak self] in self?.showModels() },
            console: { [weak self] in self?.showPrompt() },
            connection: { [weak self] in self?.showConnection() },
            metricsLayoutChanged: { [weak self] in
                DispatchQueue.main.async { self?.resizeMenuForUpdate() }
            },
            settings: { [weak self] in self?.showSettings() })
            .onChange(of: updater.message) { [weak self] _, _ in
                DispatchQueue.main.async { self?.resizeMenuForUpdate() }
            }
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 13))
            .clipShape(RoundedRectangle(cornerRadius: 13)))
        engine.onModelInventory = { [weak self] in
            guard let self else { return }
            self.interface.resolveInitialMode(hasInstalledModels: !self.engine.models.isEmpty)
        }
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(desktopAppLaunched(_:)),
                                                          name: NSWorkspace.didLaunchApplicationNotification, object: nil)
        engine.start()
        updater.startAutomaticChecks()
        DispatchQueue.main.async { [weak self] in self?.showWelcomeIfNeeded() }
    }

    private func showWelcomeIfNeeded() {
        let defaults = UserDefaults.standard
        let key = "starkWelcomeCompleted"
        guard !defaults.bool(forKey: key), welcomeWindow == nil else { return }
        let view = WelcomeView { [weak self] mode in
            guard let self else { return }
            self.interface.select(mode)
            defaults.set(true, forKey: key)
            self.welcomeWindow?.close()
            self.welcomeWindow = nil
        }
        let result = window(title: "Welcome to Stark", view: view, resizable: false, customChrome: true)
        welcomeWindow = result
        present(result)
    }

    @objc private func desktopAppLaunched(_ notification: Notification) {
        if let application = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
           application.bundleIdentifier == DesktopClient.openCode.bundleID {
            engine.desktopConnections.openCode.scheduleRecovery()
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag { toggle() }
        // Handle app reopens here; AppKit must not bring unrelated Stark windows
        // forward or open the Playground as a side effect of activation.
        return false
    }

    @objc private func toggle() {
        if menuIsOpen { dismissMenu(); return }
        // A click that just dismissed the panel must not reopen it, whether
        // the dismissal came from AppKit, an event monitor or a second action.
        guard Date().timeIntervalSince(menuDismissedAt) > 0.35 else { return }
        updater.checkIfNeeded()
        guard positionMenu() else { return }
        menuPanel.makeKeyAndOrderFront(nil)
        menuIsOpen = true
        updateMenuHighlight()
        localMenuMonitor = NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .keyDown]) { [weak self] event in
            guard let self else { return event }
            if event.type == .keyDown {
                if event.keyCode == 53 { self.dismissMenu(); return nil }
            } else if event.window !== self.menuPanel && event.window !== self.status?.button?.window {
                self.dismissMenu()
            }
            return event
        }
        globalMenuMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown]) { [weak self] _ in
            self?.dismissMenu()
        }
    }

    @discardableResult
    private func positionMenu() -> Bool {
        guard let button = status?.button, let statusWindow = button.window,
              let screen = statusWindow.screen else { return false }
        let buttonFrame = statusWindow.convertToScreen(button.convert(button.bounds, to: nil))
        let safe = screen.visibleFrame.insetBy(dx: 8, dy: 8)
        let size = menuPanel.contentView?.fittingSize ?? NSSize(width: 350, height: 350)
        let width = min(size.width, safe.width)
        let height = min(size.height, safe.height)
        // Match MeeCP's visible status-item highlight edge (two points outside its window).
        let x = min(max(statusWindow.frame.minX - 2, safe.minX), safe.maxX - width)
        let top = min(max(buttonFrame.minY - 5, safe.minY + height), safe.maxY)
        menuPanel.setFrame(NSRect(x: x, y: top - height, width: width, height: height), display: true)
        return true
    }

    private func updateMenuHighlight() {
        status?.button?.highlight(menuPanel.isVisible)
        // AppKit clears the button's tracking highlight after dispatching its action.
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.status?.button?.highlight(self.menuPanel.isVisible)
        }
    }

    private func resizeMenuForUpdate() {
        guard menuPanel.isVisible else { return }
        positionMenu()
    }

    private func dismissMenu() {
        menuIsOpen = false
        menuDismissedAt = Date()
        menuPanel.orderOut(nil)
        if let monitor = localMenuMonitor { NSEvent.removeMonitor(monitor); localMenuMonitor = nil }
        if let monitor = globalMenuMonitor { NSEvent.removeMonitor(monitor); globalMenuMonitor = nil }
        updateMenuHighlight()
    }

    @objc private func showInstall() {
        presentModels(tab: .installModel)
    }

    @objc private func showModels() {
        presentModels()
    }

    @objc private func showPromptFromMenu() { showPrompt() }
    @objc private func showConnectionFromMenu() { showConnection() }
    @objc private func showSettingsFromMenu() { showSettings() }

    private func presentModels(tab: ModelsSheetTab? = nil, parent: NSWindow? = nil) {
        let origin = parent ?? navigationSource
        if tab != nil {
            beginnerWindow?.orderOut(nil); beginnerChatWindow?.orderOut(nil)
        }
        dismissMenu()
        if let tab = tab { modelManagement.tab = tab }
        else if modelsWindow?.isVisible != true { modelManagement.tab = .initial }
        engine.requestModelFamilies()
        if modelsWindow?.isVisible != true {
            let view = ModelsView(engine: engine, navigation: modelManagement,
                                  onDone: { [weak self] in self?.finishManagingModels() },
                                  onRun: { [weak self] identifier in self?.runSavedModel(identifier) },
                                  guidedSetup: { [weak self] in self?.showBeginner(parent: self?.menuPanel) },
                                  initialMode: interface.mode)
            if let modelsWindow = modelsWindow {
                modelsWindow.contentViewController = NSHostingController(rootView: view)
            } else {
                modelsWindow = window(title: "Stark — Models", view: view, resizable: false)
                modelsWindow?.delegate = self
            }
        }
        present(modelsWindow, from: origin)
    }

    private func finishManagingModels() {
        engine.clearInstallFeedback()
        modelsWindow?.close()
    }

    private func runSavedModel(_ identifier: String) {
        engine.runModel(id: identifier)
    }

    func windowWillClose(_ notification: Notification) {
        guard let closing = notification.object as? NSWindow else { return }
        if closing === modelsWindow {
            engine.cancelModelCatalog()
            engine.clearInstallFeedback()
        }
        let parent = removeWindowParent(of: closing)
        guard !terminating, let parent else { return }
        if parent === menuPanel {
            if !menuPanel.isVisible { toggle() }
        } else if parent.isVisible {
            present(parent)
        } else if !menuPanel.isVisible { toggle() }
    }

    private func removeWindowParent(of closing: NSWindow) -> NSWindow? {
        let parent = windowParents.removeValue(forKey: ObjectIdentifier(closing))
        // Closing an ancestor must not later resurrect it when its child closes.
        for (identifier, candidate) in windowParents where candidate === closing {
            windowParents[identifier] = parent ?? menuPanel
        }
        return parent
    }

    private func showPrompt() {
        let origin = navigationSource
        dismissMenu()
        if promptWindow == nil {
            promptWindow = window(title: "Stark — Playground",
                                  view: PlaygroundView(engine: engine,
                                                       connection: { [weak self] in self?.showConnection() },
                                                       manage: { [weak self] in self?.showModels() }), resizable: true)
            promptWindow?.contentMinSize = NSSize(width: 520, height: 720)
            promptWindow?.setContentSize(NSSize(width: 560, height: 750))
            promptWindow?.delegate = self
        }
        present(promptWindow, from: origin)
    }

    private func showConnection() {
        let origin = navigationSource
        dismissMenu()
        let view = ConnectionDetailsView(engine: engine,
                                         manage: { [weak self] in self?.showModels() },
                                         close: { [weak self] in self?.connectionWindow?.close() },
                                         initialMode: interface.mode)
        if connectionWindow == nil {
            connectionWindow = window(title: "Stark — Connections", view: view, resizable: false, customChrome: true)
            connectionWindow?.delegate = self
        } else {
            // Reset the inspected model so each opening defaults to the running model.
            connectionWindow?.contentViewController = NSHostingController(rootView: view)
        }
        present(connectionWindow, from: origin)
    }

    private func showSettings() {
        let origin = navigationSource
        dismissMenu()
        if settingsWindow == nil {
            let view = SettingsView(engine: engine, updater: updater,
                                    close: { [weak self] in self?.settingsWindow?.close() })
            settingsWindow = window(title: "Stark — Settings", view: view, resizable: false)
            settingsWindow?.delegate = self
        }
        present(settingsWindow, from: origin)
    }

    private var beginnerHost: BeginnerSetupHost {
        BeginnerSetupHost(engine: engine, openWork: engine.desktopConnections.openWork, openCode: engine.desktopConnections.openCode,
            session: beginnerSession, interface: interface, observation: beginnerOpenWork, openCodeObservation: beginnerOpenCode,
            selectInterface: { [weak self] in self?.selectInterface($0) },
            openChat: { [weak self] in self?.showBeginnerChat() })
    }

    private func showBeginner(parent: NSWindow? = nil) {
        let origin = parent ?? navigationSource
        dismissMenu()
        if beginnerWindow == nil {
            beginnerWindow = makeBeginnerWindow()
        }
        present(beginnerWindow, from: origin)
    }

    private func makeBeginnerWindow() -> NSWindow {
        let result = window(title: "Stark — Guided Setup", view: beginnerHost, resizable: true)
        // Set AppKit's initial size explicitly: SwiftUI's ideal size is not
        // applied reliably when the hosting controller contains a ScrollView.
        result.setContentSize(NSSize(width: 700, height: 800))
        if let screen = result.screen ?? NSScreen.main {
            var frame = result.frame
            frame.size.width = min(frame.width, screen.visibleFrame.width)
            frame.size.height = min(frame.height, screen.visibleFrame.height)
            result.setFrame(frame, display: false)
        }
        result.center()
        return result
    }

    private func showBeginnerChat() {
        let origin = navigationSource
        dismissMenu()
        if beginnerChatWindow == nil {
            let view = BeginnerChatView(engine: engine, interface: interface,
                selectInterface: { [weak self] in self?.selectInterface($0) },
                setup: { [weak self] in self?.showBeginner() },
                tryAnotherModel: { [weak self] in
                    guard let self else { return }
                    self.beginnerOpenWork.refresh(engine: self.engine)
                    self.beginnerSession.beginAnotherModel(snapshot: self.beginnerHost.snapshot)
                    self.showBeginner()
                })
            beginnerChatWindow = window(title: "Stark — Chat", view: view, resizable: true)
        }
        present(beginnerChatWindow, from: origin)
    }

    private func interfaceDidChange() {
        // The main-menu picker changes mode without opening a window. Close
        // advanced connection controls when returning to the beginner interface.
        if interface.mode == .beginner { connectionWindow?.orderOut(nil) }
    }

    private func selectInterface(_ mode: StarkInterfaceMode) {
        interface.select(mode)
        if mode == .beginner {
            modelsWindow?.orderOut(nil); promptWindow?.orderOut(nil); connectionWindow?.orderOut(nil)
            showBeginner(parent: menuPanel)
        } else {
            beginnerWindow?.orderOut(nil); beginnerChatWindow?.orderOut(nil)
            presentModels(parent: menuPanel)
        }
    }

    private func window<V: View>(title: String, view: V, resizable: Bool, customChrome: Bool = false) -> NSWindow {
        let result = NSWindow(contentViewController: NSHostingController(rootView: view))
        result.title = title
        result.styleMask = resizable ? [.titled, .closable, .miniaturizable, .resizable] : [.titled, .closable]
        if customChrome {
            result.styleMask.insert(.fullSizeContentView)
            result.titleVisibility = .hidden
            result.titlebarAppearsTransparent = true
            result.isMovableByWindowBackground = true
        }
        result.isReleasedWhenClosed = false
        result.isRestorable = false
        result.disableSnapshotRestoration()
        result.delegate = self
        result.center()
        return result
    }

    private var navigationSource: NSWindow? {
        if menuPanel.isVisible { return menuPanel }
        let managed = [modelsWindow, promptWindow, connectionWindow, settingsWindow, welcomeWindow, beginnerWindow, beginnerChatWindow].compactMap { $0 }
        return managed.first { $0 === NSApplication.shared.keyWindow && $0.isVisible }
            ?? managed.first { $0 === NSApplication.shared.mainWindow && $0.isVisible }
    }

    private func rememberWindowParent(_ window: NSWindow, from parent: NSWindow) {
        guard parent !== window else { return }
        let previousParent = windowParents[ObjectIdentifier(window)] ?? menuPanel
        var ancestor = parent
        var visited = Set<ObjectIdentifier>()
        while visited.insert(ObjectIdentifier(ancestor)).inserted,
              let next = windowParents[ObjectIdentifier(ancestor)] {
            if next === window {
                // Reopening an ancestor from its child reverses that link.
                windowParents[ObjectIdentifier(ancestor)] = previousParent
                break
            }
            ancestor = next
        }
        windowParents[ObjectIdentifier(window)] = parent
    }

    private func present(_ window: NSWindow?, from parent: NSWindow? = nil) {
        guard let window else { return }
        if let parent { rememberWindowParent(window, from: parent) }
        let wasVisible = window.isVisible
        // Select the requested key/main window before activation. AppKit's
        // default activation brings those windows forward; never activate all.
        window.makeKeyAndOrderFront(nil)
        // SwiftUI's hosting content settles to its final size only after the
        // window is on screen, so center afterwards and keep centering while
        // the size changes instead of centering once at the wrong size.
        if !wasVisible {
            centerOnScreen(window)
            settleAndCenter(window)
        }
        NSRunningApplication.current.activate(options: [])
    }

    private func settleAndCenter(_ window: NSWindow, lastSize: NSSize? = nil, remaining: Int = 10) {
        guard remaining > 0 else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.02) { [weak self, weak window] in
            guard let self, let window, window.isVisible else { return }
            let size = window.frame.size
            self.centerOnScreen(window)
            if size != lastSize {
                self.settleAndCenter(window, lastSize: size, remaining: remaining - 1)
            }
        }
    }

    /// Center a window on the screen it opens on, clamped to that screen's
    /// visible frame so the title bar and edges stay on screen.
    private func centerOnScreen(_ window: NSWindow) {
        guard let screen = window.screen ?? menuPanel.screen ?? NSScreen.main else { return }
        let visible = screen.visibleFrame
        var frame = window.frame
        frame.origin.x = visible.minX + (visible.width - frame.width) / 2
        frame.origin.y = visible.minY + (visible.height - frame.height) / 2
        if frame.width <= visible.width {
            frame.origin.x = min(max(frame.origin.x, visible.minX), visible.maxX - frame.width)
        }
        if frame.height <= visible.height {
            frame.origin.y = min(max(frame.origin.y, visible.minY), visible.maxY - frame.height)
        }
        window.setFrame(frame, display: false)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        terminating = true
        return .terminateNow
    }
    func applicationWillTerminate(_ notification: Notification) {
        NSWorkspace.shared.notificationCenter.removeObserver(self, name: NSWorkspace.didLaunchApplicationNotification, object: nil)
        updater.prepareForTermination()
        engine.shutdown()
    }
}

@main
struct StarkApplication {
    @MainActor
    static func main() {
        let application = NSApplication.shared
        let delegate = AppDelegate()
        application.delegate = delegate
        application.run()
        withExtendedLifetime(delegate) {}
    }
}

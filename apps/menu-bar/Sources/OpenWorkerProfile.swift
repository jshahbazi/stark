import Darwin
import Foundation

/// Configures OpenWorker's supported built-in OpenAI provider in a
/// Stark-specific OpenWorker state directory. The dedicated grant bearer is
/// the ownership proof and is never logged or copied into Stark's master-key
/// storage.
struct OpenWorkerProfile {
    static let providerProfile = "provider:openai"
    static let ownershipField = "stark_owner"
    static let ownershipMarker = "com.starkengine.openworker-profile/v1"
    static let endpointReceiptField = "stark_expected_base_url"

    enum Failure: Error, Equatable, LocalizedError {
        case invalidInput
        case engineRunning
        case secretStoreBusy
        case malformedState
        case ownershipConflict
        case unsafeFile
        case ioFailure

        var errorDescription: String? {
            switch self {
            case .invalidInput: return "OpenWorker setup received an invalid endpoint, model, or grant."
            case .engineRunning: return "OpenWorker is running. Close it normally and retry Stark setup."
            case .secretStoreBusy: return "OpenWorker is updating its credentials. Retry Stark setup shortly."
            case .malformedState: return "OpenWorker's saved settings are unreadable. They were left unchanged."
            case .ownershipConflict: return "OpenWorker's OpenAI profile is owned by another setup. It was left unchanged."
            case .unsafeFile: return "OpenWorker's profile path contains an unsafe file or symbolic link."
            case .ioFailure: return "OpenWorker's profile could not be updated safely."
            }
        }
    }

    enum Change: Equatable {
        case changed
        case unchanged
    }

    let directory: URL

    init(directory: URL) {
        self.directory = directory.standardizedFileURL
    }

    /// Configure OpenWorker's normal `openai` provider for Stark's local
    /// OpenAI-compatible endpoint and expose its real model ID in the picker.
    /// The operation is retryable after interruption. Call only with a
    /// dedicated profile credential.
    @discardableResult
    func install(baseURL: String, modelID: String, bearer: String) throws -> Change {
        let endpoint = try Self.validatedEndpoint(baseURL)
        let model = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty, !model.contains("\n"), !model.contains("\r"),
              APICredentialStore.valid(bearer) else { throw Failure.invalidInput }
        // Preserve the exact provider model ID. OpenWorker strips one known
        // provider prefix at dispatch; a model ID containing `:` must remain
        // opaque rather than being mistaken for another provider.
        let pickerModel = "openai:\(model)"

        // A matching profile with its actual picker/default values is a no-op
        // even while OpenWorker is active. The preferences read is best-effort:
        // if OpenWorker is mid-write, the engine lock below makes us retry
        // after it exits instead of modifying its in-memory state.
        if try isComplete(endpoint: endpoint, model: pickerModel, bearer: bearer) {
            return .unchanged
        }

        return try withLock("engine.lock", busy: .engineRunning) {
            try withLock("secrets.json.lock", busy: .secretStoreBusy) {
                var secrets = try readObject("secrets.json")
                var prefs = try readObject("prefs.json")
                var profile = try dictionary(secrets[Self.providerProfile] ?? [:])
                if !profile.isEmpty {
                    guard profile[Self.ownershipField] as? String == Self.ownershipMarker,
                          let stored = profile["api_key"] as? String,
                          Self.constantTimeEqual(stored, bearer) else {
                        throw Failure.ownershipConflict
                    }
                }

                var models = try stringArray(prefs["models"] ?? [])
                let alreadyComplete = profile["base_url"] as? String == endpoint
                    && prefs["default_model"] as? String == pickerModel
                    && models.contains(pickerModel)
                if alreadyComplete { return .unchanged }

                profile["api_key"] = bearer
                profile["base_url"] = endpoint
                profile[Self.ownershipField] = Self.ownershipMarker
                profile[Self.endpointReceiptField] = endpoint
                secrets[Self.providerProfile] = profile
                try writeObject(secrets, to: "secrets.json")

                if !models.contains(pickerModel) { models.append(pickerModel) }
                prefs["models"] = models
                prefs["default_model"] = pickerModel
                try writeObject(prefs, to: "prefs.json")
                return .changed
            }
        }
    }

    /// Revoke this profile's grant by removing its owned API key. The app's
    /// chats, model picker and other settings remain as history. Backend-side
    /// bearer revocation should happen before or alongside this local cleanup.
    @discardableResult
    func remove(bearer: String) throws -> Change {
        guard APICredentialStore.valid(bearer) else { throw Failure.invalidInput }
        return try withLock("secrets.json.lock", busy: .secretStoreBusy) {
            var secrets = try readObject("secrets.json")
            guard var profile = try optionalDictionary(secrets[Self.providerProfile]) else {
                return .unchanged
            }
            guard profile[Self.ownershipField] as? String == Self.ownershipMarker else { return .unchanged }

            if let stored = profile["api_key"] as? String {
                if Self.constantTimeEqual(stored, bearer) {
                    profile.removeValue(forKey: "api_key")
                } else {
                    // This may be a user-replaced credential. The caller can
                    // finish Disconnect without touching that credential; a
                    // matching grant can still clean up later.
                    return .unchanged
                }
            } else if profile["api_key"] != nil {
                return .unchanged
            }
            if profile["base_url"] as? String == profile[Self.endpointReceiptField] as? String {
                profile.removeValue(forKey: "base_url")
            }
            profile.removeValue(forKey: Self.ownershipField)
            profile.removeValue(forKey: Self.endpointReceiptField)
            if profile.isEmpty {
                secrets.removeValue(forKey: Self.providerProfile)
            } else {
                secrets[Self.providerProfile] = profile
            }
            try writeObject(secrets, to: "secrets.json")
            return .changed
        }
    }

    /// Verify that this private profile still contains exactly Stark's grant
    /// at the endpoint for its current session. A missing or user-replaced key
    /// is reported as false without exposing any credential value.
    func hasCredential(baseURL: String, bearer: String) throws -> Bool {
        let endpoint = try Self.validatedEndpoint(baseURL)
        guard APICredentialStore.valid(bearer) else { throw Failure.invalidInput }
        return try withLock("secrets.json.lock", busy: .secretStoreBusy) {
            let secrets = try readObject("secrets.json")
            guard let profile = try optionalDictionary(secrets[Self.providerProfile]),
                  profile[Self.ownershipField] as? String == Self.ownershipMarker,
                  profile["base_url"] as? String == endpoint,
                  let stored = profile["api_key"] as? String else { return false }
            return Self.constantTimeEqual(stored, bearer)
        }
    }

    private func isComplete(endpoint: String, model: String, bearer: String) throws -> Bool {
        try withLock("secrets.json.lock", busy: .secretStoreBusy) {
            let secrets = try readObject("secrets.json")
            guard let profile = try optionalDictionary(secrets[Self.providerProfile]) else { return false }
            guard profile[Self.ownershipField] as? String == Self.ownershipMarker,
                  let stored = profile["api_key"] as? String,
                  Self.constantTimeEqual(stored, bearer) else {
                throw Failure.ownershipConflict
            }
            guard profile["base_url"] as? String == endpoint else { return false }
            // A partial or concurrent prefs write yields false here; the
            // engine-lock attempt then refuses to edit until the app exits.
            guard let prefs = try? readObject("prefs.json") else { return false }
            let models = try stringArray(prefs["models"] ?? [])
            return prefs["default_model"] as? String == model && models.contains(model)
        }
    }

    private func withLock<T>(_ name: String, busy: Failure, _ body: () throws -> T) throws -> T {
        try ensureDirectory()
        let fd = open(directory.appendingPathComponent(name).path,
                      O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, mode_t(S_IRUSR | S_IWUSR))
        guard fd >= 0 else { throw Failure.ioFailure }
        defer { _ = close(fd) }  // Closing releases flock.
        var info = stat()
        guard fstat(fd, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG else { throw Failure.unsafeFile }
        let deadline = ProcessInfo.processInfo.systemUptime + 2
        while flock(fd, LOCK_EX | LOCK_NB) != 0 {
            guard errno == EWOULDBLOCK || errno == EAGAIN else { throw Failure.ioFailure }
            guard busy == .secretStoreBusy, ProcessInfo.processInfo.systemUptime < deadline else { throw busy }
            usleep(50_000)
        }
        return try body()
    }

    private func ensureDirectory() throws {
        guard directory.isFileURL, directory.path.hasPrefix("/"), !hasSymlinkComponent(directory) else {
            throw Failure.unsafeFile
        }
        do {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        } catch { throw Failure.ioFailure }
        guard chmod(directory.path, mode_t(S_IRWXU)) == 0 else { throw Failure.ioFailure }
    }

    private func hasSymlinkComponent(_ url: URL) -> Bool {
        var current = URL(fileURLWithPath: "/", isDirectory: true)
        for part in url.standardizedFileURL.pathComponents.dropFirst() {
            current.appendPathComponent(part)
            var info = stat()
            guard lstat(current.path, &info) == 0, (info.st_mode & S_IFMT) == S_IFLNK else { continue }
            // macOS exposes these two fixed aliases by default. Allow only
            // their canonical system targets; arbitrary path symlinks remain
            // rejected so a profile cannot be redirected elsewhere.
            let allowedTarget: String?
            switch current.path {
            case "/var": allowedTarget = "private/var"
            case "/tmp": allowedTarget = "private/tmp"
            default: allowedTarget = nil
            }
            guard let allowedTarget,
                  (try? FileManager.default.destinationOfSymbolicLink(atPath: current.path)) == allowedTarget else {
                return true
            }
        }
        return false
    }

    private func readObject(_ name: String) throws -> [String: Any] {
        let url = directory.appendingPathComponent(name)
        var info = stat()
        if lstat(url.path, &info) != 0 {
            if errno == ENOENT { return [:] }
            throw Failure.ioFailure
        }
        guard (info.st_mode & S_IFMT) == S_IFREG,
              info.st_size >= 0, info.st_size <= 32 * 1024 * 1024 else { throw Failure.unsafeFile }
        if name == "secrets.json", info.st_mode & mode_t(S_IRWXG | S_IRWXO) != 0 {
            throw Failure.unsafeFile
        }
        do {
            let data = try Data(contentsOf: url, options: [.mappedIfSafe])
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw Failure.malformedState
            }
            return object
        } catch let failure as Failure { throw failure }
        catch { throw Failure.malformedState }
    }

    private func writeObject(_ object: [String: Any], to name: String) throws {
        let destination = directory.appendingPathComponent(name)
        var info = stat()
        if lstat(destination.path, &info) == 0 {
            guard (info.st_mode & S_IFMT) == S_IFREG else { throw Failure.unsafeFile }
        } else if errno != ENOENT { throw Failure.ioFailure }

        let data: Data
        do {
            data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        } catch { throw Failure.malformedState }

        var template = (directory.appendingPathComponent(".stark-\(name).XXXXXX").path + "\0")
            .utf8CString
        let fd = template.withUnsafeMutableBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return Int32(-1) }
            return mkstemp(base)
        }
        guard fd >= 0 else { throw Failure.ioFailure }
        let temporary = template.withUnsafeBufferPointer { buffer in
            String(cString: buffer.baseAddress!)
        }
        var succeeded = false
        defer {
            _ = close(fd)
            if !succeeded { _ = unlink(temporary) }
        }
        guard fchmod(fd, mode_t(S_IRUSR | S_IWUSR)) == 0 else { throw Failure.ioFailure }
        try data.withUnsafeBytes { raw in
            guard let start = raw.baseAddress else { throw Failure.ioFailure }
            var offset = 0
            while offset < raw.count {
                let count = write(fd, start.advanced(by: offset), raw.count - offset)
                if count < 0 {
                    if errno == EINTR { continue }
                    throw Failure.ioFailure
                }
                offset += count
            }
        }
        guard fsync(fd) == 0, rename(temporary, destination.path) == 0 else {
            throw Failure.ioFailure
        }
        succeeded = true
        let directoryFD = open(directory.path, O_RDONLY | O_DIRECTORY)
        if directoryFD >= 0 { _ = fsync(directoryFD); _ = close(directoryFD) }
    }

    private func dictionary(_ value: Any) throws -> [String: Any] {
        guard let result = value as? [String: Any] else { throw Failure.malformedState }
        return result
    }

    private func optionalDictionary(_ value: Any?) throws -> [String: Any]? {
        guard let value else { return nil }
        return try dictionary(value)
    }

    private func stringArray(_ value: Any) throws -> [String] {
        guard let result = value as? [String] else {
            throw Failure.malformedState
        }
        return result
    }

    private static func validatedEndpoint(_ raw: String) throws -> String {
        guard var components = URLComponents(string: raw.trimmingCharacters(in: .whitespacesAndNewlines)),
              let scheme = components.scheme?.lowercased(),
              let host = components.host?.lowercased(),
              components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil else { throw Failure.invalidInput }
        guard scheme == "http", host == "127.0.0.1",
              let port = components.port, (1...65535).contains(port),
              components.path.trimmingCharacters(in: CharacterSet(charactersIn: "/")) == "v1" else {
            throw Failure.invalidInput
        }
        components.path = "/v1"
        guard let result = components.string else { throw Failure.invalidInput }
        return result
    }

    private static func constantTimeEqual(_ lhs: String, _ rhs: String) -> Bool {
        let a = Array(lhs.utf8), b = Array(rhs.utf8)
        guard a.count == b.count else { return false }
        var difference: UInt8 = 0
        for index in a.indices { difference |= a[index] ^ b[index] }
        return difference == 0
    }
}

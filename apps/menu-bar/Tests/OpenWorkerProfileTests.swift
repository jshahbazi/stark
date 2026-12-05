import Darwin
import Foundation

private enum CheckFailure: Error { case failed }

private func check(_ value: Bool) throws {
    guard value else { throw CheckFailure.failed }
}

private struct Fixture {
    let root: URL
    let profile: OpenWorkerProfile
    let secrets: URL
    let prefs: URL
    let bearer = String(repeating: "a", count: 64)

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("stark-openworker-profile-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        profile = OpenWorkerProfile(directory: root)
        secrets = root.appendingPathComponent("secrets.json")
        prefs = root.appendingPathComponent("prefs.json")
    }

    func write(_ value: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]).write(to: url)
        _ = chmod(url.path, mode_t(S_IRUSR | S_IWUSR))
    }

    func object(_ url: URL) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
    }

    func cleanup() { try? FileManager.default.removeItem(at: root) }
}

@main
struct OpenWorkerProfileTests {
    static func main() {
        do {
            guard CommandLine.arguments.count == 2 else { exit(2) }
            try run(CommandLine.arguments[1])
        } catch { exit(1) }
    }

    private static func run(_ scenario: String) throws {
        let f = try Fixture()
        defer { f.cleanup() }
        switch scenario {
        case "install":
            try f.write(["unrelated": ["keep": true], "provider:anthropic": ["api_key": "other"]], to: f.secrets)
            try f.write(["models": ["other-model"], "default_model": "other-model", "theme": "dark"], to: f.prefs)
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                            bearer: f.bearer) == .changed)
            let secret = try f.object(f.secrets)
            let openai = secret["provider:openai"] as! [String: Any]
            try check(openai["api_key"] as? String == f.bearer)
            try check(openai["base_url"] as? String == "http://127.0.0.1:8765/v1")
            try check(openai[OpenWorkerProfile.ownershipField] as? String == OpenWorkerProfile.ownershipMarker)
            try check(openai[OpenWorkerProfile.endpointReceiptField] as? String == "http://127.0.0.1:8765/v1")
            try check(try f.profile.hasCredential(baseURL: "http://127.0.0.1:8765/v1", bearer: f.bearer))
            try check(!(try f.profile.hasCredential(baseURL: "http://127.0.0.1:8766/v1", bearer: f.bearer)))
            try check((secret["provider:anthropic"] as? [String: Any])?["api_key"] as? String == "other")
            try check(secret["unrelated"] != nil)
            let prefs = try f.object(f.prefs)
            try check(prefs["models"] as? [String] == ["other-model", "openai:stark-model"])
            try check(prefs["default_model"] as? String == "openai:stark-model")
            try check(prefs["theme"] as? String == "dark")
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                            bearer: f.bearer) == .unchanged)
        case "reconnect":
            try f.write(["models": ["openai:anthropic:fixture"], "default_model": "old"], to: f.prefs)
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "anthropic:fixture",
                                            bearer: f.bearer) == .changed)
            let prefs = try f.object(f.prefs)
            try check(prefs["models"] as? [String] == ["openai:anthropic:fixture"])
            try check(prefs["default_model"] as? String == "openai:anthropic:fixture")
        case "remove":
            try f.write(["models": ["openai:stark-model", "other-model"], "default_model": "openai:stark-model",
                         "history": ["untouched"]], to: f.prefs)
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                            bearer: f.bearer) == .changed)
            let beforePrefs = try Data(contentsOf: f.prefs)
            try check(try f.profile.remove(bearer: f.bearer) == .changed)
            try check(try Data(contentsOf: f.prefs) == beforePrefs)
            let secret = try f.object(f.secrets)
            try check(secret["provider:openai"] == nil)
            try check(try f.profile.remove(bearer: f.bearer) == .unchanged)
            let nextBearer = String(repeating: "b", count: 64)
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                            bearer: nextBearer) == .changed)
        case "wrong-owner":
            try f.write(["provider:openai": ["api_key": f.bearer, "base_url": "http://127.0.0.1:8765/v1"]], to: f.secrets)
            try check(try f.profile.remove(bearer: f.bearer) == .unchanged)
            do {
                _ = try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                          bearer: f.bearer)
                throw CheckFailure.failed
            } catch OpenWorkerProfile.Failure.ownershipConflict {}
        case "wrong-token":
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                            bearer: f.bearer) == .changed)
            try check(try f.profile.remove(bearer: String(repeating: "b", count: 64)) == .unchanged)
            let unchanged = try f.object(f.secrets)["provider:openai"] as! [String: Any]
            try check(unchanged["api_key"] as? String == f.bearer)
        case "foreign-replacement":
            try check(try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                            bearer: f.bearer) == .changed)
            var secret = try f.object(f.secrets)
            var provider = secret["provider:openai"] as! [String: Any]
            provider["api_key"] = String(repeating: "b", count: 64)
            secret["provider:openai"] = provider
            try f.write(secret, to: f.secrets)
            try check(try f.profile.remove(bearer: f.bearer) == .unchanged)
            let remaining = try f.object(f.secrets)["provider:openai"] as! [String: Any]
            try check(remaining["api_key"] as? String == String(repeating: "b", count: 64))
            try check(remaining["base_url"] as? String == "http://127.0.0.1:8765/v1")
            try check(remaining[OpenWorkerProfile.ownershipField] as? String == OpenWorkerProfile.ownershipMarker)
        case "foreign-profile":
            try f.write(["provider:openai": ["api_key": String(repeating: "b", count: 64),
                                               "base_url": "https://api.openai.com/v1"]], to: f.secrets)
            try check(try f.profile.remove(bearer: f.bearer) == .unchanged)
            try check((try f.object(f.secrets))["provider:openai"] != nil)
        case "malformed":
            try Data("{broken".utf8).write(to: f.prefs)
            do {
                _ = try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                          bearer: f.bearer)
                throw CheckFailure.failed
            } catch OpenWorkerProfile.Failure.malformedState {}
            try check(!FileManager.default.fileExists(atPath: f.secrets.path))
        case "engine-busy":
            FileManager.default.createFile(atPath: f.root.appendingPathComponent("engine.lock").path,
                                           contents: Data())
            let fd = open(f.root.appendingPathComponent("engine.lock").path, O_RDWR)
            try check(fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0)
            defer { _ = flock(fd, LOCK_UN); _ = close(fd) }
            do {
                _ = try f.profile.install(baseURL: "http://127.0.0.1:8765/v1", modelID: "stark-model",
                                          bearer: f.bearer)
                throw CheckFailure.failed
            } catch OpenWorkerProfile.Failure.engineRunning {}
        case "invalid-endpoint":
            do {
                _ = try f.profile.install(baseURL: "https://127.0.0.1:8765/v1", modelID: "stark-model",
                                          bearer: f.bearer)
                throw CheckFailure.failed
            } catch OpenWorkerProfile.Failure.invalidInput {}
            try check(!FileManager.default.fileExists(atPath: f.secrets.path))
        default: throw CheckFailure.failed
        }
    }
}

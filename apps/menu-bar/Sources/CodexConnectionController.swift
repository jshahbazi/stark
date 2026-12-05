import AppKit
import Combine
import Darwin
import Foundation

final class CodexConnectionController: ObservableObject {
    struct Target: Equatable {
        let baseURL: String
        let modelID: String
    }

    struct Tools {
        let application: URL
        let node: URL
        let codex: URL
    }

    typealias Completion = (Bool, String?) -> Void
    typealias Runner = (URL, [String], [String: String], @escaping Completion) -> Void
    typealias Opener = (URL, @escaping (Bool) -> Void) -> Void

    @Published private(set) var busy = false
    @Published private(set) var available = false
    @Published private(set) var configured: Target?
    @Published private(set) var message = ""

    private let resources: URL?
    private let finder: () -> Tools?
    private let runner: Runner
    private let opener: Opener
    private var tools: Tools?
    private var target: Target?
    private var attempt: UUID?
    private var targetRevision = UUID()

    init(resources: URL? = Bundle.main.resourceURL, finder: @escaping () -> Tools? = { findTools() },
         runner: @escaping Runner = runHelper, opener: @escaping Opener = openApplication) {
        self.resources = resources
        self.finder = finder
        self.runner = runner
        self.opener = opener
    }

    func refresh() {
        guard !busy else { return }
        let wasAvailable = available
        tools = finder()
        if let resources,
           FileManager.default.isExecutableFile(atPath: resources.appendingPathComponent("runtime/libexec/python/bin/python3.13").path),
           FileManager.default.fileExists(atPath: resources.appendingPathComponent("CodexClient/src/codex-connect.py").path) {
            available = tools != nil
            if available && !wasAvailable {
                message = ""
            } else if !available {
                configured = nil
                message = "Install or update the ChatGPT desktop app with Codex, then reopen Connections."
            }
        } else {
            available = false
            configured = nil
            message = "Codex setup is unavailable in this Stark build."
        }
    }

    func updateTarget(_ target: Target?) {
        guard self.target != target else { return }
        self.target = target
        invalidateSetup()
    }

    func invalidateSetup() {
        targetRevision = UUID()
        let hadSetup = configured != nil
        configured = nil
        if available && !busy {
            message = hadSetup ? "The Stark connection changed. Set up Codex again for the running model." : ""
        }
    }

    func setup(for requested: Target, keychainService: String) {
        guard !busy, available, target == requested, let tools, let resources else { return }
        let id = UUID()
        let revision = targetRevision
        attempt = id
        configured = nil
        busy = true
        message = "Setting up the local Codex provider…"
        let python = resources.appendingPathComponent("runtime/libexec/python/bin/python3.13")
        let helper = resources.appendingPathComponent("CodexClient/src/codex-connect.py")
        let arguments = ["-I", "-B", helper.path, "--base-url", requested.baseURL, "--model", requested.modelID,
                         "--node", tools.node.path, "--codex", tools.codex.path, "--stark-keychain-service", keychainService]
        let environment = ["HOME": NSHomeDirectory(), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                           "TMPDIR": FileManager.default.temporaryDirectory.path]
        runner(python, arguments, environment) { [weak self] ok, error in
            guard let self, self.attempt == id else { return }
            self.attempt = nil
            self.busy = false
            guard self.targetRevision == revision else {
                self.message = "The Stark connection changed during setup. Set up Codex again for the running model."
                return
            }
            if ok {
                self.configured = requested
                self.message = "Stark local is registered. If Codex offers provider switching, choose Stark local in Settings → Model Providers. Reopen Codex to refresh its settings if needed."
            } else {
                self.message = Self.failureMessage(error)
            }
        }
    }

    func open(for requested: Target) {
        guard !busy, available, target == requested, configured == requested, let tools else { return }
        let revision = targetRevision
        opener(tools.application) { [weak self] opened in
            guard let self, self.targetRevision == revision, !opened else { return }
            self.message = "Codex could not open. Launch the ChatGPT app from Applications."
        }
    }

    static func findTools(applications: [URL]? = nil) -> Tools? {
        let roots = applications ?? [URL(fileURLWithPath: "/Applications", isDirectory: true),
                                     FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Applications", isDirectory: true)]
        for root in roots {
            for name in ["ChatGPT.app", "Codex.app"] {
                let app = root.appendingPathComponent(name, isDirectory: true)
                guard let bundle = Bundle(url: app), let identifier = bundle.bundleIdentifier,
                      ["com.openai.codex", "com.openai.chat"].contains(identifier),
                      let resources = bundle.resourceURL else { continue }
                let node = resources.appendingPathComponent("node").resolvingSymlinksInPath()
                let codex = resources.appendingPathComponent("codex-cli/bin/codex").resolvingSymlinksInPath()
                let boundary = resources.resolvingSymlinksInPath().path + "/"
                guard [node, codex].allSatisfy({ $0.path.hasPrefix(boundary)
                    && FileManager.default.isExecutableFile(atPath: $0.path) }) else { continue }
                return Tools(application: app, node: node, codex: codex)
            }
        }
        return nil
    }

    private static func failureMessage(_ error: String?) -> String {
        switch error {
        case "codex_unavailable", "node_unavailable":
            return "Update the ChatGPT desktop app with Codex, then retry setup."
        case "model_unavailable", "invalid_request":
            return "Wait for a tool-capable Stark model and the local API to be ready, then retry setup."
        case "credential_unavailable":
            return "Allow Stark’s local credential access in macOS Keychain, then retry setup."
        case "configuration_conflict":
            return "Codex has a conflicting provider or catalog setting. Review its model provider settings or ~/.codex/config.toml, then retry setup."
        case "configuration_changed":
            return "Codex settings changed during setup. Retry when the settings are stable."
        case "adapter_conflict":
            return "The local Codex adapter address or installation is already in use. Check the existing Stark Codex setup."
        case "adapter_unavailable":
            return "The local Codex adapter did not start. Check that Stark is ready, then retry setup."
        default:
            return "Codex setup could not finish. Check that Stark and Codex are ready, then try again."
        }
    }

    private static func runHelper(_ executable: URL, _ arguments: [String], _ environment: [String: String],
                                  completion: @escaping Completion) {
        DispatchQueue.global(qos: .userInitiated).async {
            let process = Process()
            let output = Pipe()
            process.executableURL = executable
            process.arguments = arguments
            process.environment = environment
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = output
            process.standardError = FileHandle.nullDevice
            do { try process.run() } catch {
                DispatchQueue.main.async { completion(false, nil) }
                return
            }
            let timeout = DispatchWorkItem {
                if process.isRunning {
                    process.terminate()
                    DispatchQueue.global().asyncAfter(deadline: .now() + 1) {
                        if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) }
                    }
                }
            }
            DispatchQueue.global().asyncAfter(deadline: .now() + 90, execute: timeout)
            var data = Data()
            while let next = try? output.fileHandleForReading.read(upToCount: 4096), !next.isEmpty {
                data.append(next)
                if data.count > 4096 {
                    process.terminate()
                    break
                }
            }
            process.waitUntilExit()
            timeout.cancel()
            let result = data.count <= 4096 ? (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] : nil
            let ok = process.terminationStatus == 0 && result?["ok"] as? Bool == true
            let error = result?["error"] as? String
            DispatchQueue.main.async { completion(ok, error) }
        }
    }

    private static func openApplication(_ application: URL, completion: @escaping (Bool) -> Void) {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = true
        NSWorkspace.shared.openApplication(at: application, configuration: configuration) { app, _ in
            DispatchQueue.main.async { completion(app != nil) }
        }
    }
}

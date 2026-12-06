import AppKit
import Darwin
import Security

/// OpenWorker's released desktop app accepts a saved OpenAI-compatible endpoint.
/// A dedicated bearer lets Disconnect cancel this profile's requests independently.
private struct OpenWorkerReceipt: Codable {
    enum Phase: String, Codable { case preparing, enabled, removing }
    var phase: Phase
    let bearer: String
    let baseURL: String
    var modelID: String
}

private struct OpenWorkerReceiptStore {
    let storage: DesktopConnectionApprovalStorage

    func read() throws -> OpenWorkerReceipt? {
        let (status, data) = storage.read()
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess else { throw DesktopConnectionApprovalStore.failure(status) }
        if data == Data("disconnected".utf8) { return nil }
        guard let data, let record = try? JSONDecoder().decode(OpenWorkerReceipt.self, from: data),
              APICredentialStore.valid(record.bearer) else { throw APICredentialError.corrupt }
        return record
    }

    func write(_ receipt: OpenWorkerReceipt?) throws {
        let data = try receipt.map { try JSONEncoder().encode($0) } ?? Data("disconnected".utf8)
        let status = storage.replace(data)
        let saved = status == errSecItemNotFound ? storage.add(data) : status
        guard saved == errSecSuccess else { throw DesktopConnectionApprovalStore.failure(saved) }
    }
}

final class OpenWorkerConnectionController: ObservableObject {
    @Published private(set) var approved = false
    @Published private(set) var busy = false
    @Published private(set) var ready = false
    @Published private(set) var disconnectPending = false
    @Published private(set) var message = ""
    @Published private(set) var configuredModel = ""
    @Published private(set) var profileSwitchApp: NSRunningApplication?

    static let bundleID = "com.openworker.desktop"
    static let download = URL(string: "https://github.com/andrewyng/openworker/releases/latest")!
    private let queue = DispatchQueue(label: "stark.openworker.setup", qos: .userInitiated)
    private let store: OpenWorkerReceiptStore
    private let directory: URL
    private let send: ([String: Any]) -> Bool
    private let installedApplication: () -> URL?
    private var record: OpenWorkerReceipt?
    private var loaded = false
    private var closed = false
    private var session = ""
    private var endpoint = ""
    private var openAfterApproval = false
    private var renewal: DispatchWorkItem?
    private var checkingCredential: UUID?
    private var requestID: String?
    private var reply: ((Bool) -> Void)?

    init(service: String, directory: URL? = nil, storage: DesktopConnectionApprovalStorage? = nil,
         installedApplication: @escaping () -> URL? = OpenWorkerConnectionController.verifiedApplication,
         send: @escaping ([String: Any]) -> Bool) {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        self.directory = directory ?? support.appendingPathComponent("Stark/OpenWorker/" + service, isDirectory: true)
        self.store = OpenWorkerReceiptStore(storage: storage ?? KeychainDesktopConnectionApprovalStorage(
            service: service, account: "openworker-profile-v1", label: "Stark OpenWorker Connection"))
        self.installedApplication = installedApplication
        self.send = send
    }

    static func verifiedApplication() -> URL? {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID) else { return nil }
        return verifiedApplication(at: url)
    }

    static func verifiedApplication(at url: URL) -> URL? {
        let constraint = "anchor apple generic and identifier \"com.openworker.desktop\" and certificate leaf[subject.OU] = \"4D4TN54F7T\""
        var code: SecStaticCode?
        var requirement: SecRequirement?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code,
              SecRequirementCreateWithString(constraint as CFString, [], &requirement) == errSecSuccess,
              SecStaticCodeCheckValidity(code, SecCSFlags(rawValue: kSecCSStrictValidate | kSecCSCheckNestedCode),
                                         requirement) == errSecSuccess else { return nil }
        return url
    }

    private func setRecord(_ value: OpenWorkerReceipt?) {
        checkingCredential = nil
        record = value
        approved = value?.phase == .enabled
        if !approved { ready = false }
        configuredModel = value?.modelID ?? ""
        disconnectPending = value != nil && !approved
    }

    func receiveConnection(_ event: [String: Any]) {
        guard !closed else { return }
        let next = event["api_session"] as? String ?? ""
        let nextEndpoint = event["base_url"] as? String ?? ""
        if session != next || endpoint != nextEndpoint {
            openAfterApproval = false
            profileSwitchApp = nil
        }
        endpoint = nextEndpoint
        if session != next {
            session = next
            checkingCredential = nil
            ready = false
            renewal?.cancel()
            finishRequest(false)
        }
        guard !busy else {
            if approved { scheduleRenewal(after: 3) }
            return
        }
        if !loaded { load() } else if approved { renew() }
    }

    private func load() {
        busy = true
        queue.async {
            let result = Result { try self.store.read() }
            DispatchQueue.main.async {
                guard !self.closed else { return }
                self.busy = false
                switch result {
                case .success(let value):
                    self.loaded = true
                    self.setRecord(value)
                    if self.disconnectPending { self.disconnect() }
                    else if self.approved { self.renew() }
                case .failure: self.message = "Unlock the OpenWorker Connection item in Keychain, then try again."
                }
            }
        }
    }

    func connect(modelID: String, openWhenReady: Bool = false) {
        guard !closed, !busy, !disconnectPending else { return }
        guard loaded else { load(); return }
        guard !session.isEmpty, !endpoint.isEmpty, !modelID.isEmpty else {
            message = "Run a chat model with tool support in Stark, then connect OpenWorker."
            return
        }
        let base = endpoint
        let requestedSession = session
        let previous = record
        guard previous == nil || previous?.baseURL == base else {
            message = "Stark’s port changed. Disconnect OpenWorker, then connect it to the new address."
            return
        }
        renewal?.cancel()
        openAfterApproval = false
        profileSwitchApp = nil
        busy = true
        checkingCredential = nil
        finishRequest(false)
        let profile = OpenWorkerProfile(directory: directory)
        queue.async {
            var saved = previous
            let result: Result<OpenWorkerReceipt, Error> = Result {
                guard self.installedApplication() != nil else { throw SetupError.app }
                var value = try previous ?? OpenWorkerReceipt(phase: .preparing, bearer: APICredentialStore.randomKey(),
                                                             baseURL: base, modelID: modelID)
                if previous == nil {
                    try self.store.write(value)
                    saved = value
                }
                try profile.install(baseURL: base, modelID: modelID, bearer: value.bearer)
                value.modelID = modelID
                value.phase = .enabled
                try self.store.write(value)
                return value
            }
            let recoverable = saved
            DispatchQueue.main.async {
                guard !self.closed else { return }
                self.busy = false
                switch result {
                case .success(let value):
                    self.setRecord(value)
                    self.ready = false
                    self.openAfterApproval = openWhenReady && self.session == requestedSession && self.endpoint == base
                    self.renew()
                case .failure(let error):
                    self.setRecord(recoverable)
                    self.message = Self.setupMessage(error)
                    if self.approved { self.scheduleRenewal() }
                }
            }
        }
    }

    private enum SetupError: Error { case app }
    private static func setupMessage(_ error: Error) -> String {
        if error is SetupError { return "Install the official OpenWorker macOS app, then choose Connect." }
        if error is APICredentialError { return "Unlock the OpenWorker Connection item in Keychain, then try again." }
        return (error as? LocalizedError)?.errorDescription ?? "Could not update the Stark profile. Quit OpenWorker and try again."
    }

    private func renew() {
        renewal?.cancel()
        guard !closed, let value = record, approved else { return }
        guard !busy else { scheduleRenewal(after: 3); return }
        guard requestID == nil, checkingCredential == nil else { return }
        guard !session.isEmpty, endpoint == value.baseURL else {
            ready = false
            message = endpoint.isEmpty ? "Waiting for Stark’s local API." :
                "Stark’s port changed. Disconnect OpenWorker, then connect it to the new address."
            return
        }
        let check = UUID()
        checkingCredential = check
        queue.async {
            let matches = try? OpenWorkerProfile(directory: self.directory)
                .hasCredential(baseURL: value.baseURL, bearer: value.bearer)
            DispatchQueue.main.async {
                guard !self.closed, self.checkingCredential == check else { return }
                self.checkingCredential = nil
                guard self.approved, self.endpoint == value.baseURL else { return }
                guard !self.busy else { self.scheduleRenewal(after: 3); return }
                switch matches {
                case true: self.grant(value)
                case false:
                    self.openAfterApproval = false
                    self.profileSwitchApp = nil
                    self.ready = false
                    self.control("revoke_api_clients", extra: [:]) { revoked in
                        guard self.approved, !self.closed else { return }
                        self.message = "The saved OpenWorker provider changed. Reconnect to restore the Stark profile."
                        if !revoked { self.scheduleRenewal(after: 3) }
                    }
                default:
                    self.ready = false
                    self.message = "Waiting to read the OpenWorker profile."
                    self.scheduleRenewal(after: 3)
                }
            }
        }
    }

    private func grant(_ value: OpenWorkerReceipt) {
        control("grant_api_client", extra: ["api_key": value.bearer, "ttl_seconds": 120]) { [weak self] ok in
            guard let self, self.approved, !self.closed else { return }
            guard !self.busy else { self.scheduleRenewal(after: 3); return }
            if !ok || !self.ready {
                self.message = ok ? value.modelID + " is ready in the Stark profile."
                                  : "Waiting for Stark to authorize the OpenWorker profile."
            }
            self.ready = ok
            self.scheduleRenewal(after: ok ? 45 : 3)
            if ok && self.openAfterApproval {
                self.openAfterApproval = false
                self.open(modelID: value.modelID)
            }
        }
    }

    private func scheduleRenewal(after seconds: TimeInterval = 45) {
        renewal?.cancel()
        let item = DispatchWorkItem { [weak self] in self?.renew() }
        renewal = item
        DispatchQueue.main.asyncAfter(deadline: .now() + seconds, execute: item)
    }

    func disconnect() {
        guard !closed, !busy, var value = record else { return }
        busy = true
        renewal?.cancel()
        openAfterApproval = false
        profileSwitchApp = nil
        checkingCredential = nil
        finishRequest(false)
        value.phase = .removing
        let removing = value
        setRecord(removing)
        // Cancel active requests immediately, including when Keychain is slow.
        let group = DispatchGroup()
        var revoked = session.isEmpty
        if !revoked {
            group.enter()
            control("revoke_api_clients", extra: [:]) { ok in revoked = ok; group.leave() }
        }
        group.enter()
        var persisted = false
        queue.async {
            let result = Result { try self.store.write(removing) }
            DispatchQueue.main.async {
                if case .success = result { persisted = true }
                group.leave()
            }
        }
        group.notify(queue: .main) {
            guard !self.closed else { return }
            guard revoked, persisted else {
                self.busy = false
                self.message = "Disconnect is incomplete. Unlock Keychain, check the local API, then retry Disconnect."
                return
            }
            self.queue.async {
                let cleanup = Result {
                    try OpenWorkerProfile(directory: self.directory).remove(bearer: removing.bearer)
                    try self.store.write(nil)
                }
                DispatchQueue.main.async {
                    guard !self.closed else { return }
                    self.busy = false
                    if case .success = cleanup {
                        self.setRecord(nil)
                        self.message = "OpenWorker disconnected."
                    } else { self.message = "Access revoked. Retry Disconnect to finish cleaning up the profile." }
                }
            }
        }
    }

    private func control(_ command: String, extra: [String: Any], completion: @escaping (Bool) -> Void) {
        let id = UUID().uuidString
        requestID = id
        reply = completion
        var payload = extra
        payload["command"] = command
        payload["request_id"] = id
        payload["client_id"] = "openworker.desktop"
        payload["api_session"] = session
        guard send(payload) else { finishRequest(false); return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            if self?.requestID == id { self?.finishRequest(false) }
        }
    }

    func receiveAcknowledgement(_ event: [String: Any]) {
        guard let id = event["request_id"] as? String, id == requestID else { return }
        finishRequest(event["api_session"] as? String == session && event["ok"] as? Bool == true)
    }

    private func finishRequest(_ ok: Bool) {
        let callback = reply
        reply = nil
        requestID = nil
        callback?(ok)
    }

    private func launchableRecord(modelID: String) -> OpenWorkerReceipt? {
        guard !closed, let value = record, ready, approved, !session.isEmpty,
              endpoint == value.baseURL, modelID == value.modelID else { return nil }
        return value
    }

    func open(modelID: String) {
        guard !busy, launchableRecord(modelID: modelID) != nil else {
            message = "Reconnect OpenWorker with the running Stark model first."
            return
        }
        openAfterApproval = false
        profileSwitchApp = nil
        busy = true
        queue.async {
            let url = self.installedApplication()
            DispatchQueue.main.async {
                guard !self.closed else { return }
                guard let value = self.launchableRecord(modelID: modelID) else {
                    self.busy = false
                    self.message = "Reconnect OpenWorker with the running Stark model first."
                    return
                }
                guard let url else {
                    self.busy = false
                    self.message = Self.setupMessage(SetupError.app)
                    return
                }
                if let running = NSRunningApplication.runningApplications(withBundleIdentifier: Self.bundleID)
                    .first(where: { !$0.isTerminated }) {
                    self.busy = false
                    if self.usesProfile(running, at: url) {
                        self.message = running.activate() ? "Opened OpenWorker with Stark."
                                                         : "OpenWorker is already using Stark."
                    } else if running.bundleURL?.standardizedFileURL == url.standardizedFileURL {
                        self.profileSwitchApp = running
                        self.message = "OpenWorker is already open. Save any work there before switching to Stark."
                    } else {
                        self.message = "Quit the open OpenWorker app, then choose Open OpenWorker to use Stark."
                    }
                    return
                }
                let configuration = NSWorkspace.OpenConfiguration()
                // Skip OpenWorker's login-shell overlay. The saved local profile supplies the
                // bearer; an inherited cloud credential otherwise takes precedence in 0.3.1.
                let bypass = [ProcessInfo.processInfo.environment["NO_PROXY"] ?? "", "127.0.0.1", "localhost", "::1"]
                    .filter { !$0.isEmpty }.joined(separator: ",")
                configuration.environment = [
                    "COWORKER_STATE_DIR": self.directory.path, "SHLVL": "1", "OPENAI_API_KEY": "",
                    "OPENAI_BASE_URL": value.baseURL, "NO_PROXY": bypass, "no_proxy": bypass,
                    "COWORKER_SERVER_BIN": url.appendingPathComponent("Contents/Resources/sidecar/openworker-server").path
                ]
                NSWorkspace.shared.openApplication(at: url, configuration: configuration) { _, error in
                    DispatchQueue.main.async {
                        guard !self.closed else { return }
                        self.busy = false
                        self.message = error == nil ? "Opened OpenWorker with the Stark profile."
                                                    : "OpenWorker could not open. Try opening it again."
                        self.scheduleRenewal()
                    }
                }
            }
        }
    }

    func switchProfile(modelID: String) {
        guard !busy, launchableRecord(modelID: modelID) != nil,
              let running = profileSwitchApp, let url = running.bundleURL else { return }
        profileSwitchApp = nil
        if running.isTerminated || usesProfile(running, at: url) {
            open(modelID: modelID)
            return
        }
        busy = true
        guard running.terminate() || running.isTerminated else {
            busy = false
            message = "Quit OpenWorker, then choose Open OpenWorker to try again."
            return
        }
        message = "Waiting for OpenWorker to quit."
        waitForQuit(running, modelID: modelID, deadline: .now() + 10)
    }

    private func waitForQuit(_ running: NSRunningApplication, modelID: String, deadline: DispatchTime) {
        guard !closed else { return }
        if running.isTerminated {
            busy = false
            open(modelID: modelID)
        } else if DispatchTime.now() >= deadline {
            busy = false
            message = "OpenWorker is still open. Finish quitting it, then choose Open OpenWorker."
        } else {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                self.waitForQuit(running, modelID: modelID, deadline: deadline)
            }
        }
    }

    func usesProfile(_ app: NSRunningApplication, at url: URL) -> Bool {
        guard app.bundleURL?.standardizedFileURL == url.standardizedFileURL else { return false }
        let fd = Darwin.open(directory.appendingPathComponent("engine.lock").path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
        guard fd >= 0 else { return false }
        let data = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        var file = stat()
        guard fstat(fd, &file) == 0, (file.st_mode & S_IFMT) == S_IFREG, file.st_size <= 32 else { return false }
        guard let bytes = try? data.read(upToCount: 32),
              let text = String(data: bytes, encoding: .utf8),
              let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)),
              DesktopClientPeer.executable(pid) == url.appendingPathComponent("Contents/Resources/sidecar/openworker-server").path
        else { return false }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout.size(ofValue: info))
        return proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size && info.pbi_ppid == app.processIdentifier
    }

    func shutdown() {
        closed = true
        renewal?.cancel()
        finishRequest(false)
    }
}

import AppKit
import Darwin
import Foundation

private enum OpenCodeSessionSelectionError: Error {
    case unavailable
}

/// OpenCode Desktop runs one detached engine that outlives the app window and
/// can be shared with the terminal. Stark therefore approves each engine
/// instance once: Connect approves the engine it verified while installing,
/// and any later engine waits for Allow or Deny in Connections.
final class OpenCodeConnectionController: ObservableObject {
    @Published private(set) var approved = false
    @Published private(set) var busy = false
    @Published private(set) var opening = false
    @Published private(set) var message = "OpenCode is not connected."
    @Published private(set) var needsInstallation = false
    @Published private(set) var clientActive = false
    @Published private(set) var disconnectPending = false
    /// A verified Desktop engine awaiting the user's decision.
    @Published private(set) var pendingEngine: DesktopProcessIdentity?

    @Published private(set) var discoveryScope = UUID().uuidString
    private let observationClock: () -> TimeInterval
    private var observedPeer: DesktopProcessIdentity?
    private var observedSession = ""
    private var observedAt: TimeInterval?
    private var observedModels: [String: Int] = [:]

    /// A verified status handshake advertises model metadata without issuing
    /// an API capability. The connector polls every five seconds, even idle.
    func hasDiscoveredModel(apiID: String, contextTokens: Int) -> Bool {
        guard approved, !closing, !disconnectPending, !apiSession.isEmpty,
              pendingEngine == nil, observedSession == apiSession,
              let observedPeer, observedPeer.isCurrent, isApproved(observedPeer),
              let observedAt, observationClock() >= observedAt,
              observationClock() - observedAt < 30, contextTokens > 0 else { return false }
        return observedModels[apiID] == contextTokens
    }

    private func observeStatus(_ value: [String: Any], peer: DesktopProcessIdentity) {
        recoveryID = nil
        if observedPeer != nil && (observedPeer != peer || observedSession != apiSession) {
            discoveryScope = UUID().uuidString
        }
        observedPeer = peer; observedSession = apiSession; observedAt = observationClock()
        observedModels.removeAll()
        let models = value["models"] as? [[String: Any]] ?? []
        for model in models {
            if let id = model["id"] as? String, let context = Self.publishableContext(model),
               model["tool_calling"] as? Bool == true {
                observedModels[id] = context
            }
        }
        if Self.modelStatusMessages.contains(message) {
            message = Self.modelAvailabilityMessage(models)
        }
    }

    private static let noChatModelMessage = "Start a chat model in Stark to show it in OpenCode."
    private static let unknownContextMessage = "This model has no declared context limit. Run a model with a known context limit to use it in OpenCode."
    private static let connectedModelMessage = "A chat model is running in Stark. Check OpenCode’s model picker for Stark."
    private static let invalidLimitsMessage = "The running model has no usable context or output limit for OpenCode."
    private static let engineAllowedMessage = "OpenCode engine allowed."
    private static let modelStatusMessages: Set<String> = [
        reloadRequestedMessage, engineStoppedMessage, engineAllowedMessage, noChatModelMessage,
        unknownContextMessage, invalidLimitsMessage, connectedModelMessage,
    ]

    private static func publishableContext(_ model: [String: Any]) -> Int? {
        guard model["context_capacity_known"] as? Bool == true,
              let context = model["context_length"] as? Int, context > 0,
              let output = model["max_output_tokens"] as? Int, output > 0, output <= context else { return nil }
        return context
    }

    private static func modelAvailabilityMessage(_ models: [[String: Any]]) -> String {
        if models.isEmpty { return noChatModelMessage }
        if models.contains(where: { publishableContext($0) != nil }) { return connectedModelMessage }
        return models.contains { $0["context_capacity_known"] as? Bool == false } ? unknownContextMessage : invalidLimitsMessage
    }

    private let storage: OpenCodeEngineApprovalStore
    private let capabilities: DesktopClientCapabilities
    private let snapshot: () -> [String: Any]
    private let brokerPath: () -> String?
    private let queue = DispatchQueue(label: "stark.opencode.setup", qos: .userInitiated)
    private var apiSession: String { capabilities.apiSession }
    private var engines: [String] = []
    private var denied: Set<String> = []
    private var closing = false
    private var approvalLoaded = false
    private var approvalLoading = false
    private var lastBaseURL = ""
    private var operation = UUID()
    private var openOperation: UUID?
    private var recoveryID: UUID?
    private let connectorDirectory: URL?
    private let findEngine: ([DesktopApplicationIdentity.Candidate], URL?) -> OpenCodeEngine?

    init(service: String, storage: OpenCodeEngineApprovalStore? = nil,
         clock: @escaping () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
         connectorDirectory: URL? = OpenCodeConnectionController.bundledConnectorDirectory,
         findEngine: @escaping ([DesktopApplicationIdentity.Candidate], URL?) -> OpenCodeEngine? = OpenCodeConnectionController.verifiedEngine,
         send: @escaping ([String: Any]) -> Bool, snapshot: @escaping () -> [String: Any],
         brokerPath: @escaping () -> String?) {
        self.observationClock = clock
        self.connectorDirectory = connectorDirectory
        self.findEngine = findEngine
        self.storage = storage ?? OpenCodeEngineApprovalStore(service: service)
        self.capabilities = DesktopClientCapabilities(client: .openCode, limit: OpenCodeEngineApprovalStore.limit,
                                                      clock: clock, send: send)
        self.snapshot = snapshot
        self.brokerPath = brokerPath
    }

    func receiveConnection(_ event: [String: Any]) {
        guard !closing, let session = event["api_session"] as? String, session.count == 32,
              event["base_url"] as? String != nil else { return }
        let sessionChanged = apiSession != session
        if sessionChanged {
            discoveryScope = UUID().uuidString
            clientActive = false
        }
        capabilities.update(session: session)
        let baseURL = event["base_url"] as? String ?? ""
        if !lastBaseURL.isEmpty, lastBaseURL != baseURL, approved {
            clientActive = false
            message = "Stark's port changed. Choose Reconnect to update OpenCode."
        }
        lastBaseURL = baseURL
        if brokerPath() == nil { message = "Stark could not start its private OpenCode connection. Reopen Stark and try again." }
        if !approvalLoaded { loadApproval() }
        if sessionChanged { scheduleRecovery() }
    }

    func receiveAcknowledgement(_ event: [String: Any]) {
        capabilities.receiveAcknowledgement(event)
    }

    private func loadApproval() {
        approvalLoaded = true
        approvalLoading = true
        let expected = operation
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.operation == expected, self.approvalLoading else { return }
            self.message = "Waiting for Keychain access. Unlock your login Keychain or allow Stark's OpenCode Connection item."
        }
        let storage = storage
        queue.async { [weak self] in
            let result = Result { try storage.load() }
            DispatchQueue.main.async {
                guard let self, !self.closing else { return }
                self.approvalLoading = false
                guard self.operation == expected else { return }
                switch result {
                case .success(let value):
                    self.approved = value.enabled
                    self.engines = value.engines
                    self.message = value.enabled
                        ? Self.modelAvailabilityMessage(self.snapshot()["models"] as? [[String: Any]] ?? [])
                        : "OpenCode is not connected."
                    self.scheduleRecovery()
                case .failure(let error):
                    // Only a corrupt item may be replaced; otherwise Connect reads the list again first.
                    if case .corrupt? = error as? APICredentialError {} else { self.approvalLoaded = false }
                    self.message = Self.storageMessage(error)
                }
                if self.brokerPath() == nil {
                    self.message = "Stark could not start its private OpenCode connection. Reopen Stark and try again."
                }
            }
        }
    }

    private func isApproved(_ peer: DesktopProcessIdentity) -> Bool {
        approved && engines.contains(peer.instanceID)
    }

    /// A working connector asks for status every five seconds. Give it two
    /// polls after a restart before asking the verified running engine to reload.
    func scheduleRecovery(after delay: TimeInterval = 10) {
        recoveryID = nil
        guard approved, !busy, !opening, !closing, !disconnectPending, pendingEngine == nil,
              !apiSession.isEmpty, connectorDirectory != nil, brokerPath() != nil else { return }
        let id = UUID()
        recoveryID = id
        let expected = operation
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            guard let self, self.recoveryID == id, self.operation == expected else { return }
            let candidates = DesktopApplicationIdentity.candidates(.openCode)
            let profile = DesktopConnectionTesting.profile
            let findEngine = self.findEngine
            self.queue.async { [weak self] in
                let engine = findEngine(candidates, profile)
                DispatchQueue.main.async {
                    guard let self, self.recoveryID == id, self.operation == expected else { return }
                    self.recoveryID = nil
                    if let engine { self.restoreRunningEngine(engine) }
                }
            }
        }
    }

    private static func verifiedEngine(_ candidates: [DesktopApplicationIdentity.Candidate], profile: URL?) -> OpenCodeEngine? {
        guard let app = DesktopApplicationIdentity.running(.openCode, configurationRoot: profile,
                                                           candidates: candidates) else { return nil }
        return DesktopClientPeer.openCodeEngines(application: app).first
    }

    private func restoreRunningEngine(_ engine: OpenCodeEngine) {
        guard approved, !busy, !opening, !closing, !disconnectPending, pendingEngine == nil,
              engine.process.isCurrent, let connectorDirectory, let path = brokerPath(),
              let base = snapshot()["api_base_url"] as? String, !base.isEmpty else { return }
        guard isApproved(engine.process) else { notice(engine.process); return }
        busy = true
        let expected = operation
        queue.async { [weak self] in
            let result = Result {
                guard engine.process.isCurrent, let directory = Self.canonicalDirectory(engine.configDirectory) else {
                    throw OpenWorkConnectorInstallError.unsafePath
                }
                return try OpenWorkConnectorInstaller(configDirectory: directory, connectorDirectory: connectorDirectory,
                                                      socketPath: path, apiBaseURL: base).install(refresh: true)
            }
            DispatchQueue.main.async {
                guard let self, !self.closing, self.operation == expected else { return }
                self.busy = false
                switch result {
                case .success:
                    self.message = self.snapshot()["api_base_url"] as? String == base
                        ? Self.reloadRequestedMessage : "Stark's port changed. Choose Reconnect to update OpenCode."
                case .failure(let error):
                    self.message = (error as? OpenWorkConnectorInstallError)?.message(DesktopClient.openCode.displayName)
                        ?? "OpenCode could not reconnect. Choose Reconnect to try again."
                }
            }
        }
    }

    private func status() -> [String: Any] {
        var value = snapshot()
        value["version"] = 1
        value["api_session"] = apiSession
        value["status"] = apiSession.isEmpty ? "unavailable" : "connected"
        return value
    }

    func handle(_ method: String, peer: DesktopProcessIdentity, reply: @escaping DesktopConnectionBroker.Reply) {
        guard !closing else { reply(.failure(.unavailable)); return }
        guard isApproved(peer) else {
            notice(peer)
            if method == "status" { reply(.success(["version": 1, "status": "not_connected"])) }
            else { reply(.failure(.unapproved)) }
            return
        }
        guard !apiSession.isEmpty, snapshot()["api_base_url"] as? String != "" else { reply(.failure(.backend)); return }
        if method == "status" {
            guard peer.isCurrent else { reply(.failure(.identity)); return }
            let value = status()
            observeStatus(value, peer: peer)
            reply(.success(value))
            return
        }
        guard method == "connection", peer.isCurrent else { reply(.failure(.identity)); return }
        capabilities.issue(to: peer, approved: { [weak self] in self?.isApproved(peer) == true }) { [weak self] result in
            guard let self else { reply(.failure(.unavailable)); return }
            switch result {
            case .success(let token):
                self.clientActive = true
                var value = self.status()
                self.message = Self.modelAvailabilityMessage(value["models"] as? [[String: Any]] ?? [])
                self.observeStatus(value, peer: peer)
                value["api_key"] = token
                reply(.success(value))
            case .failure(let error): reply(.failure(error))
            }
        }
    }

    /// Records an unapproved, verified engine once OpenCode is connected. A
    /// newer engine replaces an older pending one, and a denied engine is not
    /// asked about again while Stark runs.
    private func notice(_ peer: DesktopProcessIdentity) {
        guard approved, !busy, !disconnectPending, peer.isCurrent, !denied.contains(peer.instanceID) else { return }
        if let pending = pendingEngine, pending == peer
            || (pending.isCurrent && (peer.seconds, peer.microseconds) <= (pending.seconds, pending.microseconds)) { return }
        pendingEngine = peer
        discoveryScope = UUID().uuidString
        observedModels.removeAll()
        message = "OpenCode has a new background engine. Allow it if you opened or restarted OpenCode."
    }

    func allow() {
        guard let engine = pendingEngine, approved, !busy, !closing, !disconnectPending else { return }
        guard engine.isCurrent else {
            pendingEngine = nil
            message = "That OpenCode engine has stopped. Reopen OpenCode to connect it."
            return
        }
        busy = true
        operation = UUID()
        let expected = operation
        let next = OpenCodeEngineApprovals(enabled: true,
                                           engines: OpenCodeEngineApprovalStore.approving(engine.instanceID, after: engines))
        let storage = storage
        queue.async { [weak self] in
            let result = Result { try storage.save(next) }
            DispatchQueue.main.async {
                guard let self, self.operation == expected, !self.closing else { return }
                self.busy = false
                switch result {
                case .success:
                    self.engines = next.engines
                    if self.pendingEngine == engine { self.pendingEngine = nil }
                    self.message = Self.engineAllowedMessage
                    self.scheduleRecovery()
                case .failure(let error): self.message = Self.storageMessage(error)
                }
            }
        }
    }

    func deny() {
        guard let engine = pendingEngine, !closing else { return }
        pendingEngine = nil
        openOperation = nil
        opening = false
        if denied.count >= 16 { denied.removeAll() }
        denied.insert(engine.instanceID)
        message = "OpenCode engine denied. Choose Reconnect to allow the current engine."
    }

    func connect(onConnected: (() -> Void)? = nil) {
        needsInstallation = false
        guard !busy, !opening, !closing, !disconnectPending, brokerPath() != nil, !apiSession.isEmpty,
              let base = snapshot()["api_base_url"] as? String, !base.isEmpty else {
            message = "Start Stark's local API with Retry API, then connect OpenCode."
            return
        }
        // Connect saves approvals on top of the loaded ones; never on top of an unread list.
        guard approvalLoaded, !approvalLoading else {
            if !approvalLoading { loadApproval() }
            message = "Stark is still reading its OpenCode approval. Try again shortly."
            return
        }
        guard connectorDirectory != nil else { message = "This Stark build is missing its OpenCode connector. Reinstall Stark."; return }
        busy = true
        operation = UUID()
        message = "Waiting for OpenCode."
        let identifier = operation
        let profile = DesktopConnectionTesting.profile
        if DesktopApplicationIdentity.running(.openCode, configurationRoot: profile) != nil {
            install(baseURL: base, operation: identifier, attempt: 0, onConnected: onConnected)
            return
        }
        guard let url = DesktopConnectionTesting.application(.openCode)
                ?? NSWorkspace.shared.urlForApplication(withBundleIdentifier: DesktopClient.openCode.bundleID),
              DesktopClientPeer.verifyApplication(url, client: .openCode) else {
            needsInstallation = true
            busy = false; message = "Install the official OpenCode macOS app, then connect again."
            return
        }
        let configuration = NSWorkspace.OpenConfiguration()
        if let profile {
            configuration.createsNewApplicationInstance = true
            do { configuration.environment = try Self.testEnvironment(profile) }
            catch { busy = false; message = "The isolated connection test profile is unavailable."; return }
        }
        NSWorkspace.shared.openApplication(at: url, configuration: configuration) { [weak self] _, error in
            DispatchQueue.main.async {
                guard let self, self.operation == identifier, !self.closing else { return }
                guard error == nil else { self.busy = false; self.message = "Open OpenCode, then connect again."; return }
                self.waitForApplication(baseURL: base, operation: identifier, attempt: 0, onConnected: onConnected)
            }
        }
    }

    /// First-use handoff for managed OpenCode: connect the verified engine,
    /// then set Stark as the default for new chats and focus OpenCode.
    /// Explicit `open(modelID:contextTokens:)` remains the action that also
    /// switches the currently active session.
    func connectAndOpen(model: @escaping () -> (modelID: String, contextTokens: Int)?) {
        connect { [weak self] in
            guard let self else { return }
            let identifier = UUID()
            self.opening = true
            self.openOperation = identifier
            self.message = "Opening OpenCode with Stark’s running model…"
            self.beginOpen(model: model, baseURL: self.snapshot()["api_base_url"] as? String ?? "",
                           operation: identifier, firstUse: true)
        }
    }

    func open(modelID: String, contextTokens: Int) {
        needsInstallation = false
        guard approved, !busy, !opening, !closing, !disconnectPending, pendingEngine == nil,
              !modelID.isEmpty, contextTokens > 0, brokerPath() != nil, !apiSession.isEmpty,
              let base = snapshot()["api_base_url"] as? String, !base.isEmpty else {
            if !approved || disconnectPending {
                message = "Connect OpenCode in Stark before opening it with the running model."
            } else if pendingEngine != nil {
                message = "Allow OpenCode’s new engine, then open it again."
            } else {
                message = "Run a Stark model with tool support before opening OpenCode."
            }
            return
        }
        guard connectorDirectory != nil else {
            message = "This Stark build is missing its OpenCode connector. Reinstall Stark."
            return
        }
        let identifier = UUID()
        opening = true
        openOperation = identifier
        message = "Opening OpenCode with Stark’s running model…"
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.01) { [weak self] in
            self?.beginOpen(model: { (modelID, contextTokens) }, baseURL: base,
                            operation: identifier, firstUse: false)
        }
    }

    private func beginOpen(model: @escaping () -> (modelID: String, contextTokens: Int)?, baseURL: String,
                           operation: UUID, firstUse: Bool) {
        guard openOperation == operation, !closing else { return }
        guard !baseURL.isEmpty else {
            opening = false; openOperation = nil
            message = "Stark’s local connection stopped. Retry the API, then connect OpenCode again."
            return
        }
        if DesktopApplicationIdentity.running(.openCode, configurationRoot: DesktopConnectionTesting.profile) != nil {
            selectModelForOpen(model: model, baseURL: baseURL, operation: operation, attempt: 0, firstUse: firstUse)
            return
        }
        guard let url = DesktopConnectionTesting.application(.openCode)
                ?? NSWorkspace.shared.urlForApplication(withBundleIdentifier: DesktopClient.openCode.bundleID),
              DesktopClientPeer.verifyApplication(url, client: .openCode) else {
            needsInstallation = true
            opening = false
            openOperation = nil
            message = "Install the official OpenCode macOS app, then open it again."
            return
        }
        let configuration = NSWorkspace.OpenConfiguration()
        if let profile = DesktopConnectionTesting.profile {
            configuration.createsNewApplicationInstance = true
            do { configuration.environment = try Self.testEnvironment(profile) }
            catch {
                opening = false
                openOperation = nil
                message = "The isolated connection test profile is unavailable."
                return
            }
        }
        NSWorkspace.shared.openApplication(at: url, configuration: configuration) { [weak self] _, error in
            DispatchQueue.main.async {
                guard let self, self.openOperation == operation, !self.closing else { return }
                guard error == nil else {
                    self.opening = false
                    self.openOperation = nil
                    self.message = "OpenCode could not open. Open it from Applications, then try again."
                    return
                }
                self.selectModelForOpen(model: model, baseURL: baseURL, operation: operation, attempt: 0,
                                        firstUse: firstUse)
            }
        }
    }

    private func selectModelForOpen(model: @escaping () -> (modelID: String, contextTokens: Int)?, baseURL: String,
                                    operation: UUID, attempt: Int, firstUse: Bool) {
        guard openOperation == operation, !closing, opening else { return }
        guard let current = model(), !current.modelID.isEmpty, current.contextTokens > 0 else {
            opening = false
            openOperation = nil
            message = firstUse ? "OpenCode connected. Start a chat model in Stark, then choose Open OpenCode Desktop."
                               : "Run a Stark model with tool support, then open OpenCode again."
            return
        }
        guard let application = DesktopApplicationIdentity.running(
            .openCode, configurationRoot: DesktopConnectionTesting.profile
        ) else {
            guard attempt < 40 else {
                opening = false
                openOperation = nil
                message = "OpenCode did not finish opening. Try again after its main window appears."
                return
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                self?.selectModelForOpen(model: model, baseURL: baseURL, operation: operation,
                                         attempt: attempt + 1, firstUse: firstUse)
            }
            return
        }
        guard let engine = DesktopClientPeer.openCodeEngines(application: application).first,
              let directory = Self.canonicalDirectory(engine.configDirectory),
              isApproved(engine.process) else {
            guard attempt < 40 else {
                opening = false
                openOperation = nil
                message = pendingEngine != nil
                    ? "Choose Allow in Stark, then choose Open OpenCode Desktop."
                    : "Wait for OpenCode’s main window, then choose Open OpenCode Desktop."
                return
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                self?.selectModelForOpen(model: model, baseURL: baseURL, operation: operation,
                                         attempt: attempt + 1, firstUse: firstUse)
            }
            return
        }
        guard hasDiscoveredModel(apiID: current.modelID, contextTokens: current.contextTokens) else {
            guard attempt < 40 else {
                opening = false
                openOperation = nil
                message = "OpenCode could not discover Stark’s running model. Reconnect it, then try again."
                return
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                self?.selectModelForOpen(model: model, baseURL: baseURL, operation: operation,
                                         attempt: attempt + 1, firstUse: firstUse)
            }
            return
        }
        guard let connectorDirectory, let path = brokerPath() else {
            opening = false
            openOperation = nil
            message = "Stark’s local connection stopped while OpenCode was opening. Retry the API, then open it again."
            return
        }
        queue.async { [weak self] in
            let result = Result {
                try OpenWorkConnectorInstaller(configDirectory: directory, connectorDirectory: connectorDirectory,
                                               socketPath: path, apiBaseURL: baseURL)
                    .install(selectingModelID: current.modelID)
                if !firstUse { try Self.selectActiveSessions(engine: engine, modelID: current.modelID) }
            }
            DispatchQueue.main.async {
                guard let self, self.openOperation == operation, !self.closing else { return }
                self.openOperation = nil
                self.opening = false
                guard self.snapshot()["api_base_url"] as? String == baseURL, model()?.modelID == current.modelID else {
                    self.message = "Stark’s connection or running model changed. Choose Open OpenCode Desktop again."
                    return
                }
                if let running = NSRunningApplication(processIdentifier: application.process.pid) {
                    running.activate()
                }
                switch result {
                case .success:
                    self.message = firstUse
                        ? "OpenCode is ready. Start a new chat to use Stark’s running model."
                        : "OpenCode is ready with Stark’s running model selected in its active session."
                case .failure(_ as OpenCodeSessionSelectionError):
                    self.message = "OpenCode is open with Stark as its default, but Stark could not switch the active session. Select the running model in OpenCode’s model picker."
                case .failure(let error):
                    self.message = (error as? OpenWorkConnectorInstallError)?.message(DesktopClient.openCode.displayName)
                        ?? "OpenCode could not select Stark’s running model. Reconnect it, then try again."
                }
            }
        }
    }

    private func waitForApplication(baseURL: String, operation: UUID, attempt: Int,
                                    onConnected: (() -> Void)?) {
        guard self.operation == operation, !closing else { return }
        if DesktopApplicationIdentity.running(.openCode, configurationRoot: DesktopConnectionTesting.profile) != nil {
            install(baseURL: baseURL, operation: operation, attempt: 0, onConnected: onConnected)
        } else if attempt < 40 {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                self?.waitForApplication(baseURL: baseURL, operation: operation, attempt: attempt + 1,
                                         onConnected: onConnected)
            }
        } else { busy = false; message = "Open OpenCode, then connect again." }
    }

    private func install(baseURL: String, operation: UUID, attempt: Int,
                         onConnected: (() -> Void)?) {
        guard self.operation == operation, !closing, let connectorDirectory, let path = brokerPath() else { return }
        guard let application = DesktopApplicationIdentity.running(.openCode, configurationRoot: DesktopConnectionTesting.profile) else {
            busy = false; message = "Open OpenCode, then connect again."
            return
        }
        let storage = storage
        let current = engines
        queue.async { [weak self] in
            let engine = DesktopClientPeer.openCodeEngines(application: application).first
            let directory = engine.flatMap { Self.canonicalDirectory($0.configDirectory) }
            let result: Result<OpenCodeEngineApprovals, Error>?
            if let engine, let directory {
                result = Result {
                    try OpenWorkConnectorInstaller(configDirectory: directory, connectorDirectory: connectorDirectory,
                                                   socketPath: path, apiBaseURL: baseURL).install(refresh: true)
                    let next = OpenCodeEngineApprovals(
                        enabled: true, engines: OpenCodeEngineApprovalStore.approving(engine.process.instanceID, after: current))
                    try storage.save(next)
                    return next
                }
            } else { result = nil }
            DispatchQueue.main.async {
                guard let self, self.operation == operation, !self.closing else { return }
                if let result, let engine {
                    self.busy = false
                    switch result {
                    case .success(let next):
                        // Keychain already holds this approval; keep memory in step with it.
                        self.engines = next.engines
                        self.approved = true
                        self.denied.remove(engine.process.instanceID)
                        if self.pendingEngine == engine.process { self.pendingEngine = nil }
                        guard self.snapshot()["api_base_url"] as? String == baseURL else {
                            self.message = "Stark's port changed during connection. Choose Reconnect to update OpenCode."
                            return
                        }
                        self.message = Self.modelAvailabilityMessage(self.snapshot()["models"] as? [[String: Any]] ?? [])
                        self.watch(engine.process, reported: self.message, operation: operation)
                        onConnected?()
                    case .failure(let error):
                        self.message = (error as? OpenWorkConnectorInstallError)?.message(DesktopClient.openCode.displayName)
                            ?? Self.storageMessage(error)
                    }
                } else if attempt < 40 {
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { [weak self] in
                        self?.install(baseURL: baseURL, operation: operation, attempt: attempt + 1,
                                      onConnected: onConnected)
                    }
                } else {
                    self.busy = false
                    self.message = "OpenCode's background engine is not running. Wait for OpenCode to finish opening, then connect again."
                }
            }
        }
    }

    /// OpenCode can lose the engine Connect just approved, for example when its
    /// service port is already taken. Replace the success message if it does.
    private func watch(_ engine: DesktopProcessIdentity, reported: String, operation: UUID, checks: Int = 6) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 5) { [weak self] in
            guard let self, self.operation == operation, !self.closing, self.message == reported else { return }
            guard !engine.isCurrent else {
                if checks > 1 { self.watch(engine, reported: reported, operation: operation, checks: checks - 1) }
                return
            }
            self.message = Self.engineStoppedMessage
        }
    }

    private static let engineStoppedMessage = "OpenCode's background engine stopped after connecting. Reopen OpenCode, then choose Allow when Stark asks about the new engine."
    private static let reloadRequestedMessage = "Asked OpenCode to reload its Stark connection."

    func disconnect() {
        guard !busy, !opening, !closing else { return }
        discoveryScope = UUID().uuidString
        observedModels.removeAll()
        observedPeer = nil
        observedAt = nil
        busy = true
        approved = false
        disconnectPending = true
        clientActive = false
        engines = []
        pendingEngine = nil
        denied.removeAll()
        capabilities.clear(.unapproved)
        operation = UUID()
        let expected = operation
        let expectedSession = apiSession
        let finish: (Bool) -> Void = { [weak self] revoked in
            guard let self, self.operation == expected else { return }
            let storage = self.storage
            self.queue.async { [weak self] in
                let result = Result { try storage.save(OpenCodeEngineApprovals()) }
                DispatchQueue.main.async {
                    guard let self, self.operation == expected, !self.closing else { return }
                    self.busy = false
                    switch result {
                    case .success:
                        if revoked || self.apiSession != expectedSession {
                            self.disconnectPending = false
                            self.message = "OpenCode disconnected."
                        } else {
                            self.message = "OpenCode disconnection is pending. Choose Retry Disconnect, or quit Stark to stop remaining requests."
                        }
                    case .failure:
                        self.message = revoked || self.apiSession != expectedSession
                            ? "OpenCode is disabled for this Stark session. Unlock Keychain and choose Disconnect again to remember this after a restart."
                            : "OpenCode disconnection is pending. Quit Stark to stop remaining requests. Unlock Keychain and choose Disconnect again to remember this after a restart."
                    }
                }
            }
        }
        // Revoke only OpenCode's grants; OpenWork keeps its connection.
        if apiSession.isEmpty { finish(true) }
        else { capabilities.revoke(completion: finish) }
    }

    func shutdown() {
        closing = true
        openOperation = nil
        opening = false
        discoveryScope = UUID().uuidString
        operation = UUID()
        capabilities.shutdown()
    }

    static func activeSessionIDs(from data: Data) -> [String]? {
        guard data.count <= 1_048_576,
              let reply = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              reply.count == 1,
              let sessions = reply["data"] as? [String: Any],
              sessions.count <= 16 else { return nil }
        var ids: [String] = []
        for (id, value) in sessions {
            guard id.hasPrefix("ses"), id.utf8.count <= 512,
                  let state = value as? [String: Any], state.count == 1,
                  state["type"] as? String == "running" else { return nil }
            ids.append(id)
        }
        return ids.sorted()
    }

    static func sessionModelRequest(modelID: String) -> Data? {
        guard !modelID.isEmpty, modelID.utf8.count <= 1024, !modelID.contains("#"),
              !modelID.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) }) else {
            return nil
        }
        return try? JSONSerialization.data(
            withJSONObject: ["model": ["id": modelID, "providerID": "stark"]],
            options: [.sortedKeys, .withoutEscapingSlashes])
    }

    private static func selectActiveSessions(engine: OpenCodeEngine, modelID: String) throws {
        guard engine.process.isCurrent, let executable = DesktopClientPeer.executable(engine.process.pid),
              DesktopClientPeer.verify(pid: engine.process.pid, identifier: DesktopClient.openCode.engineIdentifier,
                                       client: .openCode),
              let environment = DesktopClientPeer.launchEnvironment(engine.process.pid, client: .openCode, engine: true),
              environment.service,
              let request = sessionModelRequest(modelID: modelID) else {
            throw OpenCodeSessionSelectionError.unavailable
        }
        let active = try runAPI(["GET", "/api/session/active"], executable: executable, engine: engine,
                                environment: environment)
        guard let sessionIDs = activeSessionIDs(from: active) else {
            throw OpenCodeSessionSelectionError.unavailable
        }
        let body = String(decoding: request, as: UTF8.self)
        for sessionID in sessionIDs {
            guard let encoded = sessionID.addingPercentEncoding(
                withAllowedCharacters: CharacterSet.urlPathAllowed.subtracting(CharacterSet(charactersIn: "/?#"))
            ) else { throw OpenCodeSessionSelectionError.unavailable }
            _ = try runAPI(["POST", "/api/session/\(encoded)/model", "--data", body],
                           executable: executable, engine: engine, environment: environment)
        }
    }

    private static func runAPI(_ arguments: [String], executable: String, engine: OpenCodeEngine,
                               environment: DesktopLaunchEnvironment) throws -> Data {
        let process = Process(), output = Pipe()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = ["api"] + arguments
        process.environment = [
            "HOME": environment.home.isEmpty ? NSHomeDirectory() : environment.home,
            "OPENCODE_CONFIG_DIR": engine.configDirectory.path,
            "PATH": [
                URL(fileURLWithPath: executable).deletingLastPathComponent().path,
                "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin",
            ].joined(separator: ":"),
        ]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        do { try process.run() }
        catch { throw OpenCodeSessionSelectionError.unavailable }
        let timeout = DispatchWorkItem {
            if process.isRunning {
                process.terminate()
                DispatchQueue.global().asyncAfter(deadline: .now() + 1) {
                    if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL) }
                }
            }
        }
        DispatchQueue.global().asyncAfter(deadline: .now() + 10, execute: timeout)
        var data = Data()
        while let next = try? output.fileHandleForReading.read(upToCount: 4096), !next.isEmpty {
            data.append(next)
            if data.count > 1_048_576 {
                process.terminate()
                break
            }
        }
        process.waitUntilExit()
        timeout.cancel()
        guard process.terminationStatus == 0, data.count <= 1_048_576 else {
            throw OpenCodeSessionSelectionError.unavailable
        }
        return data
    }

    private static var bundledConnectorDirectory: URL? {
        guard let root = Bundle.main.resourceURL else { return nil }
        let directory = root.appendingPathComponent("OpenWorkConnector", isDirectory: true)
        return FileManager.default.fileExists(atPath: directory.appendingPathComponent("package.json").path) ? directory : nil
    }

    private static func storageMessage(_ error: Error) -> String {
        switch error as? APICredentialError {
        case .locked, .denied: return "Unlock your login Keychain and allow Stark's OpenCode Connection item, then connect again."
        case .corrupt: return "Stark's saved OpenCode approval is invalid. Choose Connect to replace that approval. Your API key has not changed."
        default: return "Stark could not save or read its OpenCode approval in Keychain. Check Keychain Access, then connect again."
        }
    }

    private static func canonicalDirectory(_ url: URL) -> URL? {
        guard let resolved = realpath(url.path, nil) else { return nil }
        defer { free(resolved) }
        return URL(fileURLWithPath: String(cString: resolved), isDirectory: true)
    }

    /// OpenCode Desktop's own `OPENCODE_DESKTOP_TEST_ROOT` isolates its data,
    /// XDG folders, staged engine and background-service registration.
    private static func testEnvironment(_ root: URL) throws -> [String: String] {
        let base = root.appendingPathComponent("opencode-desktop", isDirectory: true)
        let locations = ["OPENCODE_DESKTOP_TEST_ROOT": "", "HOME": "home", "USERPROFILE": "home",
                         "OPENCODE_CONFIG_DIR": "config/opencode"]
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        var values: [String: String] = [:]
        for (key, relative) in locations {
            let url = relative.isEmpty ? base : base.appendingPathComponent(relative, isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            values[key] = url.path
        }
        return values
    }
}

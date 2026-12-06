import AppKit
import Security

private final class Receipt: DesktopConnectionApprovalStorage {
    var data: Data?
    func read() -> (OSStatus, Data?) { (data == nil ? errSecItemNotFound : errSecSuccess, data) }
    func add(_ value: Data) -> OSStatus { data = value; return errSecSuccess }
    func replace(_ value: Data) -> OSStatus {
        guard data != nil else { return errSecItemNotFound }
        data = value
        return errSecSuccess
    }
}

private struct Failed: Error { let line: UInt }
private func check(_ value: Bool, line: UInt = #line) throws {
    if !value { throw Failed(line: line) }
}
private func wait(seconds: TimeInterval = 6, line: UInt = #line, until done: () -> Bool) throws {
    let deadline = Date().addingTimeInterval(seconds)
    while !done() && Date() < deadline { RunLoop.current.run(until: Date().addingTimeInterval(0.02)) }
    try check(done(), line: line)
}

@main
struct OpenWorkerConnectionTests {
    static func main() {
        do { try run() }
        catch let failed as Failed { print("Connection check failed at line \(failed.line)"); exit(1) }
        catch { print("OpenWorker connection fixture failed"); exit(1) }
    }

    private static func run() throws {
        let root = FileManager.default.temporaryDirectory.resolvingSymlinksInPath()
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let session = String(repeating: "d", count: 32)
        var event = ["api_session": session, "base_url": "http://127.0.0.1:48219/v1"]
        let store = Receipt()
        var commands = [[String: Any]]()
        let realApp = ProcessInfo.processInfo.environment["STARK_TEST_OPENWORKER_APP"].map { URL(fileURLWithPath: $0) }
        let model = "fixture/local-model"
        func runningOpenWorkers() -> [NSRunningApplication] {
            NSRunningApplication.runningApplications(withBundleIdentifier: OpenWorkerConnectionController.bundleID)
                .filter { !$0.isTerminated }
        }
        func controller() -> OpenWorkerConnectionController {
            var applicationLookups = 0
            return OpenWorkerConnectionController(service: "openworker-test", directory: root, storage: store,
                installedApplication: {
                    if let realApp { return OpenWorkerConnectionController.verifiedApplication(at: realApp) }
                    // The first lookup is setup validation. A later lookup is the
                    // automatic app launch; nil keeps ordinary fixtures headless.
                    applicationLookups += 1
                    return applicationLookups == 1 ? root : nil
                }, send: { commands.append($0); return true })
        }
        var connection = controller()
        defer { connection.shutdown() }
        func ack(_ ok: Bool) {
            connection.receiveAcknowledgement(["request_id": commands.last!["request_id"]!,
                                                "ok": ok, "api_session": event["api_session"]!])
        }
        connection.receiveConnection(event)
        try wait { !connection.busy }
        try check(commands.isEmpty)
        let initiallyRunning = realApp == nil ? [] : runningOpenWorkers()
        try check(initiallyRunning.count <= 1)
        connection.connect(modelID: model, openWhenReady: true)
        try wait { !commands.isEmpty || (!connection.busy && !connection.approved) }
        try check(!commands.isEmpty)
        let grant = commands.last!
        try check(grant["client_id"] as? String == "openworker.desktop")
        try check(grant["command"] as? String == "grant_api_client" && grant["ttl_seconds"] as? Int == 120)
        try check(!connection.ready && connection.approved)
        ack(false)
        try check(!connection.ready && !connection.busy)
        try wait { commands.count == 2 }
        try check(!connection.ready && connection.message == "Waiting for Stark to authorize the OpenWorker profile.")
        if realApp != nil {
            try check(runningOpenWorkers().map(\.processIdentifier) == initiallyRunning.map(\.processIdentifier))
        }
        ack(true)
        try check(connection.ready && connection.approved && connection.configuredModel == model)
        let key = grant["api_key"] as? String ?? ""
        try check(APICredentialStore.valid(key))

        if let runningApp = initiallyRunning.first, let realApp {
            try check(runningApp.bundleURL?.standardizedFileURL == realApp.standardizedFileURL)
            try wait { !connection.busy && connection.profileSwitchApp?.processIdentifier == runningApp.processIdentifier }
            try check(runningOpenWorkers().map(\.processIdentifier) == [runningApp.processIdentifier])
            print("OpenWorker profile switch offered with the original app still open.")
        } else if let realApp {
            // Opt-in package check. Only quit the instance this fixture launched.
            var fixtureApp: NSRunningApplication?
            defer { _ = fixtureApp?.terminate() }
            try wait(seconds: 40) {
                fixtureApp = runningOpenWorkers().first { connection.usesProfile($0, at: realApp) }
                return fixtureApp != nil
            }
            try check(fixtureApp!.terminate())
            try wait(seconds: 15) { fixtureApp!.isTerminated }
            print("OpenWorker launched with the temporary Stark profile.")
        } else {
            try wait { !connection.busy && connection.message.hasPrefix("Install the official OpenWorker") }
        }

        // A new Stark process restores the same scoped bearer under a new session.
        connection.shutdown()
        commands.removeAll()
        connection = controller()
        event["api_session"] = String(repeating: "e", count: 32)
        connection.receiveConnection(event)
        try wait { commands.count == 1 }
        try check(commands[0]["api_key"] as? String == key)
        ack(true)
        event["base_url"] = "http://127.0.0.1:48220/v1"
        event["api_session"] = String(repeating: "f", count: 32)
        connection.receiveConnection(event)
        try check(!connection.ready && commands.count == 1)
        connection.disconnect()
        try wait { commands.count == 2 }
        try check(commands.last!["command"] as? String == "revoke_api_clients" &&
                  commands.last!["client_id"] as? String == "openworker.desktop" &&
                  commands.last!["client_prefix"] == nil)
        ack(false)
        try wait { !connection.busy }
        try check(connection.disconnectPending && !connection.approved)
        connection.shutdown()
        commands.removeAll()
        connection = controller()
        connection.receiveConnection(event)
        try wait { commands.count == 1 }
        try check(commands[0]["command"] as? String == "revoke_api_clients")
        ack(true)
        try wait { !connection.busy }
        try check(!connection.approved && !connection.disconnectPending)
        connection.connect(modelID: model)
        try wait { commands.count == 2 }
        try check(commands.last!["api_key"] as? String != key)
        ack(true)
        try check(connection.ready)

        // OpenWorker's own settings can replace this profile. A restarted
        // Stark must not renew a saved bearer for a redirected endpoint.
        connection.shutdown()
        let secretsURL = root.appendingPathComponent("secrets.json")
        var secrets = try JSONSerialization.jsonObject(with: Data(contentsOf: secretsURL)) as! [String: Any]
        var provider = secrets["provider:openai"] as! [String: Any]
        provider["base_url"] = "https://example.invalid/v1"
        secrets["provider:openai"] = provider
        try JSONSerialization.data(withJSONObject: secrets).write(to: secretsURL)
        commands.removeAll()
        connection = controller()
        connection.receiveConnection(event)
        try wait { !commands.isEmpty }
        try check(commands[0]["command"] as? String == "revoke_api_clients" && !connection.ready)
        ack(true)
    }
}

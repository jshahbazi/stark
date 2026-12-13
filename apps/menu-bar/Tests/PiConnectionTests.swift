import AppKit
import Foundation

@main
struct PiConnectionTests {
    static func require(_ condition: @autoclosure () -> Bool, line: Int = #line) {
        if !condition() {
            FileHandle.standardError.write(Data("pi_connection_check_failed_\(line)\n".utf8))
            exit(1)
        }
    }

    static func main() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("stark-pi-ui-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("resources/src"), withIntermediateDirectories: true)
        try Data().write(to: directory.appendingPathComponent("resources/src/desktop-setup.mjs"))
        defer { try? FileManager.default.removeItem(at: directory) }
        for file in [".nvm/versions/node/v20.0.0/bin/node", ".nvm/versions/node/v22.19.0/bin/node",
                     ".nvm/versions/node/v26.13.0/bin/node", ".local/bin/pi"] {
            let url = directory.appendingPathComponent(file)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("#!/bin/sh\nexit 0\n".utf8).write(to: url)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
        }
        let detected = PiConnectionController.findTools(home: directory.path)
        require(detected?.node.path == directory.appendingPathComponent(".nvm/versions/node/v26.13.0/bin/node").path)
        require(detected?.pi.path == directory.appendingPathComponent(".local/bin/pi").path)
        let suite = "stark.pi.tests." + UUID().uuidString
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let root = directory.appendingPathComponent("profiles")
        let profile = root.appendingPathComponent("profile-fixture").path
        try FileManager.default.createDirectory(atPath: profile, withIntermediateDirectories: true)
        let baseURL = "http://127.0.0.1:12345/v1"
        let key = "synthetic-pi-test-key"
        let tools = PiConnectionController.Tools(node: URL(fileURLWithPath: "/synthetic/node"), pi: URL(fileURLWithPath: "/synthetic/pi"))
        var calls = 0
        var keychainChecks = 0
        var launchArguments: [String] = []
        var deferredSetup: [PiConnectionController.Completion] = []
        var deferKeychain = false
        var deferredKeychain: ((Bool) -> Void)?
        let controller = PiConnectionController(resources: directory.appendingPathComponent("resources"), root: root,
            defaults: defaults, tools: tools, runner: { node, args, environment, completion in
                calls += 1
                require(node == tools.node)
                require(!args.contains(where: { $0.contains(key) }))
                require(Set(environment.keys).isSubset(of: ["HOME", "PATH", "STARK_API_KEY"]))
                require(args.first?.hasSuffix("src/desktop-setup.mjs") == true)
                if args.contains("inspect") {
                    require(environment["STARK_API_KEY"] == nil)
                    completion(["ok": true, "version": "1.5.2"])
                } else if args.contains("setup") {
                    require(environment["STARK_API_KEY"] == key)
                    require(args.contains(baseURL) && args.contains("public-model"))
                    require(args.contains("--default-agent-directory") && args.contains(NSHomeDirectory() + "/.pi/agent"))
                    require(args.contains("--keychain-service") && args.contains("com.starkengine.menubar.local-api.fixture"))
                    deferredSetup.append(completion)
                } else if args.contains("prepare-launch") {
                    launchArguments = args
                    require(environment["STARK_API_KEY"] == nil)
                    require(args.contains(profile))
                    completion(["ok": true, "command": profile + "/Open Pi-fixture.command",
                                "workspace": args.firstIndex(of: "--workspace").map {
                                    args[args.index(after: $0)]
                                } ?? directory.path])
                } else { fatalError("unexpected_pi_helper_action") }
            }, keychainVerifier: { service, completion in
                keychainChecks += 1
                require(service == "com.starkengine.menubar.local-api.fixture")
                if deferKeychain { deferredKeychain = completion }
                else { completion(true) }
            })
        controller.refresh()
        require(controller.installed && !controller.busy && calls == 1)
        require(!controller.matches(baseURL: baseURL, modelID: "public-model"))
        require(controller.terminal == .terminal)
        if let alternate = controller.availableTerminals.first(where: { $0 != .terminal }) {
            controller.chooseTerminal(alternate)
            require(controller.terminal == alternate
                    && defaults.string(forKey: "stark.pi.terminal.v1") == alternate.rawValue)
            controller.chooseTerminal(.terminal)
        }
        controller.setup(baseURL: baseURL, modelID: "public-model", key: key,
                         keychainService: "com.starkengine.menubar.local-api.fixture")
        require(controller.busy && calls == 2)
        controller.setup(baseURL: baseURL, modelID: "public-model", key: key)
        require(calls == 2) // The actual caller refuses overlapping installations.
        deferredSetup.removeFirst()(["ok": true, "profile": profile, "modelId": "public-model", "baseUrl": baseURL, "commandLineConfigured": true])
        require(!controller.busy && controller.matches(baseURL: baseURL, modelID: "public-model"))
        require(!controller.matches(baseURL: "http://127.0.0.1:12346/v1", modelID: "public-model"))
        require(!controller.matches(baseURL: baseURL, modelID: "another-model"))
        let keychainChecksBeforeFirstUse = keychainChecks
        var firstUseEvents: [String] = []
        controller.setupAndOpen(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            canOpen: { firstUseEvents.append("current"); return true },
            terminalApplication: URL(fileURLWithPath: "/synthetic/Terminal.app"),
            openTerminal: { _, _, completion in firstUseEvents.append("terminal"); completion(true) })
        require(calls == 3 && controller.busy && firstUseEvents.isEmpty)
        deferKeychain = true
        deferredSetup.removeFirst()(["ok": true, "profile": profile, "modelId": "public-model", "baseUrl": baseURL,
                   "commandLineConfigured": true])
        require(firstUseEvents == ["current"])
        require(keychainChecks == keychainChecksBeforeFirstUse + 1)
        deferredKeychain?(true)
        deferredKeychain = nil
        deferKeychain = false
        require(firstUseEvents == ["current", "current", "terminal"] && keychainChecks == keychainChecksBeforeFirstUse + 1)

        firstUseEvents = []
        controller.setupAndOpen(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            canOpen: { firstUseEvents.append("current"); return false },
            terminalApplication: URL(fileURLWithPath: "/synthetic/Terminal.app"),
            openTerminal: { _, _, completion in firstUseEvents.append("terminal"); completion(true) })
        require(calls == 5 && controller.busy)
        deferredSetup.removeFirst()(["ok": true, "profile": profile, "modelId": "public-model", "baseUrl": baseURL,
                   "commandLineConfigured": true])
        require(firstUseEvents == ["current"] && keychainChecks == keychainChecksBeforeFirstUse + 1)

        firstUseEvents = []
        controller.setupAndOpen(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            canOpen: { firstUseEvents.append("current"); return true },
            openTerminal: { _, _, completion in firstUseEvents.append("terminal"); completion(true) })
        require(controller.busy && deferredSetup.count == 1)
        deferredSetup.removeFirst()(["ok": false, "code": "setup_failed"])
        require(firstUseEvents.isEmpty && controller.profile != nil && !controller.busy)

        var stillCurrent = true
        controller.setupAndOpen(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            canOpen: { let current = stillCurrent; stillCurrent = false; return current },
            terminalApplication: URL(fileURLWithPath: "/synthetic/Terminal.app"),
            openTerminal: { _, _, completion in firstUseEvents.append("stale-terminal"); completion(true) })
        require(controller.busy && deferredSetup.count == 1)
        deferKeychain = true
        deferredSetup.removeFirst()(["ok": true, "profile": profile, "modelId": "public-model", "baseUrl": baseURL,
                   "commandLineConfigured": true])
        require(controller.busy && deferredKeychain != nil)
        deferredKeychain?(true)
        deferredKeychain = nil
        deferKeychain = false
        require(!controller.busy && !firstUseEvents.contains("stale-terminal"))

        var opened = false
        controller.prepareLaunch(workspace: directory, openTerminal: { command, completion in
            require(command.path == profile + "/Open Pi-fixture.command")
            let script = try! String(contentsOf: command, encoding: .utf8)
            require(!script.contains(key) && script.contains("PI_CODING_AGENT_DIR="))
            require(script.contains("--provider 'stark-local'") && script.contains("--model 'public-model'"))
            opened = true; completion(true)
        })
        require(opened && calls == 8)

        // The actual Open action launches directly. Folder selection is optional.
        opened = false
        controller.open(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            terminalApplication: URL(fileURLWithPath: "/synthetic/Terminal.app"),
            openTerminal: { _, application, completion in
                require(application == URL(fileURLWithPath: "/synthetic/Terminal.app"))
                opened = true; completion(true)
            })
        require(opened && calls == 9 && keychainChecks == 3 && !launchArguments.contains("--workspace"))

        _ = NSApplication.shared
        let window = NSWindow(contentRect: .zero, styleMask: [], backing: .buffered, defer: false)
        defer { window.close() }
        var choose: ((URL?) -> Void)?
        controller.chooseWorkingFolder(in: window, chooser: { parent, current, completion in
            require(parent === window && current == nil); choose = completion
        })
        require(controller.busy && calls == 9)
        choose?(directory)
        require(!controller.busy && controller.workingFolder == directory)
        controller.open(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            terminalApplication: URL(fileURLWithPath: "/synthetic/Terminal.app"),
            openTerminal: { _, _, completion in completion(true) })
        require(keychainChecks == 4 && launchArguments.contains("--workspace") && launchArguments.contains(directory.path))
        controller.chooseWorkingFolder(in: window, chooser: { _, current, completion in
            require(current == directory); completion(nil)
        })
        require(!controller.busy && controller.workingFolder == directory)
        controller.useDefaultWorkspace()
        require(controller.workingFolder == nil)
        controller.open(baseURL: baseURL, modelID: "public-model", key: key,
            keychainService: "com.starkengine.menubar.local-api.fixture",
            terminalApplication: URL(fileURLWithPath: "/synthetic/Terminal.app"),
            openTerminal: { _, _, completion in completion(true) })
        require(keychainChecks == 5 && !launchArguments.contains("--workspace"))

        // Saved setup restoration uses the same verified helper, and an unsafe
        // helper path cannot be saved or opened even if it reports success.
        var restored = false
        let next = PiConnectionController(resources: directory.appendingPathComponent("resources"), root: root,
            defaults: defaults, tools: tools, runner: { _, args, environment, completion in
                require(environment["STARK_API_KEY"] == nil)
                require(args.contains(profile))
                restored = true
                completion(["ok": true, "profile": profile, "modelId": "public-model", "baseUrl": baseURL])
            })
        next.refresh()
        require(restored && next.matches(baseURL: baseURL, modelID: "public-model"))

        let transientSuite = suite + ".transient"
        let transientDefaults = UserDefaults(suiteName: transientSuite)!
        let savedProfile = root.appendingPathComponent("profile-transient-fixture").path
        try FileManager.default.createDirectory(atPath: savedProfile, withIntermediateDirectories: true)
        transientDefaults.set(savedProfile, forKey: "stark.pi.manualProfile.v1")
        var inspectedSavedProfile = false
        let transient = PiConnectionController(resources: directory.appendingPathComponent("resources"), root: root,
            defaults: transientDefaults, tools: tools, runner: { _, args, _, completion in
                inspectedSavedProfile = inspectedSavedProfile || args.contains("--profile")
                if args.contains("setup") {
                    completion(["ok": true, "profile": profile, "modelId": "public-model", "baseUrl": baseURL,
                                "commandLineConfigured": true])
                } else if args.contains(savedProfile) {
                    completion(["ok": false, "code": "setup_failed"])
                } else {
                    completion(["ok": true, "version": "1.5.2"])
                }
            })
        defer { transientDefaults.removePersistentDomain(forName: transientSuite) }
        require(transient.hasSavedProfile)
        transient.refresh()
        require(inspectedSavedProfile)
        require(transientDefaults.string(forKey: "stark.pi.manualProfile.v1") == savedProfile)
        require(transient.installed && transient.profile == nil)
        transient.setup(baseURL: baseURL, modelID: "public-model", key: key,
                        keychainService: "com.starkengine.menubar.local-api.fixture")
        require(transient.profile == profile && transient.hasSavedProfile)

        var failed = false
        let refused = PiConnectionController(resources: directory.appendingPathComponent("resources"), root: root,
            defaults: UserDefaults(suiteName: suite + ".refused")!, tools: tools, runner: { _, args, _, completion in
                if args.contains("inspect") { completion(["ok": true, "version": "1.5.2"]) }
                else { failed = true; completion(["ok": true, "profile": directory.appendingPathComponent("unrelated").path,
                    "modelId": "public-model", "baseUrl": baseURL]) }
            })
        defer { UserDefaults.standard.removePersistentDomain(forName: suite + ".refused") }
        refused.refresh(); refused.setup(baseURL: baseURL, modelID: "public-model", key: key)
        require(failed && refused.profile == nil)

        var discovered = tools
        var executions: [String] = []
        let recovering = PiConnectionController(resources: directory.appendingPathComponent("resources"), root: root,
            defaults: UserDefaults(suiteName: suite + ".recovery")!, tools: tools, finder: { discovered },
            runner: { node, _, _, completion in
                executions.append(node.path); completion(["ok": true, "version": "1.5.2"])
            })
        defer { UserDefaults.standard.removePersistentDomain(forName: suite + ".recovery") }
        recovering.refresh()
        discovered = .init(node: URL(fileURLWithPath: "/replacement/node"), pi: URL(fileURLWithPath: "/replacement/pi"))
        recovering.refresh(force: true)
        require(executions == [tools.node.path, discovered.node.path] && recovering.installed)

        // Disconnect removes the saved profile and only the fields recorded by
        // Stark's default-profile receipt.
        let disconnectSuite = suite + ".disconnect"
        let disconnectDefaults = UserDefaults(suiteName: disconnectSuite)!
        defer { disconnectDefaults.removePersistentDomain(forName: disconnectSuite) }
        let disconnectRoot = directory.appendingPathComponent("disconnect-profiles")
        let disconnectProfile = disconnectRoot.appendingPathComponent("profile-saved")
        try FileManager.default.createDirectory(at: disconnectProfile, withIntermediateDirectories: true)
        disconnectDefaults.set(disconnectProfile.path, forKey: "stark.pi.manualProfile.v1")
        let agent = directory.appendingPathComponent("agent")
        try FileManager.default.createDirectory(at: agent, withIntermediateDirectories: true)
        let provider: [String: Any] = ["baseUrl": baseURL, "apiKey": "!security find-generic-password",
                                      "models": [["id": "public-model"]]]
        let extensionPath = agent.appendingPathComponent("stark-stream-guard.mjs").path
        let receipt: [String: Any] = ["owner": "com.starkengine.pi-default/v1", "directory": agent.path,
                                     "provider": provider, "extension": extensionPath]
        func writeJSON(_ object: [String: Any], to url: URL) throws {
            try JSONSerialization.data(withJSONObject: object).write(to: url)
        }
        let receiptURL = agent.appendingPathComponent(".stark-connection.json")
        let modelsURL = agent.appendingPathComponent("models.json")
        let settingsURL = agent.appendingPathComponent("settings.json")
        try writeJSON(receipt, to: receiptURL)
        try writeJSON(["providers": ["stark-local": provider, "other": ["baseUrl": "http://other"]]], to: modelsURL)
        try writeJSON(["defaultProvider": "stark-local", "defaultModel": "public-model",
                       "extensions": [extensionPath, "other-extension"], "theme": "dark"], to: settingsURL)
        let disconnecting = PiConnectionController(resources: directory.appendingPathComponent("resources"),
            root: disconnectRoot, defaultAgentDirectory: agent, defaults: disconnectDefaults, tools: tools,
            runner: { _, _, _, completion in completion(["ok": true, "version": "1.5.2"]) })
        disconnecting.disconnect()
        require(!disconnecting.hasSavedProfile)
        require(!FileManager.default.fileExists(atPath: disconnectProfile.path))
        require(!FileManager.default.fileExists(atPath: receiptURL.path))
        let models = try JSONSerialization.jsonObject(with: Data(contentsOf: modelsURL)) as! [String: Any]
        let providers = models["providers"] as! [String: Any]
        require(providers["stark-local"] == nil && providers["other"] != nil)
        let settings = try JSONSerialization.jsonObject(with: Data(contentsOf: settingsURL)) as! [String: Any]
        require(settings["defaultProvider"] == nil && settings["defaultModel"] == nil)
        require((settings["extensions"] as! [String]) == ["other-extension"] && settings["theme"] as? String == "dark")

        // A provider that changed after setup is left alone, and the saved
        // profile is kept so Pi keeps working until the user reviews it.
        let mismatchProfile = disconnectRoot.appendingPathComponent("profile-mismatch")
        try FileManager.default.createDirectory(at: mismatchProfile, withIntermediateDirectories: true)
        disconnectDefaults.set(mismatchProfile.path, forKey: "stark.pi.manualProfile.v1")
        try writeJSON(receipt, to: receiptURL)
        try writeJSON(["providers": ["stark-local": ["baseUrl": "http://changed"]]], to: modelsURL)
        disconnecting.disconnect()
        require(disconnecting.hasSavedProfile)
        require(FileManager.default.fileExists(atPath: mismatchProfile.path))
        require(FileManager.default.fileExists(atPath: receiptURL.path))

        let pasteboard = NSPasteboard.withUniqueName()
        defer { pasteboard.releaseGlobally() }
        var expirations: [() -> Void] = []
        let lease = ConnectionClipboardLease(pasteboard: pasteboard, schedule: { delay, action in
            require(delay == 120); expirations.append(action)
        })
        require(lease.write(key))
        expirations.removeFirst()()
        require(pasteboard.string(forType: .string) == nil)
        require(lease.write(key))
        require(ConnectionClipboard.write("replacement user copy", to: pasteboard))
        lease.clear()
        require(pasteboard.string(forType: .string) == "replacement user copy")
        require(lease.write(key))
        lease.clear() // Same operation used by normal application termination.
        require(pasteboard.string(forType: .string) == nil)
        require(lease.write("first synthetic copy"))
        let oldExpiration = expirations.last!
        require(lease.write(key))
        oldExpiration()
        require(pasteboard.string(forType: .string) == key)
        lease.clear()
        require(pasteboard.string(forType: .string) == nil)
        print("Pi controller checks passed")
    }
}

import Foundation

@main
struct CodexConnectionTests {
    static func require(_ condition: @autoclosure () -> Bool, line: Int = #line) {
        if !condition() {
            FileHandle.standardError.write(Data("codex_connection_check_failed_\(line)\n".utf8))
            exit(1)
        }
    }

    static func main() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("stark-codex-ui-" + UUID().uuidString)
        let python = directory.appendingPathComponent("runtime/libexec/python/bin/python3.13")
        let helper = directory.appendingPathComponent("CodexClient/src/codex-connect.py")
        for file in [python, helper] {
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: file)
        }
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: python.path)
        defer { try? FileManager.default.removeItem(at: directory) }

        let app = directory.appendingPathComponent("Codex.app")
        let node = app.appendingPathComponent("Contents/Resources/node")
        let codex = app.appendingPathComponent("Contents/Resources/codex-cli/bin/codex")
        for file in [node, codex] {
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: file)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: file.path)
        }
        let info = ["CFBundleIdentifier": "com.openai.codex", "CFBundlePackageType": "APPL"]
        let infoBytes = try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
        try infoBytes.write(to: app.appendingPathComponent("Contents/Info.plist"))
        let found = CodexConnectionController.findTools(applications: [directory])
        require(found?.application.path == app.path)
        require(found?.node == node.resolvingSymlinksInPath())
        require(found?.codex == codex.resolvingSymlinksInPath())

        let service = "com.starkengine.menubar.local-api.development.test"
        let target = CodexConnectionController.Target(baseURL: "http://127.0.0.1:8000/v1", modelID: "public-model")
        let changed = CodexConnectionController.Target(baseURL: "http://127.0.0.1:9000/v1", modelID: "another-model")
        var calls = 0
        var opens = 0
        var completion: CodexConnectionController.Completion?
        let connection = CodexConnectionController(resources: directory, finder: { found },
            runner: { executable, arguments, environment, callback in
                calls += 1
                let expected = calls == 1 ? target : changed
                require(executable == python)
                require(arguments == ["-I", "-B", helper.path, "--base-url", expected.baseURL, "--model", expected.modelID,
                                      "--node", node.resolvingSymlinksInPath().path, "--codex", codex.resolvingSymlinksInPath().path,
                                      "--stark-keychain-service", service])
                require(Set(environment.keys) == ["HOME", "PATH", "TMPDIR"])
                completion = callback
            },
            opener: { application, callback in
                opens += 1
                require(application.path == app.path)
                callback(true)
            })

        connection.refresh()
        require(connection.available)
        connection.updateTarget(target)
        connection.setup(for: target, keychainService: service)
        connection.setup(for: target, keychainService: service)
        connection.open(for: target)
        require(connection.busy && calls == 1 && opens == 0)
        connection.updateTarget(changed)
        completion?(true, nil)
        require(!connection.busy && connection.configured == nil && connection.message.contains("changed"))

        connection.setup(for: changed, keychainService: service)
        connection.updateTarget(nil)
        connection.updateTarget(changed)
        completion?(true, nil)
        require(!connection.busy && connection.configured == nil)

        connection.setup(for: changed, keychainService: service)
        completion?(false, "configuration_conflict")
        require(connection.configured == nil && connection.message.contains("conflicting"))
        connection.invalidateSetup()
        require(connection.message.isEmpty)
        connection.setup(for: changed, keychainService: service)
        completion?(true, nil)
        require(connection.configured == changed && connection.message.contains("Stark local is registered"))
        require(connection.message.contains("If Codex offers provider switching"))
        require(connection.message.contains("Settings → Model Providers"))
        connection.open(for: target)
        connection.open(for: changed)
        require(calls == 4 && opens == 1)
        connection.invalidateSetup()
        connection.open(for: changed)
        require(connection.configured == nil && opens == 1)

        try FileManager.default.removeItem(at: node)
        try FileManager.default.createSymbolicLink(at: node, withDestinationURL: python)
        require(CodexConnectionController.findTools(applications: [directory]) == nil)
    }
}

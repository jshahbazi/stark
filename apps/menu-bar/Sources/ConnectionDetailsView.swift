import AppKit
import SwiftUI

struct ConnectionDetailsView: View {
    @ObservedObject var engine: EngineController
    let manage: () -> Void
    let close: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var section = Section.apps
    @State private var revealKey = false
    @State private var copied = ""
    @State private var inspectedModelID = ""
    @State private var portText = ""
    @State private var confirmRegeneration = false
    @State private var hasMoreBelow = false
    @State private var mode = StarkInterfaceMode.beginner
    @State private var expandedApp: String?

    private enum Section: String, CaseIterable {
        case apps = "Apps"
        case other = "Connect your own app"
    }

    private var canConnect: Bool { !engine.apiBaseURL.isEmpty && !engine.apiKey.isEmpty }
    private var canOpenManagedApp: Bool {
        !engine.runningAppModelID.isEmpty && engine.supportsTools && engine.contextCapacityKnown
    }
    private var hasKey: Bool { !engine.apiKey.isEmpty }
    private var apiModels: [InstalledModel] {
        engine.models.filter { !$0.decisionOnly && !(engine.decisionModel && $0.id == engine.loadedID) }
    }
    private var modelID: String {
        // Chat-capable models serve apps independently of the Playground mode.
        !engine.decisionModel && apiModels.contains(where: { $0.id == engine.loadedID }) &&
            !["idle", "error", "loading", "stopping"].contains(engine.state) ? engine.loadedID : ""
    }
    private var inspectedLibraryID: String {
        if apiModels.contains(where: { $0.id == inspectedModelID }) { return inspectedModelID }
        if apiModels.contains(where: { $0.id == engine.loadedID }) { return engine.loadedID }
        if apiModels.contains(where: { $0.id == engine.selectedID }) { return engine.selectedID }
        return apiModels.first?.id ?? ""
    }
    private var displayedModelID: String {
        apiModels.first { $0.id == inspectedLibraryID }?.apiID ?? ""
    }
    private var connectionInfo: ConnectionInfo {
        ConnectionInfo(
            baseURL: engine.apiBaseURL, apiKey: engine.apiKey, modelID: displayedModelID,
            runningModelID: engine.runningAppModelID,
            selectedModelIsRunning: !modelID.isEmpty && inspectedLibraryID == modelID,
            status: engine.state, contextTokens: engine.apiContextTokens, maxNewTokens: engine.apiMaxNewTokens,
            contextCapacityKnown: engine.contextCapacityKnown,
            images: engine.supportsImages && !modelID.isEmpty,
            imageVerification: engine.imageVerification,
            tools: engine.supportsTools && !modelID.isEmpty,
            toolParser: engine.toolParser
        )
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                Text("Connections").font(.title2.weight(.semibold))
                Spacer(minLength: 0)
                Picker("Mode", selection: $mode) {
                    ForEach(StarkInterfaceMode.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden().frame(width: 180)
                .accessibilityLabel("Beginner or Advanced connections")
            }
            .padding(.horizontal, 24).padding(.top, 20).padding(.bottom, 12)
            Divider()
            ScrollView {
                Group {
                    if mode == .beginner { beginnerContent } else { advancedContent }
                }
                .padding(24).frame(maxWidth: .infinity, alignment: .leading)
            }
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.visibleRect.maxY + 1 < geometry.contentSize.height
            } action: { _, hasMore in
                hasMoreBelow = hasMore
            }
            Divider()
            HStack {
                Label("Only on this Mac · Keep Stark open", systemImage: "laptopcomputer")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
                if hasMoreBelow {
                    Label("Scroll for more", systemImage: "chevron.down")
                        .font(.caption.weight(.medium)).foregroundStyle(.secondary)
                    Spacer()
                }
                Button("Done", action: close).keyboardShortcut(.cancelAction)
            }.padding(.horizontal, 24).padding(.vertical, 14)
        }
        .frame(width: 570, height: 680)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear { portText = String(engine.apiPort) }
        .onChange(of: engine.apiPort) { _, port in portText = String(port) }
        .onChange(of: engine.apiKey) { _, _ in revealKey = false }
        .onChange(of: engine.loadedID) { _, _ in inspectedModelID = "" }
        .onChange(of: section) { _, _ in revealKey = false; copied = "" }
        .onChange(of: mode) { _, value in if value == .beginner { expandedApp = nil }; revealKey = false; copied = "" }
        .onDisappear { revealKey = false }
    }

    private var advancedContent: some View {
        VStack(alignment: .leading, spacing: 20) {
            modelSummary
            if engine.apiMessage != "Local API is available on this Mac." { apiStatus }
            OpenCodeEngineApprovalView(connection: engine.desktopConnections.openCode)
            Picker("Connection type", selection: $section) {
                ForEach(Section.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented).labelsHidden().accessibilityLabel("Connection type")
            .frame(maxWidth: .infinity)
            if section == .apps { apps } else { manualSettings }
            if !copied.isEmpty { Text("Copied \(copied)").font(.caption).foregroundStyle(.secondary) }
        }
    }

    private var beginnerContent: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 5) {
                Text("Not sure what this is?").font(.headline)
                Text("Stark runs the model on your Mac. An app you already use connects to it here. Pick an app, open it, and start typing there.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            beginnerRecommendation
            Text("Other apps you can use")
                .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            beginnerRow(id: "opencode", name: "OpenCode Desktop", kind: "Coding app",
                        state: engine.desktopConnections.openCode.approved ? "Ready" : "Not connected",
                        ready: engine.desktopConnections.openCode.approved) {
                OpenCodeConnectionView(connection: engine.desktopConnections.openCode,
                                       modelID: connectionInfo.runningModelID,
                                       contextTokens: engine.apiContextTokens,
                                       canOpen: canOpenManagedApp, canConnect: canConnect && canOpenManagedApp,
                                       connect: engine.connectOpenCode,
                                       connectAndOpen: { engine.desktopConnections.openCode.connectAndOpen(model: appModelForConnection()) })
            }
            beginnerRow(id: "openworker", name: "OpenWorker", kind: "Work app",
                        state: engine.openWorkerConnection.approved ? "Ready" : "Not connected",
                        ready: engine.openWorkerConnection.approved) {
                OpenWorkerConnectionView(connection: engine.openWorkerConnection,
                                         modelID: engine.supportsTools ? connectionInfo.runningModelID : "", canConnect: canConnect)
            }
            beginnerRow(id: "pi", name: "Pi", kind: "Terminal app",
                        state: engine.piConnection.hasSavedProfile ? "Ready" : "Not connected",
                        ready: engine.piConnection.hasSavedProfile) {
                PiConnectionView(connection: engine.piConnection, baseURL: engine.apiBaseURL,
                                 modelID: connectionInfo.runningModelID, key: engine.apiKey,
                                 toolsAvailable: engine.supportsTools && !modelID.isEmpty,
                                 setupIsCurrent: { [weak engine] baseURL, modelID, key in
                                     guard let engine else { return false }
                                     return engine.supportsTools && engine.runningAppModelID == modelID
                                         && engine.apiBaseURL == baseURL && engine.apiKey == key
                                 })
            }
            beginnerRow(id: "custom", name: "Another app", kind: "Any compatible app",
                        state: canConnect ? "Settings ready" : "Not available",
                        ready: canConnect) {
                manualSettings
            }
            Label("Only apps on this Mac can connect. Nothing leaves your computer.", systemImage: "lock")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var beginnerRecommendation: some View {
        let openWork = engine.desktopConnections.openWork
        return VStack(alignment: .leading, spacing: 10) {
            Text("Recommended for most people").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            HStack(spacing: 10) {
                Image(systemName: "macwindow").font(.title3).foregroundStyle(.secondary)
                    .frame(width: 32, height: 32).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text("OpenWork").font(.headline)
                    Text("General work app").font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Label(openWork.approved ? "Ready" : "Not connected", systemImage: "circle.fill")
                    .font(.caption).foregroundStyle(openWork.approved ? .green : .secondary)
            }
            Text("A workspace for your local model. It works with Stark out of the box, so there is nothing to copy or configure.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                if openWork.approved {
                    Button("Open OpenWork") { openWork.open(modelID: connectionInfo.runningModelID, contextTokens: engine.apiContextTokens) }
                        .buttonStyle(.borderedProminent).disabled(!canOpenManagedApp || openWork.busy)
                } else {
                    Button("Set up OpenWork") {
                        openWork.connectAndOpen(model: appModelForConnection())
                    }
                    .buttonStyle(.borderedProminent).disabled(!(canConnect && canOpenManagedApp) || openWork.busy)
                }
                Button(expandedApp == "openwork" ? "Hide details" : "See details") {
                    expandedApp = expandedApp == "openwork" ? nil : "openwork"
                }
            }
            if expandedApp == "openwork" {
                OpenWorkConnectionView(connection: openWork,
                                       modelID: connectionInfo.runningModelID,
                                       contextTokens: engine.apiContextTokens,
                                       canOpen: canOpenManagedApp, canConnect: canConnect && canOpenManagedApp,
                                       connectAndOpen: { openWork.connectAndOpen(model: appModelForConnection()) })
                    .padding(.top, 2)
            }
        }
        .padding(14)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
    }

    @ViewBuilder
    private func beginnerRow<Content: View>(id: String, name: String, kind: String, state: String,
                                           ready: Bool, @ViewBuilder content: @escaping () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                expandedApp = expandedApp == id ? nil : id
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: "square.stack").font(.callout).foregroundStyle(.secondary)
                        .frame(width: 24).accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(name).font(.callout.weight(.medium))
                        Text(kind).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                    Text(state).font(.caption).foregroundStyle(ready ? .green : .secondary)
                    Image(systemName: expandedApp == id ? "chevron.up" : "chevron.down")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(name + ", " + state)
            .accessibilityValue(expandedApp == id ? "Expanded" : "Collapsed")
            if expandedApp == id { content() }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.5), in: RoundedRectangle(cornerRadius: 9))
    }

    private var modelSummary: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Image(systemName: "cpu").font(.title3).foregroundStyle(.secondary)
                    .frame(width: 32, height: 32).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    if !modelID.isEmpty {
                        Text(engine.activeName)
                            .font(.headline).fixedSize(horizontal: false, vertical: true)
                        if !engine.supportsTools && section == .apps {
                            Text("Choose a model with tool support to use it in these apps.")
                                .font(.caption).foregroundStyle(.secondary)
                        } else {
                            Text(engine.supportsTools ? "Tool use available" : "Text chat available")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                        if section == .apps && engine.supportsTools && !engine.contextCapacityKnown {
                            Text("OpenWork and OpenCode need a model with a known context limit.")
                                .font(.caption).foregroundStyle(.secondary)
                        }
                    } else {
                        HStack(alignment: .center, spacing: 8) {
                            Image(systemName: "circle.fill")
                                .font(.system(size: 8)).foregroundStyle(.red).accessibilityHidden(true)
                            Text(engine.state == "loading" ? "Starting your model…" : "Start a chat model to use it in your apps.")
                                .font(.body).fixedSize(horizontal: false, vertical: true)
                        }
                        .phaseAnimator(reduceMotion ? [false] : [false, true]) { content, dimmed in
                            content.opacity(dimmed ? 0.4 : 1)
                        } animation: { _ in
                            .easeInOut(duration: 1.2)
                        }
                    }
                }
                Spacer(minLength: 8)
                if !modelID.isEmpty {
                    Label(engine.state == "generating" ? "In use" : engine.busy ? "Busy" : "Running", systemImage: "circle.fill")
                        .font(.caption).foregroundStyle(engine.busy ? .orange : .green)
                }
            }
            if let error = engine.errorMessage {
                Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 12) {
                if engine.startableAppChatModel != nil {
                    Button("Start Chat Model", action: engine.startAppChatModel).buttonStyle(.borderedProminent)
                }
                Button("Manage Models", action: manage).buttonStyle(.link).font(.caption)
            }
        }
        .padding(14).background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
    }

    private var apiStatus: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(engine.apiMessage).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
            if !canConnect { Button("Retry API") { engine.retryAPI() }.disabled(engine.apiCredentialBusy) }
        }
    }

    private var apps: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(spacing: 0) {
                OpenWorkConnectionView(connection: engine.desktopConnections.openWork,
                                       modelID: connectionInfo.runningModelID,
                                       contextTokens: engine.apiContextTokens,
                                       canOpen: canOpenManagedApp, canConnect: canConnect && canOpenManagedApp,
                                       connectAndOpen: { engine.desktopConnections.openWork.connectAndOpen(model: appModelForConnection()) })
                Divider()
                OpenCodeConnectionView(connection: engine.desktopConnections.openCode,
                                       modelID: connectionInfo.runningModelID,
                                       contextTokens: engine.apiContextTokens,
                                       canOpen: canOpenManagedApp, canConnect: canConnect && canOpenManagedApp,
                                       connect: engine.connectOpenCode,
                                       connectAndOpen: { engine.desktopConnections.openCode.connectAndOpen(model: appModelForConnection()) })
            }
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
            Label("No API key to paste. Your key stays in Stark’s Keychain.", systemImage: "key")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            OpenWorkerConnectionView(connection: engine.openWorkerConnection,
                                     modelID: engine.supportsTools ? connectionInfo.runningModelID : "", canConnect: canConnect)
            PiConnectionView(connection: engine.piConnection, baseURL: engine.apiBaseURL,
                             modelID: connectionInfo.runningModelID, key: engine.apiKey,
                             toolsAvailable: engine.supportsTools && !modelID.isEmpty,
                             setupIsCurrent: { [weak engine] baseURL, modelID, key in
                                 guard let engine else { return false }
                                 return engine.supportsTools && engine.runningAppModelID == modelID
                                     && engine.apiBaseURL == baseURL && engine.apiKey == key
                             })
            DisclosureGroup("Having trouble connecting?") {
                VStack(alignment: .leading, spacing: 10) {
                    Text("If you added a provider named stark manually, remove it in that app’s settings, then reconnect here.")
                    Text("If Stark is missing in OpenCode, quit OpenCode, run opencode service stop in Terminal, reopen OpenCode, then allow its new engine here.")
                    Text("For the standalone OpenCode CLI, use the settings under Connect your own app. A terminal session sharing an approved Desktop engine can also use that engine’s Stark connection.")
                }
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true).padding(.top, 8)
            }.font(.caption)
        }
    }

    private func appModelForConnection() -> () -> (modelID: String, contextTokens: Int)? {
        let modelID = engine.runningAppModelID
        let baseURL = engine.apiBaseURL
        return { [weak engine] in
            guard let engine, !modelID.isEmpty, engine.runningAppModelID == modelID,
                  engine.apiBaseURL == baseURL, engine.supportsTools, engine.contextCapacityKnown else { return nil }
            return (modelID, engine.apiContextTokens)
        }
    }

    private var manualSettings: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Text("Connect any compatible app").font(.headline)
                Text("Choose OpenAI-compatible or Custom OpenAI in its provider settings.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            VStack(alignment: .leading, spacing: 14) {
                field("Base URL", value: engine.apiBaseURL, placeholder: "Unavailable")
                Divider()
                modelSettings
                Divider()
                VStack(alignment: .leading, spacing: 5) {
                    Text("API key").font(.caption).foregroundStyle(.secondary)
                    HStack {
                        Text(hasKey ? (revealKey ? engine.apiKey : String(repeating: "•", count: 24)) : "Unavailable")
                            .font(.system(.callout, design: .monospaced)).textSelection(.disabled).privacySensitive()
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer()
                        Button(revealKey ? "Hide" : "Show") { revealKey.toggle() }.disabled(!hasKey)
                            .accessibilityLabel(revealKey ? "Hide API key" : "Show API key")
                        Button("Copy") { copy(engine.apiKey, label: "API key", sensitive: true) }.disabled(!hasKey)
                            .accessibilityLabel("Copy API key")
                    }
                }
            }
            .padding(14).background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            Label(hasKey ? "Saved securely. These settings stay the same when Stark restarts."
                         : "Stark stores your API key in macOS Keychain. See the API recovery details above.", systemImage: "key")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            DisclosureGroup("Advanced settings") { advancedSettings.padding(.top, 12) }.font(.caption)
        }
    }

    private var modelSettings: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                Text("Model ID").font(.caption).foregroundStyle(.secondary)
                Spacer()
                if apiModels.count > 1 {
                    Picker("Model", selection: Binding(get: { inspectedLibraryID }, set: { inspectedModelID = $0 })) {
                        ForEach(apiModels) { model in
                            Text(model.displayName + (model.id == engine.loadedID ? " (Loaded)" : ""))
                                .tag(model.id)
                        }
                    }
                    .pickerStyle(.menu).labelsHidden().frame(maxWidth: 200).accessibilityLabel("Model to view ID")
                }
            }
            HStack {
                Text(displayedModelID.isEmpty ? "Install a model first" : displayedModelID)
                    .font(.system(.callout, design: .monospaced)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Copy") { copy(displayedModelID, label: "Model ID") }
                    .disabled(displayedModelID.isEmpty).accessibilityLabel("Copy Model ID")
            }
            Text(displayedModelID.isEmpty ? "Install a model in Manage Models to get its connection ID."
                 : !modelID.isEmpty && inspectedLibraryID == modelID
                 ? "This is the model currently served to your apps."
                 : "Preview only. Use Run in Stark to serve this model before using it.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var advancedSettings: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Saved port").foregroundStyle(.secondary)
                TextField("8000", text: $portText).frame(width: 70)
                    .accessibilityLabel("Local API listening port").disabled(engine.apiCredentialBusy)
                Button("Apply Port") { engine.configureAPIPort(portText) }.disabled(engine.apiCredentialBusy)
                Button("Retry API") { engine.retryAPI() }.disabled(engine.apiCredentialBusy)
                Spacer()
            }
            Text("Stark reuses this port. If it is occupied, close the conflicting app or choose another port. Reconnect apps after changing it.")
                .foregroundStyle(.secondary)
            HStack {
                Button("Copy All as JSON") {
                    if let json = connectionInfo.json { copy(json, label: "connection JSON (includes API key)", sensitive: true) }
                }.disabled(!canConnect || displayedModelID.isEmpty)
                Button("Copy curl Example") { copy(connectionInfo.curl, label: "curl example (prompts for API key)") }
                    .disabled(!canConnect || modelID.isEmpty)
            }
            Text("JSON includes your API key and the inspected model’s settings. The curl example uses the running chat model and prompts for the key.")
                .foregroundStyle(.secondary)
            Button("Regenerate API Key…") { confirmRegeneration = true }
                .disabled(engine.apiCredentialBusy)
                .confirmationDialog("Replace Stark's API key?", isPresented: $confirmRegeneration, titleVisibility: .visible) {
                    Button("Regenerate API Key", role: .destructive) { revealKey = false; engine.regenerateAPIKey() }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("Apps using a copied API key will need the replacement. Managed OpenWork and OpenCode connections refresh automatically. A Keychain storage failure keeps the existing key working.")
                }
            Divider()
            Text("API capabilities").font(.headline)
            if !modelID.isEmpty {
                Text(engine.contextCapacityKnown
                     ? "Context: \(engine.apiContextTokens) tokens · Reply limit: \(engine.apiMaxNewTokens) tokens"
                     : "Context maximum: not declared · Reply limit: \(engine.apiMaxNewTokens) tokens").foregroundStyle(.secondary)
            }
            Text("Supports Chat Completions, live streaming, temperature, top-p, seed and stop sequences. Up to 8 requests can wait in order. Cancelled requests keep the model loaded. The Responses API is unavailable. Model limits and capabilities are available through the API.")
                .foregroundStyle(.secondary)
            Text(engine.supportsTools && !modelID.isEmpty
                 ? "The running model supports function tool requests. Your client executes tools and controls approvals."
                 : "Tool use is unavailable without a running chat model that supports it.").foregroundStyle(.secondary)
            Text(engine.supportsImages && !modelID.isEmpty
                 ? "The running model accepts one PNG or JPEG up to 4 MiB through inline image data URLs."
                 : "Image input is unavailable without a running chat model and app build that support it.").foregroundStyle(.secondary)
            Text("Containers and other devices cannot reach this address. The API key stays in macOS Keychain across restarts and upgrades. Copying or showing it never changes it.")
                .foregroundStyle(.secondary)
        }.font(.caption).fixedSize(horizontal: false, vertical: true)
    }

    private func field(_ title: String, value: String, placeholder: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            HStack {
                Text(value.isEmpty ? placeholder : value)
                    .font(.system(.callout, design: .monospaced)).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Copy") { copy(value, label: title) }.disabled(value.isEmpty).accessibilityLabel("Copy \(title)")
            }
        }
    }

    private func copy(_ value: String, label: String, sensitive: Bool = false) {
        copied = ConnectionClipboard.write(value, sensitive: sensitive) ? label : ""
    }
}

private struct PiConnectionView: View {
    @ObservedObject var connection: PiConnectionController
    let baseURL: String
    let modelID: String
    let key: String
    let toolsAvailable: Bool
    let setupIsCurrent: (String, String, String) -> Bool

    private var available: Bool { toolsAvailable && !baseURL.isEmpty && !key.isEmpty && !modelID.isEmpty }
    private var current: Bool { connection.matches(baseURL: baseURL, modelID: modelID) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Image(systemName: "terminal").font(.title3).frame(width: 32, height: 32).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Pi").font(.headline)
                    Text("Opens in \(connection.terminal.name)").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if connection.busy { ProgressView().controlSize(.small).accessibilityLabel("Setting up Pi") }
                Button(current ? "Open Pi" : "Set Up and Open Pi") {
                    let service = APICredentialStore.applicationService
                    let modelIsCurrent = { setupIsCurrent(baseURL, modelID, key) }
                    if current {
                        connection.open(baseURL: baseURL, modelID: modelID, key: key, keychainService: service,
                                        canOpen: modelIsCurrent)
                    } else {
                        connection.setupAndOpen(baseURL: baseURL, modelID: modelID, key: key, keychainService: service,
                                                canOpen: modelIsCurrent)
                    }
                }
                    .buttonStyle(.borderedProminent)
                    .disabled(connection.busy || !connection.installed || !available)
            }
            Text(connection.message).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if !connection.installed && !connection.busy {
                HStack(spacing: 12) {
                    Link("Get Pi 1.5.2", destination: URL(string: "https://github.com/earendil-works/pi/releases/tag/v1.5.2")!)
                    Button("Check Again") { connection.refresh(force: true) }
                }.font(.caption)
            } else if !current {
                Text("Setup makes Stark the default when you start Pi from Terminal. Pi can edit files and run commands.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            DisclosureGroup("Pi options") {
                VStack(alignment: .leading, spacing: 10) {
                    if connection.installed {
                        HStack(spacing: 12) {
                            Button("Check Installation") { connection.refresh(force: true) }.disabled(connection.busy)
                            Button("Update Setup") {
                                connection.setup(baseURL: baseURL, modelID: modelID, key: key,
                                                 keychainService: APICredentialStore.applicationService)
                            }.disabled(connection.busy || !available)
                        }
                    }
                    Picker("Open in", selection: Binding(
                        get: { connection.terminal },
                        set: { connection.chooseTerminal($0) }
                    )) {
                        ForEach(connection.availableTerminals) { terminal in
                            Text(terminal.name).tag(terminal)
                        }
                    }.pickerStyle(.menu).fixedSize()
                    Text("Working folder: \(connection.workingFolderLabel)")
                    HStack(spacing: 12) {
                        Button("Change Working Folder…") { connection.chooseWorkingFolder(in: NSApp.keyWindow) }
                            .disabled(connection.busy)
                        if connection.workingFolder != nil {
                            Button("Use Stark Workspace", action: connection.useDefaultWorkspace).disabled(connection.busy)
                        }
                    }
                    Text("Stark opens Pi in a private working folder by default. Sessions opened here are not saved.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                .padding(.top, 8)
            }.font(.caption)
        }
        .padding(16)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        .onAppear { connection.refresh() }
    }
}

enum QuickReconnectClient: String, Identifiable {
    case openWork = "OpenWork", openCode = "OpenCode", openWorker = "OpenWorker", pi = "Pi"
    var id: String { rawValue }
    func canReconnect(apiAvailable: Bool, piReady: Bool, busy: Bool, awaitingApproval: Bool) -> Bool {
        guard apiAvailable, !busy else { return false }
        if self == .pi && !piReady { return false }
        if self == .openCode && awaitingApproval { return false }
        return true
    }
}

struct QuickReconnectDetailsView: View {
    let pendingApproval: Bool
    let actionBusy: Bool
    let detail: String
    let allow: () -> Void
    let deny: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            if pendingApproval {
                Text("Allow OpenCode to use Stark? Approve it if you just opened or restarted OpenCode.")
                    .font(.caption).fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 8) {
                    Button("Allow", action: allow).accessibilityLabel("Allow OpenCode’s verified new engine")
                    Button("Deny", action: deny).accessibilityLabel("Deny OpenCode’s verified new engine")
                }
                .disabled(actionBusy)
            }
            if !detail.isEmpty {
                Text(detail).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true).accessibilityElement(children: .combine)
            }
        }
    }
}

struct QuickReconnectView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject private var openWork: OpenWorkConnectionController
    @ObservedObject private var openCode: OpenCodeConnectionController
    @ObservedObject private var openWorker: OpenWorkerConnectionController
    @ObservedObject private var pi: PiConnectionController
    let connectTitle: String
    let connectDisabled: Bool
    let changed: () -> Void
    let connectToApps: () -> Void
    @State private var lastActionClient: QuickReconnectClient?

    init(engine: EngineController, connectTitle: String = "Connect to...", connectDisabled: Bool = false,
         changed: @escaping () -> Void = {}, connectToApps: @escaping () -> Void) {
        self.engine = engine
        self.connectTitle = connectTitle
        self.connectDisabled = connectDisabled
        self.changed = changed
        self.connectToApps = connectToApps
        _openWork = ObservedObject(wrappedValue: engine.desktopConnections.openWork)
        _openCode = ObservedObject(wrappedValue: engine.desktopConnections.openCode)
        _openWorker = ObservedObject(wrappedValue: engine.openWorkerConnection)
        _pi = ObservedObject(wrappedValue: engine.piConnection)
    }
    private var configured: [QuickReconnectClient] {
        var clients: [QuickReconnectClient] = []
        if openWork.approved { clients.append(.openWork) }
        if openCode.approved { clients.append(.openCode) }
        if openWorker.approved { clients.append(.openWorker) }
        if pi.hasSavedProfile { clients.append(.pi) }
        return clients
    }
    private var runningModelID: String { engine.runningAppModelID }
    private var lastActionDetail: String {
        guard let client = lastActionClient, configured.contains(client) else {
            return pi.hasSavedProfile && pi.profile == nil ? pi.message : ""
        }
        switch client {
        case .openCode: return openCode.message
        case .openWork: return openWork.message
        case .openWorker: return openWorker.message
        case .pi: return pi.message
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Button(connectTitle, action: connectToApps).disabled(connectDisabled)
                if configured.count > 1 {
                    Menu("Reconnect") {
                        ForEach(configured) { client in
                            Button(client.rawValue) { reconnect(client) }
                                .disabled(!canReconnect(client))
                                .help(reconnectHelp(client))
                        }
                    }
                    .disabled(!configured.contains(where: canReconnect))
                    .accessibilityLabel("Reconnect a connected app")
                } else {
                    let client = configured.first
                    Button(client.map { "Reconnect \($0.rawValue)" } ?? "Reconnect") {
                        if let client { reconnect(client) }
                    }
                        .disabled(client.map(canReconnect) != true)
                        .accessibilityLabel(client.map { "Reconnect \($0.rawValue)" } ?? "Reconnect")
                        .help(client.map(reconnectHelp) ?? "Connect an app in Connections first.")
                }
            }
            QuickReconnectDetailsView(
                pendingApproval: openCode.pendingEngine != nil,
                actionBusy: openCode.busy,
                detail: lastActionDetail,
                allow: { lastActionClient = .openCode; openCode.allow() },
                deny: { lastActionClient = .openCode; openCode.deny() }
            )
        }
        .onAppear { if pi.hasSavedProfile { pi.refresh() } }
        .onChange(of: lastActionDetail) { changed() }
        .onChange(of: openCode.pendingEngine != nil) { changed() }
    }

    private func reconnectHelp(_ client: QuickReconnectClient) -> String {
        if client == .openCode, let model = engine.openCodeReconnectModel {
            return "Reconnect OpenCode and start \(model.displayName)"
        }
        return "Reconnect \(client.rawValue)"
    }

    private func reconnect(_ client: QuickReconnectClient) {
        lastActionClient = client
        switch client {
        case .openWork: openWork.connect()
        case .openCode: engine.connectOpenCode()
        case .openWorker: openWorker.connect(modelID: engine.supportsTools ? runningModelID : "")
        case .pi: pi.setup(baseURL: engine.apiBaseURL, modelID: runningModelID, key: engine.apiKey,
                             keychainService: APICredentialStore.applicationService)
        }
    }

    private func isBusy(_ client: QuickReconnectClient) -> Bool {
        switch client {
        case .openWork: openWork.busy || openWork.opening || openWork.beginnerPreparing
        case .openCode: openCode.busy || openCode.opening
        case .openWorker: openWorker.busy
        case .pi: pi.busy
        }
    }

    private func canReconnect(_ client: QuickReconnectClient) -> Bool {
        if client == .openWorker && (runningModelID.isEmpty || !engine.supportsTools) { return false }
        let piReady = pi.installed && !engine.apiKey.isEmpty && !runningModelID.isEmpty && engine.supportsTools
        return client.canReconnect(apiAvailable: !engine.apiBaseURL.isEmpty, piReady: piReady,
                                   busy: isBusy(client), awaitingApproval: openCode.pendingEngine != nil)
    }
}

private struct ManagedAppConnectionRow: View {
    let name: String
    let symbol: String
    let approved: Bool
    let busy: Bool
    let disconnectPending: Bool
    var needsApproval = false
    let message: String
    let detail: String
    let canOpen: Bool
    var canConnect = true
    var openTitle: String? = nil
    var download: URL? = nil
    let open: () -> Void
    let connect: () -> Void
    let disconnect: () -> Void
    @State private var expanded = false

    private var status: String {
        if disconnectPending { return "Disconnect incomplete" }
        if busy { return "Working…" }
        if needsApproval { return "Needs your approval" }
        return approved ? "Access allowed" : "Not connected"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Image(systemName: symbol).font(.title3).frame(width: 32, height: 32).accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text(name).font(.headline)
                    Text(status).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if busy { ProgressView().controlSize(.small).accessibilityLabel("Updating \(name) connection") }
                if disconnectPending {
                    Button("Retry Disconnect", action: disconnect).disabled(busy).accessibilityLabel("Retry disconnecting \(name)")
                } else if approved {
                    Button(openTitle ?? "Open \(name)", action: open)
                        .buttonStyle(.borderedProminent)
                        .disabled(busy || !canOpen || needsApproval)
                        .accessibilityLabel(openTitle ?? "Open \(name) with the running Stark model")
                    Button("Reconnect", action: connect).disabled(busy || needsApproval)
                        .accessibilityLabel("Reconnect \(name)")
                    Button("Manage", systemImage: expanded ? "chevron.up" : "chevron.down") { expanded.toggle() }
                        .disabled(busy).accessibilityLabel("Manage \(name) connection").accessibilityValue(expanded ? "Expanded" : "Collapsed")
                } else {
                    Button("Connect", action: connect).buttonStyle(.borderedProminent)
                        .disabled(busy || !canConnect).accessibilityLabel("Connect to \(name)")
                }
            }
            if !message.isEmpty {
                Text(message).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if let download { Link("Get \(name)", destination: download).font(.caption) }
            if approved && expanded && !disconnectPending {
                Text(detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Button("Disconnect", role: .destructive, action: disconnect).disabled(busy).accessibilityLabel("Disconnect \(name)")
            }
        }.padding(16).onChange(of: approved) { _, allowed in expanded = allowed }
    }
}

private struct OpenWorkerConnectionView: View {
    @ObservedObject var connection: OpenWorkerConnectionController
    let modelID: String
    let canConnect: Bool

    private var statusMessage: String {
        if connection.ready, !modelID.isEmpty, modelID != connection.configuredModel {
            return "Quit OpenWorker and choose Reconnect to use " + modelID + "."
        }
        return connection.message.isEmpty
            ? "Use OpenWorker with a separate Stark profile and a dedicated access key."
            : connection.message
    }

    var body: some View {
        let switchingProfile = connection.profileSwitchApp != nil
        VStack(alignment: .leading, spacing: 0) {
            ManagedAppConnectionRow(
                name: "OpenWorker", symbol: "macwindow", approved: connection.approved,
                busy: connection.busy, disconnectPending: connection.disconnectPending,
                message: statusMessage,
                detail: "Disconnect revokes this profile’s access and keeps its conversations.",
                canOpen: connection.ready && !modelID.isEmpty && modelID == connection.configuredModel,
                canConnect: canConnect && !modelID.isEmpty,
                openTitle: switchingProfile ? "Quit and Open with Stark" : nil,
                download: !connection.approved && !connection.disconnectPending ? OpenWorkerConnectionController.download : nil,
                open: {
                    if switchingProfile { connection.switchProfile(modelID: modelID) }
                    else { connection.open(modelID: modelID) }
                },
                connect: { connection.connect(modelID: modelID, openWhenReady: !connection.approved) },
                disconnect: connection.disconnect)
        }
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct OpenWorkConnectionView: View {
    @ObservedObject var connection: OpenWorkConnectionController
    let modelID: String
    let contextTokens: Int
    let canOpen: Bool
    let canConnect: Bool
    let connectAndOpen: () -> Void

    var body: some View {
        ManagedAppConnectionRow(
            name: "OpenWork", symbol: "macwindow", approved: connection.approved,
            busy: connection.busy || connection.opening || connection.beginnerPreparing,
            disconnectPending: connection.disconnectPending,
            message: connection.message == "OpenWork is not connected." ? "" : connection.message,
            detail: "Open OpenWork creates a task in its current workspace and selects the running Stark model.",
            canOpen: canOpen, canConnect: canConnect,
            openTitle: connection.needsReopenForStark ? "Reopen with Stark" : nil,
            download: connection.needsInstallation ? URL(string: "https://openworklabs.com/download") : nil,
            open: {
                if connection.needsReopenForStark { connection.reopenWithStark() }
                else { connection.open(modelID: modelID, contextTokens: contextTokens) }
            },
            connect: { if connection.approved { connection.connect() } else { connectAndOpen() } },
            disconnect: connection.disconnect
        )
    }
}

private struct OpenCodeConnectionView: View {
    @ObservedObject var connection: OpenCodeConnectionController
    let modelID: String
    let contextTokens: Int
    let canOpen: Bool
    let canConnect: Bool
    let connect: () -> Void
    let connectAndOpen: () -> Void

    var body: some View {
        ManagedAppConnectionRow(
            name: "OpenCode Desktop", symbol: "terminal", approved: connection.approved,
            busy: connection.busy || connection.opening, disconnectPending: connection.disconnectPending,
            needsApproval: connection.pendingEngine != nil,
            message: connection.message == "OpenCode is not connected." ? "" : connection.message,
            detail: "Open OpenCode Desktop selects the running Stark model for its active session and makes it the default for new sessions. Stark asks once for each new Desktop background engine.",
            canOpen: canOpen, canConnect: canConnect,
            download: connection.needsInstallation ? URL(string: "https://opencode.ai/download") : nil,
            open: { connection.open(modelID: modelID, contextTokens: contextTokens) },
            connect: { if connection.approved { connect() } else { connectAndOpen() } },
            disconnect: connection.disconnect
        )
    }
}

private struct OpenCodeEngineApprovalView: View {
    @ObservedObject var connection: OpenCodeConnectionController

    var body: some View {
        if let engine = connection.pendingEngine {
            VStack(alignment: .leading, spacing: 8) {
                Label("Allow OpenCode to use Stark?", systemImage: "exclamationmark.shield").font(.headline)
                Text("OpenCode started a new background service at \(Date(timeIntervalSince1970: TimeInterval(engine.seconds)).formatted(date: .abbreviated, time: .shortened)). Approve it if you opened or restarted OpenCode.")
                    .font(.caption).fixedSize(horizontal: false, vertical: true)
                HStack {
                    Spacer()
                    Button("Deny") { connection.deny() }.disabled(connection.busy)
                    Button("Allow") { connection.allow() }.buttonStyle(.borderedProminent).disabled(connection.busy)
                }
            }.padding(14).background(.orange.opacity(0.1), in: RoundedRectangle(cornerRadius: 10))
        }
    }
}

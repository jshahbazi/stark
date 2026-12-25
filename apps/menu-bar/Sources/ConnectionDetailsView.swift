import AppKit
import SwiftUI

struct ConnectionDetailsView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject private var openWork: OpenWorkConnectionController
    @ObservedObject private var openCode: OpenCodeConnectionController
    @ObservedObject private var openWorker: OpenWorkerConnectionController
    @ObservedObject private var pi: PiConnectionController
    let manage: () -> Void
    let close: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var section = Section.apps
    @State private var revealKey = false
    @State private var copyStatus = ""
    @State private var inspectedModelID = ""
    @State private var portText = ""
    @State private var confirmRegeneration = false
    @State private var hasMoreBelow = false
    @State private var mode = StarkInterfaceMode.beginner
    @State private var expandedApp: String?
    @State private var selectedAdvancedApp: AdvancedApp?

    private enum Section: String, CaseIterable {
        case apps = "Apps"
        case other = "Connect your own app"
    }

    init(engine: EngineController, manage: @escaping () -> Void, close: @escaping () -> Void,
         initialMode: StarkInterfaceMode = .beginner) {
        self.engine = engine
        self.manage = manage
        self.close = close
        _openWork = ObservedObject(wrappedValue: engine.desktopConnections.openWork)
        _openCode = ObservedObject(wrappedValue: engine.desktopConnections.openCode)
        _openWorker = ObservedObject(wrappedValue: engine.openWorkerConnection)
        _pi = ObservedObject(wrappedValue: engine.piConnection)
        _mode = State(initialValue: initialMode)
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
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 10) {
                    Text("Connections").font(.system(size: 16, weight: .bold)).foregroundStyle(StarkTheme.ink)
                    StarkSegmented(options: [(StarkInterfaceMode.beginner, "Beginner"),
                                             (StarkInterfaceMode.advanced, "Advanced")], selection: $mode)
                    Spacer(minLength: 0)
                }
                Text(mode == .beginner
                     ? "Stark runs the model on your Mac. Connect the app you use to chat or code with it."
                     : "Stark serves the model. Your harness owns tools, approvals and history.")
                    .font(.system(size: 12)).foregroundStyle(StarkTheme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.horizontal, 16).padding(.top, 30).padding(.bottom, 9)
            Rectangle().fill(StarkTheme.hairline).frame(height: 1)
            if mode == .beginner {
                ScrollView {
                    beginnerContent.padding(.horizontal, 16).padding(.vertical, 12)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .onScrollGeometryChange(for: Bool.self) { geometry in
                    geometry.visibleRect.maxY + 1 < geometry.contentSize.height
                } action: { _, hasMore in
                    hasMoreBelow = hasMore
                }
            } else {
                advancedContent
                if inspectedApp == .custom {
                    Rectangle().fill(StarkTheme.hairline).frame(height: 1)
                    apiKeyField.padding(.horizontal, 16).padding(.vertical, 10)
                }
            }
            Rectangle().fill(StarkTheme.hairline).frame(height: 1)
            HStack {
                Label("Only on this Mac · Keep Stark open", systemImage: "laptopcomputer")
                    .font(.caption).foregroundStyle(StarkTheme.muted)
                Spacer()
                if !copyStatus.isEmpty {
                    Text(copyStatus).font(.caption.weight(.medium)).foregroundStyle(StarkTheme.ink)
                        .task(id: copyStatus) {
                            try? await Task.sleep(for: .seconds(4))
                            if !Task.isCancelled { copyStatus = "" }
                        }
                    Spacer()
                } else if hasMoreBelow {
                    Label("Scroll for more", systemImage: "chevron.down")
                        .font(.caption.weight(.medium)).foregroundStyle(StarkTheme.muted)
                    Spacer()
                }
                Button("Done", action: close).buttonStyle(StarkButtonStyle()).keyboardShortcut(.cancelAction)
            }.padding(.horizontal, 16).padding(.vertical, 12)
        }
        .frame(width: 720, height: 580)
        .background(StarkTheme.bg)
        .onAppear { portText = String(engine.apiPort) }
        .onChange(of: engine.apiPort) { _, port in portText = String(port) }
        .onChange(of: engine.apiKey) { _, _ in revealKey = false; copyStatus = "" }
        .onChange(of: engine.loadedID) { _, _ in inspectedModelID = "" }
        .onChange(of: section) { _, _ in revealKey = false; copyStatus = "" }
        .onChange(of: mode) { _, value in
            if value == .beginner { expandedApp = nil }
            hasMoreBelow = false
            revealKey = false; copyStatus = ""
        }
        .onDisappear { revealKey = false }
    }

    private var advancedContent: some View {
        HStack(spacing: 0) {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 6) {
                    modelSummary
                    if engine.apiMessage != "Local API is available on this Mac." { apiStatus }
                    ForEach(AdvancedApp.allCases) { app in advancedRow(app) }
                }
                .padding(12)
            }
            .frame(maxWidth: .infinity)
            Rectangle().fill(StarkTheme.hairline).frame(width: 1)
            ScrollView {
                advancedInspector.padding(16)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: 300)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private enum AdvancedApp: String, CaseIterable, Identifiable {
        case openWork, openCode, openWorker, pi, custom

        var id: String { rawValue }
        var name: String {
            switch self {
            case .openWork: return "OpenWork"
            case .openCode: return "OpenCode Desktop"
            case .openWorker: return "OpenWorker"
            case .pi: return "Pi"
            case .custom: return "Custom app"
            }
        }
        var kind: String {
            switch self {
            case .openWork: return "General work harness"
            case .openCode: return "Coding harness"
            case .openWorker: return "Work harness"
            case .pi: return "Terminal agent"
            case .custom: return "OpenAI-compatible"
            }
        }
        var initials: String {
            switch self {
            case .openWork, .openWorker: return "OW"
            case .openCode: return "OC"
            case .pi: return "Pi"
            case .custom: return "API"
            }
        }
        var detail: String {
            switch self {
            case .openWork: return "Use Stark models inside OpenWork tasks and agents."
            case .openCode: return "Select Stark as the provider in your coding session."
            case .openWorker: return "Use Stark in OpenWorker with its own profile and access key."
            case .pi: return "Launch a guarded Pi session in Terminal or iTerm2."
            case .custom: return "Copy the base URL, key and model into any compatible client."
            }
        }
        var section: Section { self == .custom ? .other : .apps }
    }

    private var inspectedApp: AdvancedApp {
        selectedAdvancedApp ?? (section == .other ? .custom : .openWork)
    }

    private func advancedStatus(_ app: AdvancedApp) -> (text: String, tone: StarkBadge.Tone) {
        switch app {
        case .openWork: return openWork.approved ? ("Connected", .running) : ("Not set up", .neutral)
        case .openCode:
            if openCode.approved { return ("Connected", .running) }
            return openCode.pendingEngine != nil ? ("Needs approval", .gold) : ("Not set up", .neutral)
        case .openWorker: return openWorker.approved ? ("Connected", .running) : ("Not set up", .neutral)
        case .pi: return pi.hasSavedProfile ? ("Connected", .running) : ("Not set up", .neutral)
        case .custom: return canConnect ? ("API ready", .gold) : ("Not available", .neutral)
        }
    }

    private func advancedRow(_ app: AdvancedApp) -> some View {
        let status = advancedStatus(app)
        let selected = inspectedApp == app
        return Button {
            selectedAdvancedApp = app
            section = app.section
        } label: {
            HStack(spacing: 10) {
                beginnerLogo(app.initials)
                VStack(alignment: .leading, spacing: 1) {
                    Text(app.name).font(.system(size: 12.6, weight: .semibold)).foregroundStyle(StarkTheme.ink)
                    Text(app.kind).font(.system(size: 10.5)).foregroundStyle(StarkTheme.muted)
                }
                Spacer(minLength: 0)
                StarkBadge(text: status.text, tone: status.tone)
            }
            .padding(.horizontal, 11).padding(.vertical, 9)
            .background(selected ? StarkTheme.accentSoft : StarkTheme.surface, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10)
                .strokeBorder(selected ? StarkTheme.accentStrong : StarkTheme.hairline, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(app.name + ", " + status.text)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }

    @ViewBuilder private var advancedInspector: some View {
        let app = inspectedApp
        let status = advancedStatus(app)
        VStack(alignment: .leading, spacing: 8) {
            StarkEyebrow(text: "Connection")
            Text(app.name).font(.system(size: 16, weight: .bold)).foregroundStyle(StarkTheme.ink)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 5) {
                StarkBadge(text: status.text, tone: status.tone)
                StarkBadge(text: app.kind)
            }
            Text(app.detail).font(.system(size: 11.8)).foregroundStyle(StarkTheme.muted)
                .fixedSize(horizontal: false, vertical: true)
            Group {
                switch app {
                case .openWork:
                    OpenWorkConnectionView(connection: engine.desktopConnections.openWork,
                                           modelID: connectionInfo.runningModelID,
                                           contextTokens: engine.apiContextTokens,
                                           canOpen: canOpenManagedApp, canConnect: canConnect && canOpenManagedApp,
                                           connectAndOpen: {
                                               engine.desktopConnections.openWork.connectAndOpen(model: appModelForConnection())
                                           })
                case .openCode:
                    VStack(alignment: .leading, spacing: 10) {
                        OpenCodeEngineApprovalView(connection: engine.desktopConnections.openCode)
                        OpenCodeConnectionView(connection: engine.desktopConnections.openCode,
                                               modelID: connectionInfo.runningModelID,
                                               contextTokens: engine.apiContextTokens,
                                               canOpen: canOpenManagedApp,
                                               canConnect: canConnect && canOpenManagedApp,
                                               connect: engine.connectOpenCode,
                                               connectAndOpen: {
                                                   engine.desktopConnections.openCode.connectAndOpen(model: appModelForConnection())
                                               })
                    }
                case .openWorker:
                    OpenWorkerConnectionView(connection: engine.openWorkerConnection,
                                             modelID: engine.supportsTools ? connectionInfo.runningModelID : "",
                                             canConnect: canConnect)
                case .pi:
                    PiConnectionView(connection: engine.piConnection, baseURL: engine.apiBaseURL,
                                     modelID: connectionInfo.runningModelID, key: engine.apiKey,
                                     toolsAvailable: engine.supportsTools && !modelID.isEmpty,
                                     setupIsCurrent: { [weak engine] baseURL, modelID, key in
                                         guard let engine else { return false }
                                         return engine.supportsTools && engine.runningAppModelID == modelID
                                             && engine.apiBaseURL == baseURL && engine.apiKey == key
                                     })
                case .custom:
                    manualSettings
                }
            }
            .padding(.top, 4)
            advancedAccess
            advancedTroubleshooting.padding(.top, 6)
        }
    }

    private var advancedAccess: some View {
        HStack(alignment: .top, spacing: 9) {
            Image(systemName: "lock").foregroundStyle(StarkTheme.accentStrong)
            Text("Only apps on this Mac can connect. Requests from browser origins are rejected.")
                .font(.system(size: 11.8)).foregroundStyle(StarkTheme.ink)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StarkTheme.accentSoft, in: RoundedRectangle(cornerRadius: 10))
        .padding(.top, 4)
    }

    private var beginnerContent: some View {
        VStack(alignment: .leading, spacing: 8) {
            (Text("Not sure what this is? ").fontWeight(.semibold).foregroundStyle(StarkTheme.ink)
             + Text("Stark runs the model on your Mac. An app you already use connects to it here. Pick an app, open it, and start typing there.")
                .foregroundStyle(StarkTheme.muted))
                .font(.system(size: 11.5))
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 2).padding(.bottom, 4)
            StarkEyebrow(text: "Start here").padding(.horizontal, 2)
            beginnerRecommendation
            StarkEyebrow(text: "Other apps you can use").padding(.horizontal, 2).padding(.top, 8)
            ForEach(BeginnerApp.allCases) { app in beginnerAppRow(app) }
        }
    }

    private var beginnerRecommendation: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Recommended for most people")
                .font(.system(size: 9.5, weight: .semibold, design: .monospaced)).tracking(0.8)
                .foregroundStyle(StarkTheme.accentStrong)
            HStack(spacing: 10) {
                beginnerLogo("OW", strong: true)
                VStack(alignment: .leading, spacing: 1) {
                    Text("OpenWork").font(.system(size: 12.6, weight: .semibold)).foregroundStyle(StarkTheme.ink)
                    Text("General work app").font(.system(size: 10.5)).foregroundStyle(StarkTheme.muted)
                }
                Spacer(minLength: 0)
                StarkBadge(text: openWork.approved ? "Ready" : "Not connected",
                           tone: openWork.approved ? .running : .neutral)
            }
            Text("A workspace for your local model. It works with Stark out of the box, so there is nothing to copy or configure.")
                .font(.system(size: 11)).foregroundStyle(StarkTheme.muted)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 7) {
                if openWork.approved {
                    Button("Open OpenWork") {
                        openWork.open(modelID: connectionInfo.runningModelID, contextTokens: engine.apiContextTokens)
                    }
                    .buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                    .disabled(!canOpenManagedApp || openWork.busy)
                } else {
                    Button("Set up OpenWork") { openWork.connectAndOpen(model: appModelForConnection()) }
                        .buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                        .disabled(!(canConnect && canOpenManagedApp) || openWork.busy)
                }
                Button(expandedApp == "openwork" ? "Hide details" : "See details") {
                    expandedApp = expandedApp == "openwork" ? nil : "openwork"
                }
                .buttonStyle(StarkButtonStyle(small: true))
            }
            if expandedApp == "openwork" {
                VStack(alignment: .leading, spacing: 0) {
                    Text("OpenWork gives your local model a workspace and tools. Stark connects to it for you, so there is no address or key to copy.")
                        .font(.system(size: 11.8)).foregroundStyle(StarkTheme.muted)
                        .fixedSize(horizontal: false, vertical: true).padding(.bottom, 10)
                    beginnerSteps(openWork.approved
                        ? ["Open OpenWork.", "Stark is already connected.", "Start a task there."]
                        : ["Click Set up OpenWork.", "Follow the short steps in the app.", "Start a task there."])
                    beginnerAccess.padding(.top, 12)
                }.padding(.top, 10)
            }
        }
        .padding(12)
        .background(StarkTheme.accentSoft, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(StarkTheme.accentStrong, lineWidth: 1))
    }

    private enum BeginnerApp: String, CaseIterable, Identifiable {
        case openCode, openWorker, pi, custom

        var id: String { rawValue }
        var name: String {
            switch self {
            case .openCode: return "OpenCode Desktop"
            case .openWorker: return "OpenWorker"
            case .pi: return "Pi"
            case .custom: return "Another app"
            }
        }
        var kind: String {
            switch self {
            case .openCode: return "Coding app"
            case .openWorker: return "Work app"
            case .pi: return "Terminal app"
            case .custom: return "Any compatible app"
            }
        }
        var initials: String {
            switch self {
            case .openCode: return "OC"
            case .openWorker: return "OW"
            case .pi: return "Pi"
            case .custom: return "API"
            }
        }
        var detail: String {
            switch self {
            case .openCode: return "A coding app for projects and code. Stark adds its models to OpenCode."
            case .openWorker: return "A work app that uses its own Stark profile and access key."
            case .pi: return "A terminal app for chatting with your model and working with files."
            case .custom: return "Any app that can use an OpenAI-compatible provider. You paste Stark’s address and key into it."
            }
        }
        func steps(connected: Bool) -> [String] {
            switch self {
            case .pi:
                return connected
                    ? ["Click Open Pi.", "Start a session in your terminal.", "Stark is already the default provider."]
                    : ["Click Set up and open Pi.", "Choose your terminal if you want a different one.", "Start a session in Pi."]
            case .custom:
                return ["Choose an OpenAI-compatible provider in your app.", "Copy and paste each setting separately. Use Copy key for the API key.", "Choose the model and start chatting there."]
            default:
                return connected
                    ? ["Open the app.", "Stark is already listed as a provider.", "Start a chat or task there."]
                    : ["Click Connect.", "Follow the short steps in the app.", "Start a chat or task there."]
            }
        }
    }

    private func beginnerStatus(_ app: BeginnerApp) -> (text: String, ready: Bool) {
        switch app {
        case .openCode: return openCode.approved ? ("Ready", true) : ("Not connected", false)
        case .openWorker: return openWorker.approved ? ("Ready", true) : ("Not connected", false)
        case .pi: return pi.hasSavedProfile ? ("Ready", true) : ("Not connected", false)
        case .custom: return canConnect ? ("Ready", true) : ("Not available", false)
        }
    }

    private func beginnerAppRow(_ app: BeginnerApp) -> some View {
        let status = beginnerStatus(app)
        let expanded = expandedApp == app.id
        return VStack(alignment: .leading, spacing: 6) {
            Button {
                expandedApp = expanded ? nil : app.id
            } label: {
                HStack(spacing: 10) {
                    beginnerLogo(app.initials)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(app.name).font(.system(size: 12.6, weight: .semibold)).foregroundStyle(StarkTheme.ink)
                        Text(app.kind).font(.system(size: 10.5)).foregroundStyle(StarkTheme.muted)
                    }
                    Spacer(minLength: 0)
                    StarkBadge(text: status.text, tone: status.ready ? .running : .neutral)
                    Image(systemName: expanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 9, weight: .semibold)).foregroundStyle(StarkTheme.muted)
                }
                .padding(.horizontal, 11).padding(.vertical, 10)
                .background(StarkTheme.surface, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(expanded ? StarkTheme.accentStrong : StarkTheme.hairline, lineWidth: 1))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(app.name + ", " + status.text)
            .accessibilityValue(expanded ? "Expanded" : "Collapsed")
            if expanded {
                beginnerAppDetail(app).starkCard(padding: 12, radius: 10)
            }
        }
    }

    private func beginnerAppDetail(_ app: BeginnerApp) -> some View {
        let status = beginnerStatus(app)
        return VStack(alignment: .leading, spacing: 0) {
            Text(app.detail).font(.system(size: 11.8)).foregroundStyle(StarkTheme.muted)
                .fixedSize(horizontal: false, vertical: true).padding(.bottom, 10)
            beginnerSteps(app.steps(connected: status.ready))
            if app == .custom { beginnerEndpoint.padding(.top, 12) }
            beginnerActions(app).padding(.top, 10)
            beginnerAccess.padding(.top, 12)
        }
    }

    @ViewBuilder private func beginnerActions(_ app: BeginnerApp) -> some View {
        HStack(spacing: 7) {
            switch app {
            case .openCode:
                if openCode.approved {
                    Button("Open OpenCode") {
                        openCode.open(modelID: connectionInfo.runningModelID, contextTokens: engine.apiContextTokens)
                    }.buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                        .disabled(!canOpenManagedApp || openCode.busy)
                    Button("Reconnect") { engine.connectOpenCode() }
                        .buttonStyle(StarkButtonStyle(small: true)).disabled(openCode.busy)
                } else {
                    Button("Connect OpenCode") {
                        openCode.connectAndOpen(model: appModelForConnection())
                    }.buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                        .disabled(!(canConnect && canOpenManagedApp) || openCode.busy)
                }
            case .openWorker:
                let model = engine.supportsTools ? connectionInfo.runningModelID : ""
                if openWorker.approved {
                    Button("Open OpenWorker") { openWorker.open(modelID: model) }
                        .buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                        .disabled(openWorker.busy || model.isEmpty)
                } else {
                    Button("Connect OpenWorker") { openWorker.connect(modelID: model, openWhenReady: true) }
                        .buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                        .disabled(openWorker.busy || model.isEmpty || !canConnect)
                }
            case .pi:
                let service = APICredentialStore.applicationService
                let base = engine.apiBaseURL
                let model = connectionInfo.runningModelID
                let key = engine.apiKey
                let available = engine.supportsTools && !base.isEmpty && !model.isEmpty && !key.isEmpty
                let current = pi.matches(baseURL: base, modelID: model)
                Button(current ? "Open Pi" : "Set up and open Pi") {
                    let canUse = { engine.supportsTools && engine.runningAppModelID == model
                        && engine.apiBaseURL == base && engine.apiKey == key }
                    if current {
                        pi.open(baseURL: base, modelID: model, key: key, keychainService: service, canOpen: canUse)
                    } else {
                        pi.setupAndOpen(baseURL: base, modelID: model, key: key, keychainService: service, canOpen: canUse)
                    }
                }.buttonStyle(StarkButtonStyle(variant: .primary, small: true))
                    .disabled(pi.busy || !pi.installed || !available)
                if pi.hasSavedProfile {
                    Button("Reconnect") {
                        pi.setup(baseURL: base, modelID: model, key: key, keychainService: service)
                    }.buttonStyle(StarkButtonStyle(small: true))
                        .disabled(pi.busy || !pi.installed || !available)
                    Button("Disconnect", role: .destructive) { pi.disconnect() }
                        .buttonStyle(StarkButtonStyle(small: true)).disabled(pi.busy)
                }
            case .custom:
                Button("Copy URL") { copy(engine.apiBaseURL, label: "Base URL") }
                    .buttonStyle(StarkButtonStyle(small: true)).disabled(engine.apiBaseURL.isEmpty)
                Button("Copy key") { copy(engine.apiKey, label: "API key", sensitive: true) }
                    .buttonStyle(StarkButtonStyle(small: true)).disabled(!hasKey)
                Button("Copy model ID") { copy(displayedModelID, label: "Model ID") }
                    .buttonStyle(StarkButtonStyle(small: true)).disabled(displayedModelID.isEmpty)
            }
        }
    }

    private func beginnerSteps(_ steps: [String]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            StarkEyebrow(text: "What to do")
            ForEach(Array(steps.enumerated()), id: \.offset) { index, step in
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text("\(index + 1).").font(.system(size: 11.5, weight: .bold))
                        .foregroundStyle(StarkTheme.accentStrong)
                    Text(step).font(.system(size: 11.5)).foregroundStyle(StarkTheme.muted)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private var beginnerEndpoint: some View {
        VStack(alignment: .leading, spacing: 0) {
            StarkEyebrow(text: "Endpoint").padding(.bottom, 2)
            StarkKeyValue(key: "Base URL", value: engine.apiBaseURL.isEmpty ? "Unavailable" : engine.apiBaseURL, mono: true)
            beginnerKeyField
            StarkKeyValue(key: "Model ID", value: displayedModelID.isEmpty ? "Install a model first" : displayedModelID, mono: true)
        }
    }

    private var beginnerKeyField: StarkKeyValue {
        StarkKeyValue(key: "API key", value: hasKey ? String(repeating: "•", count: 16) : "Unavailable",
                      mono: true, selectable: false)
    }

    private var beginnerAccess: some View {
        HStack(alignment: .top, spacing: 9) {
            Image(systemName: "lock").foregroundStyle(StarkTheme.accentStrong)
            Text("Only apps on this Mac can connect. Nothing leaves your computer.")
                .font(.system(size: 11.8)).foregroundStyle(StarkTheme.ink)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StarkTheme.accentSoft, in: RoundedRectangle(cornerRadius: 10))
    }

    private func beginnerLogo(_ initials: String, strong: Bool = false) -> some View {
        Text(initials).font(.system(size: 11, weight: .bold))
            .foregroundStyle(StarkTheme.accentStrong)
            .frame(width: 30, height: 30)
            .background(strong ? StarkTheme.surface : StarkTheme.accentSoft, in: RoundedRectangle(cornerRadius: 8))
            .accessibilityHidden(true)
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

    private var advancedTroubleshooting: some View {
        DisclosureGroup("Having trouble connecting?") {
            VStack(alignment: .leading, spacing: 10) {
                Text("If you added a provider named stark manually, remove it in that app’s settings, then reconnect here.")
                Text("If Stark is missing in OpenCode, quit OpenCode, run opencode service stop in Terminal, reopen OpenCode, then allow its new engine here.")
                Text("For the standalone OpenCode CLI, use the settings under Custom app. A terminal session sharing an approved Desktop engine can also use that engine’s Stark connection.")
            }
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true).padding(.top, 8)
        }.font(.caption)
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
            }
            .padding(14).background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            Label(hasKey ? "Saved securely. These settings stay the same when Stark restarts."
                         : "Stark stores your API key in macOS Keychain. See the API recovery details above.", systemImage: "key")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            DisclosureGroup("Advanced settings") { advancedSettings.padding(.top, 12) }.font(.caption)
        }
    }

    private var apiKeyField: some View {
        // Use the full window width so all 64 characters fit without wrapping or scrolling.
        HStack(spacing: 10) {
            Text("API key").font(.system(size: 12, weight: .semibold)).foregroundStyle(StarkTheme.ink)
            Group {
                if hasKey && revealKey {
                    Text(verbatim: engine.apiKey)
                } else {
                    Text(hasKey ? String(repeating: "•", count: 24) : "Unavailable")
                        .accessibilityLabel(hasKey ? "API key hidden" : "Unavailable")
                }
            }
            .font(.system(size: 12, design: .monospaced))
            .lineLimit(1).fixedSize()
            .textSelection(.disabled).privacySensitive()
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 10).padding(.vertical, 6)
            .background(StarkTheme.surface, in: RoundedRectangle(cornerRadius: 7))
            Button(revealKey ? "Hide" : "Show") { revealKey.toggle() }.disabled(!hasKey)
                .accessibilityLabel(revealKey ? "Hide API key" : "Show API key")
            Button("Copy") { copy(engine.apiKey, label: "API key", sensitive: true) }.disabled(!hasKey)
                .accessibilityLabel("Copy API key")
        }
        .buttonStyle(StarkButtonStyle(small: true))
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
        copyStatus = ConnectionClipboard.write(value, sensitive: sensitive)
            ? "Copied \(label)" : "Couldn’t copy \(label). Try again."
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
                            if connection.hasSavedProfile {
                                Button("Disconnect", role: .destructive) { connection.disconnect() }
                                    .disabled(connection.busy)
                            }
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
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) {
                    identity
                    Spacer()
                    actionsInline
                }
                VStack(alignment: .leading, spacing: 10) {
                    identity
                    actions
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

    private var identity: some View {
        HStack(spacing: 12) {
            Image(systemName: symbol).font(.title3).frame(width: 32, height: 32).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(name).font(.headline).lineLimit(1)
                Text(status).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
    }

    @ViewBuilder private var actions: some View {
        ViewThatFits(in: .horizontal) {
            actionsInline
            VStack(alignment: .leading, spacing: 6) { actionButtons }
        }
    }

    private var actionsInline: some View {
        HStack(spacing: 8) { actionButtons }.fixedSize(horizontal: true, vertical: false)
    }

    @ViewBuilder private var actionButtons: some View {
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

import AppKit
import ServiceManagement
import SwiftUI

enum StarkLoginItem {
    static var isEnabled: Bool { SMAppService.mainApp.status == .enabled }

    static func set(_ enabled: Bool) throws {
        if enabled { try SMAppService.mainApp.register() }
        else { try SMAppService.mainApp.unregister() }
    }
}

struct SettingsView: View {
    @ObservedObject var engine: EngineController
    @ObservedObject var updater: AppUpdateController
    let close: () -> Void
    @AppStorage("starkAppearance") private var appearance = "system"
    @State private var launchAtLogin = false
    @State private var loginMessage = ""
    @State private var cleared = false

    private var modelFolders: [String] {
        var seen = Set<String>()
        var result: [String] = []
        for model in engine.models {
            let folder = URL(fileURLWithPath: model.path).deletingLastPathComponent().path
            if seen.insert(folder).inserted { result.append(folder) }
        }
        return result
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Settings").font(.title2.weight(.semibold))
                Spacer()
                Button("Done", action: close).keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 22).padding(.vertical, 16)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    section("General") {
                        row("Appearance", detail: "Follow the system or force a theme.") {
                            Picker("Appearance", selection: $appearance) {
                                Text("System").tag("system")
                                Text("Light").tag("light")
                                Text("Dark").tag("dark")
                            }
                            .pickerStyle(.segmented).labelsHidden().frame(width: 180)
                        }
                        Divider()
                        row("Open at login", detail: "Start Stark in the menu bar when you sign in.") {
                            Toggle("Open at login", isOn: Binding(
                                get: { launchAtLogin },
                                set: { setLaunchAtLogin($0) }
                            ))
                            .toggleStyle(.switch).labelsHidden()
                        }
                        if !loginMessage.isEmpty {
                            Text(loginMessage).font(.caption).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    section("Updates") {
                        AppUpdateView(updater: updater)
                    }
                    section("Storage") {
                        if modelFolders.isEmpty {
                            Text("No models installed yet.").font(.callout).foregroundStyle(.secondary)
                        } else {
                            ForEach(modelFolders, id: \.self) { folder in
                                HStack(spacing: 12) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("Model library").font(.callout.weight(.medium))
                                        Text(folder).font(.caption.monospaced()).foregroundStyle(.secondary)
                                            .lineLimit(2).truncationMode(.middle).help(folder)
                                    }
                                    Spacer(minLength: 0)
                                    Button("Reveal") {
                                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: folder)])
                                    }.controlSize(.small)
                                }
                            }
                        }
                    }
                    section("Privacy") {
                        row("Playground output", detail: "Kept in memory until Clear or quit. Never written to disk.") {
                            Button("Clear") {
                                engine.reset()
                                engine.clearDecision()
                                cleared = true
                            }
                            .controlSize(.small)
                            .disabled(engine.busy)
                        }
                        if cleared {
                            Text("Playground output cleared.").font(.caption).foregroundStyle(.secondary)
                        }
                        Divider()
                        row("Request content logging", detail: "Prompts, replies and images are not logged.") {
                            badge("Off")
                        }
                        Divider()
                        row("Analytics", detail: "No usage data is collected.") {
                            badge("None")
                        }
                    }
                }
                .padding(22)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .frame(width: 520, height: 560)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear {
            launchAtLogin = StarkLoginItem.isEnabled
            applyAppearance()
        }
        .onChange(of: appearance) { _, _ in applyAppearance() }
    }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            VStack(alignment: .leading, spacing: 10) {
                content()
            }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color(nsColor: .separatorColor), lineWidth: 0.5))
        }
    }

    private func row<Content: View>(_ title: String, detail: String, @ViewBuilder control: () -> Content) -> some View {
        HStack(alignment: .center, spacing: 14) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.callout.weight(.medium))
                Text(detail).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            control()
        }
    }

    private func badge(_ text: String) -> some View {
        Text(text).font(.caption.weight(.medium)).foregroundStyle(.secondary)
            .padding(.horizontal, 8).padding(.vertical, 2)
            .background(.quaternary, in: Capsule())
    }

    private func applyAppearance() {
        switch appearance {
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        default: NSApp.appearance = nil
        }
    }

    private func setLaunchAtLogin(_ enabled: Bool) {
        do {
            try StarkLoginItem.set(enabled)
            loginMessage = ""
        } catch {
            loginMessage = enabled
                ? "Could not add Stark to login items. Keep the app in Applications and try again."
                : "Could not remove Stark from login items. Try again from System Settings."
            launchAtLogin = StarkLoginItem.isEnabled
        }
    }
}

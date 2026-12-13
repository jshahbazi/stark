import AppKit
import SwiftUI

struct WelcomeView: View {
    let choose: (StarkInterfaceMode) -> Void

    var body: some View {
        VStack(spacing: 0) {
            StarkWindowBar(title: "Welcome to Stark", subtitle: "Local inference")
            VStack(alignment: .leading, spacing: 16) {
                HStack(spacing: 12) {
                    if let art = Bundle.main.url(forResource: "Stark", withExtension: "jpg"),
                       let image = NSImage(contentsOf: art) {
                        Image(nsImage: image).resizable().scaledToFill()
                            .frame(width: 44, height: 44)
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                            .accessibilityHidden(true)
                    }
                    VStack(alignment: .leading, spacing: 3) {
                        Text("How would you like to start?")
                            .font(.system(size: 18, weight: .bold)).foregroundStyle(StarkTheme.ink)
                        Text("You can switch at any time inside Models and Connections.")
                            .font(.system(size: 12)).foregroundStyle(StarkTheme.muted)
                    }
                }
                HStack(spacing: 12) {
                    choice(.beginner, title: "Beginner",
                           detail: "Stark suggests a model for this Mac and explains each step. Good if you are new.",
                           symbol: "sparkles")
                    choice(.advanced, title: "Advanced",
                           detail: "The full model manager, connections, endpoints, credentials and settings.",
                           symbol: "slider.horizontal.3")
                }
                Text("Stark runs models on this Mac. Nothing is sent to the internet.")
                    .font(.system(size: 11)).foregroundStyle(StarkTheme.muted)
            }
            .padding(20)
        }
        .frame(width: 560)
        .background(StarkTheme.bg)
    }

    private func choice(_ mode: StarkInterfaceMode, title: String, detail: String,
                        symbol: String) -> some View {
        Button { choose(mode) } label: {
            VStack(alignment: .leading, spacing: 8) {
                Image(systemName: symbol).font(.system(size: 16))
                    .foregroundStyle(StarkTheme.accentStrong)
                    .frame(width: 30, height: 30)
                    .background(StarkTheme.accentSoft, in: RoundedRectangle(cornerRadius: 8))
                    .accessibilityHidden(true)
                Text(title).font(.system(size: 15, weight: .semibold)).foregroundStyle(StarkTheme.ink)
                Text(detail).font(.system(size: 11.5)).foregroundStyle(StarkTheme.muted)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(14)
            .frame(maxWidth: .infinity, minHeight: 130, alignment: .topLeading)
            .background(StarkTheme.surface, in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12)
                .strokeBorder(StarkTheme.hairline, lineWidth: 1))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title + ". " + detail)
    }
}

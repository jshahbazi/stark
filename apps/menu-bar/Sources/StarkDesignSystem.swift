import AppKit
import SwiftUI

/// The mockup's palette, resolved for the current appearance.
enum StarkTheme {
    static let bg = dynamic(0xf3f2eb, 0x141614)
    static let surface = dynamic(0xfbfaf5, 0x1b1e1b)
    static let raised = dynamic(0xffffff, 0x242824)
    static let ink = dynamic(0x171b19, 0xf1f0e7)
    static let muted = dynamic(0x63675f, 0xa3a79c)
    static let hairline = dynamic(0xdedfd4, 0x32362e)
    static let hairlineStrong = dynamic(0xc9cabd, 0x474c41)
    static let accent = dynamic(0xefcc76, 0xefcc76)
    static let accentInk = dynamic(0x171b19, 0x171b19)
    static let accentStrong = dynamic(0xa87a14, 0xefcc76)
    static let accentSoft = dynamic(0xf5e8c2, 0x3a3218)
    static let success = dynamic(0x2f6b46, 0x7fc79a)
    static let successSoft = dynamic(0xe0e9dd, 0x21382a)
    static let warning = dynamic(0x8a5a12, 0xe8b45f)
    static let danger = dynamic(0x9d3a30, 0xef9a8d)
    static var ring: Color { accentStrong.opacity(0.28) }

    static var mono: Font { .system(size: 10, weight: .semibold, design: .monospaced) }

    private static func dynamic(_ light: UInt32, _ dark: UInt32) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            NSColor(rgb: appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light)
        })
    }
}

extension NSColor {
    convenience init(rgb: UInt32) {
        self.init(srgbRed: CGFloat((rgb >> 16) & 0xff) / 255,
                  green: CGFloat((rgb >> 8) & 0xff) / 255,
                  blue: CGFloat(rgb & 0xff) / 255, alpha: 1)
    }
}

struct StarkWindowBar: View {
    let title: String
    var subtitle: String?

    var body: some View {
        HStack(spacing: 9) {
            Text(title).font(.system(size: 12, weight: .semibold)).foregroundStyle(StarkTheme.ink)
            if let subtitle {
                Text(subtitle).font(.system(size: 10.5)).foregroundStyle(StarkTheme.muted)
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
        }
        .padding(.leading, 78).padding(.trailing, 12)
        .frame(height: 38)
        .frame(maxWidth: .infinity)
        .background(StarkTheme.surface.opacity(0.72))
        .overlay(alignment: .bottom) { Rectangle().fill(StarkTheme.hairline).frame(height: 1) }
    }
}

struct StarkSegmented<Value: Hashable>: View {
    let options: [(value: Value, title: String)]
    @Binding var selection: Value

    var body: some View {
        HStack(spacing: 2) {
            ForEach(options.indices, id: \.self) { index in
                let option = options[index]
                Button { selection = option.value } label: {
                    Text(option.title)
                        .font(.system(size: 11.5, weight: selection == option.value ? .semibold : .regular))
                        .foregroundStyle(selection == option.value ? StarkTheme.ink : StarkTheme.muted)
                        .padding(.horizontal, 10).padding(.vertical, 4)
                        .background(selection == option.value ? StarkTheme.raised : Color.clear,
                                    in: RoundedRectangle(cornerRadius: 6))
                        .shadow(color: .black.opacity(selection == option.value ? 0.08 : 0), radius: 1, y: 1)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selection == option.value ? .isSelected : [])
            }
        }
        .padding(2)
        .background(StarkTheme.ink.opacity(0.07), in: RoundedRectangle(cornerRadius: 8))
    }
}

struct StarkBadge: View {
    enum Tone { case neutral, running, gold }

    let text: String
    var tone: Tone = .neutral

    var body: some View {
        Text(text)
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .foregroundStyle(tone == .running ? StarkTheme.success : (tone == .gold ? StarkTheme.ink : StarkTheme.muted))
            .padding(.horizontal, 6).padding(.vertical, 3)
            .background(tone == .running ? StarkTheme.successSoft : (tone == .gold ? StarkTheme.accentSoft : Color.clear),
                        in: Capsule())
            .overlay(Capsule().strokeBorder(tone == .neutral ? StarkTheme.hairlineStrong : Color.clear, lineWidth: 1))
            .fixedSize()
    }
}

struct StarkEyebrow: View {
    let text: String

    var body: some View {
        Text(text.uppercased())
            .font(StarkTheme.mono).tracking(0.9)
            .foregroundStyle(StarkTheme.muted)
    }
}

struct StarkKeyValue: View {
    let key: String
    let value: String
    var mono = false
    var selectable = true

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text(key).font(.system(size: 11.3)).foregroundStyle(StarkTheme.muted)
            Spacer(minLength: 0)
            let field = Text(value)
                .font(mono ? .system(size: 10.5, design: .monospaced) : .system(size: 11.3))
                .foregroundStyle(StarkTheme.ink)
                .multilineTextAlignment(.trailing)
            if selectable {
                field.textSelection(.enabled)
            } else {
                field.textSelection(.disabled)
            }
        }
        .padding(.vertical, 5)
        .overlay(alignment: .bottom) { Rectangle().fill(StarkTheme.hairline).frame(height: 1) }
    }
}

struct StarkButtonStyle: ButtonStyle {
    enum Variant { case primary, secondary, ghost, danger }

    var variant: Variant = .secondary
    var small = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: small ? 11.5 : 12.5, weight: variant == .primary ? .semibold : .medium))
            .foregroundStyle(foreground)
            .padding(.horizontal, small ? 9 : 11)
            .padding(.vertical, small ? 4 : 6)
            .background(background, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8)
                .strokeBorder(variant == .primary || variant == .ghost ? Color.clear : StarkTheme.hairlineStrong, lineWidth: 1))
            .opacity(configuration.isPressed ? 0.78 : 1)
    }

    private var foreground: Color {
        switch variant {
        case .primary: return StarkTheme.accentInk
        case .danger: return StarkTheme.danger
        case .ghost: return StarkTheme.muted
        case .secondary: return StarkTheme.ink
        }
    }

    private var background: Color {
        switch variant {
        case .primary: return StarkTheme.accent
        case .danger, .secondary: return StarkTheme.raised
        case .ghost: return .clear
        }
    }
}

extension View {
    func starkCard(padding: CGFloat = 14, fill: Color = StarkTheme.surface,
                   radius: CGFloat = 12, border: Color = StarkTheme.hairline) -> some View {
        self.padding(padding)
            .background(fill, in: RoundedRectangle(cornerRadius: radius))
            .overlay(RoundedRectangle(cornerRadius: radius).strokeBorder(border, lineWidth: 1))
    }
}

import SwiftUI
import CoreML

@main
struct AdaptiveSpamApp: App {
    var body: some Scene { WindowGroup { Home() } }
}

struct Home: View {
    @State private var engine: Runtime?
    @State private var text = ""
    @State private var result: ResultRow?
    @State private var rows = [Feedback]()
    @State private var message = ""
    @State private var readingFailed = false
    @State private var confirmReset = false
    @State private var reports = [String]()
    @State private var running = false

    private func update(_ next: [Feedback]) {
        do {
            try LocalMemory.write(next)
            rows = next
            readingFailed = false
            result = nil
            text = ""
            message = next.isEmpty ? "기록을 삭제했습니다." : "기기 안에 저장했습니다."
        } catch { message = "저장소에 접근할 수 없습니다." }
    }

    private func feedback(_ item: ResultRow, spam: Bool) {
        guard let engine = engine else { return }
        let key = engine.metadata.checkpoint
        var next = rows.filter { $0.checkpoint != key || $0.vector != item.vector }
        next.append(Feedback(date: Date(), vector: item.vector, spam: spam, checkpoint: key))
        update(next)
    }

    private var checkTab: some View {
        NavigationStack {
            Form {
                Section {
                    Label(engine.map { "기기 내 검사 · " + $0.metadata.checkpoint } ?? "모델 준비 중",
                          systemImage: "lock.shield")
                    TextField("검사할 문자 입력", text: $text, axis: .vertical)
                        .lineLimit(3...8).autocorrectionDisabled().textInputAutocapitalization(.never)
                        .onChange(of: text) { _ in result = nil }
                    Button("검사하기") {
                        do {
                            result = try engine?.check(text)
                            message = ""
                        } catch { result = nil; message = "문자 내용을 확인하세요." }
                    }.disabled(text.isEmpty || engine == nil || running)
                } footer: {
                    Text("연구용 미리보기입니다. 수신 문자는 자동 차단하지 않습니다.")
                }
                if let item = result, let engine = engine {
                    let adjusted = LocalMemory.adjusted(item, rows, engine.metadata.checkpoint)
                    Section("결과") {
                        LabeledContent("기본 판정", value: item.verdict)
                        LabeledContent("기본 점수", value: String(format: "%.3f", item.score))
                        LabeledContent("임계값", value: String(format: "%.3f", item.threshold))
                        if item.extra != nil { Label("국제발신 추가 검사 완료", systemImage: "globe") }
                        LabeledContent("유사 사례 반영 점수", value: String(format: "%.3f", adjusted))
                        Text("점수는 확률이 아닙니다. 개인화는 앱에서만 비교합니다.").font(.caption)
                    }
                    Section {
                        Button("정상으로 기록") { feedback(item, spam: false) }
                        Button("스팸으로 기록") { feedback(item, spam: true) }
                    } footer: {
                        Text("기록 시 특징 벡터와 정답, 시간, 모델 버전만 보호된 파일에 저장합니다.")
                    }.disabled(readingFailed)
                }
                if !message.isEmpty { Text(message).foregroundStyle(.secondary) }
            }.navigationTitle("문자 검사")
        }
    }

    private var memoryTab: some View {
        NavigationStack {
            Form {
                Section("직접 확인한 기록") {
                    LabeledContent("전체", value: "\(rows.count)건")
                    LabeledContent("최근 14일", value: "\(rows.filter { Date().timeIntervalSince($0.date) < 1209600 }.count)건")
                    Text("같은 특징을 다시 기록하면 정답을 갱신합니다. 삭제하면 유사 사례 검색에서 즉시 제외됩니다.")
                }
                Section {
                    ForEach(Array(rows.reversed())) { row in
                        VStack(alignment: .leading) {
                            Text(row.spam ? "스팸" : "정상")
                            Text(row.date.formatted() + " · " + row.checkpoint).font(.caption)
                        }.swipeActions {
                            Button("삭제", role: .destructive) { update(rows.filter { $0.id != row.id }) }
                        }
                    }
                    Button("기록 전체 삭제", role: .destructive) { confirmReset = true }
                        .confirmationDialog("저장한 피드백을 삭제할까요?", isPresented: $confirmReset) {
                            Button("전체 삭제", role: .destructive) { update([]) }
                        }
                }
                if !message.isEmpty { Text(message) }
            }.navigationTitle("개인화")
        }
    }

    private var performanceTab: some View {
        NavigationStack {
            List {
                Section {
                    Text("합성 예시로 입력 토큰과 PyTorch 점수를 확인한 후 허용 장치별로 측정합니다. 실제 배치는 Xcode에서 확인하세요.")
                    Button(running ? "측정 중…" : "실기기 측정") {
                        running = true
                        Task {
                            reports = await Task.detached(priority: .userInitiated) { Benchmark.run() }.value
                            running = false
                        }
                    }.disabled(running)
                }
                ForEach(reports, id: \.self) { report in
                    Text(report).font(.system(.footnote, design: .monospaced))
                }
            }.navigationTitle("실험실")
        }
    }

    var body: some View {
        TabView {
            checkTab.tabItem { Label("검사", systemImage: "text.bubble") }
            memoryTab.tabItem { Label("개인화", systemImage: "person.crop.circle") }
            performanceTab.tabItem { Label("실험실", systemImage: "chart.bar") }
        }.tint(.teal)
        .task {
            guard engine == nil else { return }
            do {
                let ready = try Runtime(.all)
                _ = try ready.verify()
                engine = ready
                do { rows = try LocalMemory.read() }
                catch { readingFailed = true; message = "기록을 읽지 못했습니다. 덮어쓰기를 중지합니다." }
            } catch { message = "모델 파일 또는 전처리 일치 검증에 실패했습니다." }
        }
    }
}

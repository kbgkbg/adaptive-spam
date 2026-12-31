import IdentityLookup
import CoreML

final class MessageFilterExtension: ILMessageFilterExtension, ILMessageFilterQueryHandling {
    private lazy var runtime = try? Runtime(.cpuOnly)

    func handle(_ queryRequest: ILMessageFilterQueryRequest,
                context: ILMessageFilterExtensionContext,
                completion: @escaping (ILMessageFilterQueryResponse) -> Void) {
        let response = ILMessageFilterQueryResponse()
        response.action = .allow
        // No network, logging or shared writes. Only an explicit test sentinel can route to junk.
        if let body = queryRequest.messageBody, let engine = runtime,
           let result = try? engine.check(body) {
            #if DEBUG
            if body == "ADAPTIVE_SPAM_TEST_JUNK" { response.action = .junk }
            #endif
            _ = result
        }
        completion(response)
    }
}

# AnyDecisionModel

AnyDecisionModel is a Swift package for typed decisions:
yes-or-no probabilities, choices among options, and scores on ordinal scales.
The API follows the model-and-session pattern of
Apple's Foundation Models framework and
[AnyLanguageModel](https://github.com/huggingface/AnyLanguageModel).

```swift
import AnyDecisionModel

enum Department: String, Choosable {
    case billing, technical, sales
}

let ticket = "I was charged twice for my order, and now the app logs me out when I try to ask for a refund."

let model = MLXDecisionModel(modelID: "mlx-community/Qwen3-4B-Instruct-2507-4bit")
let session = DecisionSession(model: model, state: .text(ticket))

let urgent = try await session.probability(of: "Does this convey urgency?")
let team = try await session.choice("Which team?", from: Department.self)
let anger = try await session.score(
    "How frustrated?",
    levels: ["Calm", "Frustrated", "Very angry"]
)
```

`urgent` is a `Double`.
`team` is a `Choice<Department>` with a value,
a probability for each option, and a confidence value.
`anger` is a `Score` with the expected level,
a probability for each level, and a confidence value.

Decision models have no single API.
The package supports three wire formats and three local methods.

**System One** is the wire format of TypeSafe's
[System One API](https://docs.typesafe.ai/api):
a `POST /v1/systemone` request with a `state`
and a map of named `noul` (yes-or-no), `choice`, and `score` questions.
Three backends send it:

- [Jev](#jev) calls TypeSafe's Jev.
- [Ollama](#ollama) calls a decision model in
  [Ollama](https://docs.ollama.com/capabilities/decision),
  locally or in Ollama's cloud.
- [System One](#system-one) calls any other server that implements the format,
  with a configurable path, headers, limits, and request fields.

System One also has `box` questions, which locate a region of an image.
The package does not send them.

**Gemini Decisions** is the format of Google's
[Gemini Decisions API](https://aistudio.google.com/docs/decisions-api).
The [Gemini](#gemini) backend sends it,
and is the only backend that reads images, audio, video, and documents.

**OpenAI Decisions** is the format of OpenAI's
[Decisions API](https://developers.openai.com/api/docs/guides/decisions):
a `POST /v1/decisions` request with an `input`
and an ordered list of `predicate` (yes-or-no), `choice`, and `score` questions.
The [OpenAI](#openai) backend sends it.

**Next-token scoring** runs a small language model on the device
and reads each decision from the next-token probabilities of the allowed answers.
[MLX](#mlx) does this on Apple silicon,
also with Liquid AI's [d1](#liquid-ai-d1) decision model,
[Core AI](#core-ai) with a Core AI model on macOS 27 and iOS 27,
and [llama.cpp](#llamacpp) with a GGUF model.

**Readout scoring** reads each decision at a trained readout token in the input.
MLX does this with NVIDIA's [Nemotron 3.5 Decision](#nvidia-nemotron-35-decision-on-mlx)
and with [SenseNova Decision](#sensenova-decision-on-mlx) for text,
which read the state and the question with attention in both directions.

**Decision heads** are trained output layers that a model carries for decisions.
[MLX decision heads](#mlx-decision-heads) run such a model,
such as Cloudflare's [Clef](https://huggingface.co/Cloudflare/clef).

Other providers document System One routes:
[vLLM](https://docs.vllm.ai/en/v0.32.0/serving/online_serving/structured_decisions/)
and [SGLang](https://lmsysorg.mintlify.app/docs/supported-models/decision_models.md)
at `/v1/systemone`,
[Liquid](https://www.liquid.ai/en/api) at `/decisions/v1/systemone`,
and [OpenRouter](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request.md)
at `/api/alpha/decisions`, which its documentation marks as alpha.
The package is not tested against them.
To try one, set the path and limits of the [System One](#system-one) backend.
[NVIDIA Nemotron 3.5 Decision](#nvidia-nemotron-35-decision)
shows a configuration for vLLM and SGLang.

The package has no backend for Google's on-device
[MediaPipe Decision Maker](https://developers.google.com/edge/mediapipe/solutions/decision/decision_maker).

## Requirements

- Swift 6.2+
- macOS 26+ / iOS 26+ / Linux (core library, Jev, Ollama, System One, Gemini, and OpenAI backends only)
- Ollama: Ollama v0.35.0 or later (v0.40.5 or later for cloud models)
- MLX: Swift 6.4+ from Xcode 27, Apple silicon, and the Metal toolchain
  (`xcodebuild -downloadComponent MetalToolchain`).
  The resolved mlx-swift 0.33.0 needs Swift 6.3 or later,
  and the package builds the `MLX` trait in CI only with Swift 6.4.
- Core AI: Xcode 27 to build, macOS 27 or iOS 27 to run
- llama.cpp: a GGUF model file with a chat template that llama.cpp supports

## Installation

Add the package to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/mattt/AnyDecisionModel", from: "1.0.1")
]
```

Without traits, the package depends only on Apple's
[swift-http-types](https://github.com/apple/swift-http-types),
which `DecisionError` uses for HTTP responses,
and provides the core types and the Jev, Ollama, System One, Gemini, and OpenAI backends.
Enable the `MLX`, `CoreAI`, or `Llama` trait for the local backends:

```swift
.package(
    url: "https://github.com/mattt/AnyDecisionModel",
    from: "1.0.1",
    traits: ["MLX", "CoreAI", "Llama"]
)
```

Some public types come from the dependencies of these traits.
`MLXDecisionModel` and `MLXHeadDecisionModel` take a `HubClient` from
[swift-huggingface](https://github.com/huggingface/swift-huggingface),
and `CoreAIDecisionModel` takes a `ModelStore` and an `EngineVariant` from
[coreai-kit](https://github.com/john-rocky/coreai-kit).
This package requires swift-huggingface 1.x.
coreai-kit is a 0.x package,
so the `CoreAI` trait accepts only coreai-kit 0.8.1 and later 0.8 releases;
a later minor release needs a new release of this package.

## Usage

### Sessions and questions

A `DecisionSession` holds one immutable state,
which can be text, JSON, or a list of segments of text and attachments.
Attachments are images, audio, video, and documents,
from data or a URL, each with a MIME type.
The Gemini backend reads attachments of every kind,
the OpenAI backend reads images,
and the System One backend can send images
if you set its [image encoding](#images).
The other backends throw `DecisionError.unsupportedState` for a state with attachments,
and a session throws that error before the model does any work.
Every question is about that state, and questions are independent:
an answer never becomes input to a later question.
Call `prewarm()` to load the model and process the state before the first question.

### Choices

To get a choice back as one of your own types, conform an enumeration to `Choosable`.
The cases become the options, in declaration order.
A choice needs at least two options with unique, non-empty names,
so the enumeration needs at least two cases.
`String` raw values become the option names;
other types implement `optionName`.
Implement `optionDescription` to tell the model when to select each option:

```swift
enum Department: String, Choosable {
    case billing, technical, sales

    var optionDescription: String? {
        switch self {
        case .billing: "payments, charges, refunds, invoices"
        case .technical: "bugs, outages, errors, login problems"
        case .sales: "pricing questions, upgrades, new purchases"
        }
    }
}

let team = try await session.choice("Which team?", from: Department.self)

team.value                    // A Department, such as .billing
team.probability(of: .sales)  // The probability of one option
team.distribution             // Every option with its probability
```

When the options are known only at run time,
pass an array of `ChoiceOption` values instead and get a `Choice<String>` back.
To get other values back, such as `true` and `false`,
pair each value with the option that the model reads:

```swift
let refund = try await session.choice(
    "Should we refund the order?",
    from: [
        (value: true, option: ChoiceOption("refund")),
        (value: false, option: ChoiceOption("decline")),
    ]
)
refund.value  // A Bool
```

The values must be distinct,
so a session throws `DecisionError.invalidQuestion` if two are equal.

A choice with fewer than two options decides nothing,
so a session throws `DecisionError.invalidQuestion` for it
before the model does any work.
A score also needs at least two levels.

### Batches

To ask several questions in one call, pass an array to `decide(_:)`:

```swift
let response = try await session.decide([
    .binary(instructions: "Does this convey urgency?"),
    .choice(
        instructions: "Which team should handle this ticket?",
        options: [
            ChoiceOption("billing", description: "payments, charges, refunds"),
            ChoiceOption("technical", description: "bugs, outages, login problems"),
        ]
    ),
    .score(
        instructions: "How frustrated?",
        levels: ["Calm", ScoreLevel("Angry", description: "threatens to cancel")],
        id: "anger"
    ),
])

try response.decisions[1].answer  // The Answer to the choice question
try response.answers()           // Every Answer, in the order of the questions
response[id: "anger"]            // The Decision for the score question
response.usage                   // Token counts that the backend reports
response.metadata                // Provider fields with no typed property
```

A response holds one `Decision` for each question, in the order of the questions,
and the position of a question in the batch does not change its result.
A decision's `result` is the answer or the `DecisionError` for that question,
and its `diagnostics` hold local measurements, if the backend reports any.
`decision.answer` returns the answer or throws the decision's error,
and `response.answers()` throws the error of the first decision that failed.
A problem that belongs to one question fails only that question's decision,
and its error's `questionIndex` is the question's position:

- An answer whose kind differs from the question's kind,
  or whose probability, total, score, or confidence is out of range,
  or whose options don't match the question's options,
  fails with the kind `invalidResponse`.
- An answer missing from a System One or Gemini response
  fails with the kind `invalidResponse`.
  An OpenAI response with the wrong number of answers
  throws `invalidResponse` for the whole request,
  because its answers are matched to the questions by position.
  An answer for a question that the request didn't send is ignored.
- An answer that can't be decoded, such as one of an unknown type like `box`,
  fails with the kind `decodingError`.
- A `refusal` answer from a System One server or OpenAI fails with the kind `refusal`.
- A Core AI prompt that returns no logits,
  or too few logits for the question's answer tokens,
  fails with the kind `invalidResponse`,
  and the model goes on to the next question.
  When the engine returns no logits,
  it discards its cached prompt,
  so the next prompt is evaluated from the start,
  and the response's input and cached input counts are `nil`,
  because the engine may have read part of the failed prompt.
  When the engine returns too few logits,
  it keeps its cache,
  so the next prompt can reuse a prefix that the two prompts share,
  and the counts include the failed prompt.

Two decisions are equal if their identifiers, diagnostics, and results are equal.
Two failures are equal if their errors have the same
`kind`, `message`, `questionIndex`, `reason`, `response`, and `body`.
The comparison ignores `underlyingError`, which can hold any error,
but a message that includes the underlying error's text still differs.
Two HTTP responses are the same if they have the same status
and the same values for each header name, in the same order.
The order of headers with different names
and each header's indexing strategy are ignored.

A problem with the whole request still throws from `decide(_:)`:
an invalid or unsupported question,
such as a prompt longer than a local model's context,
a transport or HTTP failure, a blocked input,
a local model that can't be loaded or used,
cancellation,
a response body that can't be decoded,
or a response that doesn't have one decision for each question.
The methods that ask one question,
`decide(_:)` with one question, `probability(of:)`, `binary(_:)`, `choice(_:from:)`, and `score(_:levels:)`,
throw the question's error.
A question can have an `id`.
A question without one has its position as its identifier,
as a decimal string such as `"0"`,
and the identifiers in a batch must be unique,
so an explicit `id` must not equal the position of a question without one.
The built-in HTTP backends (System One, Jev, Ollama, Gemini, and OpenAI)
key or order questions by position in their requests, not by identifier,
and the built-in local backends leave identifiers out of their prompts,
so an identifier does not change an answer from a built-in backend.
A [custom backend](#custom-backends) receives each question with its identifier.
A score level can have a description;
the OpenAI backend sends it as the level's `description`,
and the other built-in backends send it to the model as "label: description".

Each case of `Question` and `Answer` holds a structure,
such as `BinaryQuestion` or `Binary`,
and later versions can add cases.
With Swift 6.2.3 or later,
the compiler reports a `switch` over either enum in your package
that has no fallback case:
as an error in the Swift 6 language mode,
and as a warning in the Swift 5 language mode.
Add an `@unknown default` case rather than `default`,
so that the compiler still warns about a known case that the `switch` leaves out.
A compiler before Swift 6.2.3 doesn't report it,
but a later case would then break the build of your package:

```swift
for answer in try response.answers() {
    switch answer {
    case .binary(let binary):
        print(binary.probability, binary.confidence ?? .nan)
    case .choice(let choice):
        print(choice.value, choice.distribution)
    case .score(let score):
        print(score.value, score.levels[score.mostLikelyLevelIndex].label)
    @unknown default:
        break
    }
}
```

A choice answer lists its options in the order of the question,
and a score answer holds the question's levels.
`session.binary(_:criteria:)` returns a `Binary`,
with the probability of "yes" and, if the backend reports one, a confidence.
A session accepts a binary confidence from -0.01 through 1.01, unchanged.
A remote binary confidence outside that range fails the answer's decision
with `DecisionError.invalidResponse`,
and one that isn't a number fails it with the kind `decodingError`,
so `probability(of:)` throws, even though it doesn't return the confidence.

`Usage` counts are optional:
a count is `nil` if the backend doesn't report it,
so that a missing count is never read as zero.
`cachedInputTokenCount` is the part of `inputTokenCount` that the backend read from a cache.
System One servers report it as `cached_tokens`.
The MLX and MLX decision head backends add the cached counts of their decisions' diagnostics,
the Core AI backend adds the tokens that its engine reused for each prompt
(both of its input counts are `nil` after a prompt for which the engine returned no logits),
and the llama.cpp backend, which has no prefix cache, reports 0.
An MLX model with a Nemotron Decision checkpoint depends on its attention layout.
With `.stateSeesOwnQuestion`, each read starts with an empty cache, so the count is 0.
With `.stateSeesNoQuestions`, the count is `nil`:
`inputTokenCount` counts the shared state once,
but each decision's diagnostics count the state as cached,
so their sum isn't a part of the input count.
With a SenseNova Decision checkpoint, the count is 0.
Each field of `Diagnostics` is also optional.

A model's `capabilities` declare its limits,
such as the kinds of questions it answers,
the number of questions, options, levels, and attachments,
and the kinds of attachments it reads.
The session checks each batch against them before the model does any work,
and `capabilities.validate(_:about:)` does the same check without a session.

### Request options

A session sends a `DecisionOptions` value with each request.
Pass options to the session's initializer to use them for every request,
or pass `options:` to `decide`, `probability(of:)`, `binary`, `choice`, or `score` for one call.
The options of a call replace the session's options for that call;
the two values are not merged.

```swift
var options = DecisionOptions(cacheKey: "triage-v2", userID: hashedAccountID)
options[custom: SystemOneDecisionModel.self] = .init(
    extraBody: ["session_id": "triage-7"]
)
let session = DecisionSession(model: model, state: .text(ticket), options: options)

let urgent = try await session.probability(of: "Does this convey urgency?")
let team = try await session.choice("Which team?", from: Department.self, options: DecisionOptions())
```

`cacheKey` and `userID` are hints that a backend can ignore without a change to an answer.
The OpenAI backend sends them as `prompt_cache_key` and `safety_identifier`,
and the other backends in this package ignore them.
An option that changes answers or routing is specific to one type of model.
Set it with the `options[custom:]` subscript, keyed by the model type.
Only an executor of that type reads it,
and the subscript returns `nil` for a type that has no value.
A model without custom options has `Never` as its `CustomOptions` type.

### Errors

A model or session throws a `DecisionError`
when a question, state, or option is invalid, or when the model or its provider fails.
The error follows AnyLanguageModel's `HTTPTransportError`:
its `kind` names what went wrong,
and `message` describes it.
Other fields are set when they apply:
`questionIndex` for an error about one question,
`reason` for a provider's code such as `safety`,
`response` and `body` when the provider answered with an error status,
and `underlyingError` for the error that caused this one.
More kinds can be added, so a `switch` over them needs a `default`.

```swift
do {
    let urgent = try await session.probability(of: "Does this convey urgency?")
} catch let error as DecisionError where error.kind == .rateLimited {
    try await Task.sleep(for: error.retryAfter ?? .seconds(1))
} catch let error as DecisionError {
    print(error.kind, error.message)
}
```

The remote backends first map an HTTP error status to a kind in the same way:
401 and 403 to `authenticationFailed`, 402 to `quotaExceeded`,
408 and 504 to `timedOut`, 429 to `rateLimited`,
and every other status to `httpError`.
A custom backend gets this mapping from `DecisionError(response:body:)`.
A backend can then read the body and choose a more specific kind:
Gemini reports a blocked input as HTTP 400,
which becomes `guardrailViolation`.
A status code outside 0 to 999 can't be held in an `HTTPResponse`,
so the remote backends throw `invalidResponse` for it,
with the body and no response.
`response` is an `HTTPResponse` from swift-http-types.
`retryAfter` reads the response's `Retry-After` header, in seconds or as an HTTP date.
`isRetryable` is `true` for `rateLimited`, `timedOut`, and HTTP 503 and 529;
a model that retries reads its `RetryPolicy` instead,
whose `retryableStatusCodes` decide.
A request that fails on the way, such as one the network drops,
throws the URL session's own `URLError`,
and so does a request that is cancelled while the URL session sends it.
A model that is cancelled at any other point throws `CancellationError`.
An error keeps some credentials out of its response and body.
The values of the response headers
`Authorization`, `Proxy-Authorization`, `X-Api-Key`, and `X-Goog-Api-Key` are replaced.
For a response with an error status,
the remote backends also replace each value that the request sent in one of those headers,
and the token after a scheme such as `Bearer`,
wherever it appears in the body and so in the message.
Nothing else is redacted:
other response headers,
text from a successful response, such as a provider's reason for blocking the input,
and the fields of an error that you create are kept as they are.

## Backends

The remote backends keep each request and its response out of URL caches,
also when you pass a `URLSession` that has one,
so your API key and state don't reach the cache's file on disk.
For this, each request has the header `Cache-Control: no-store`,
and the delegate of its task refuses to have the response stored.
AnyDecisionModel 1.0.0 and earlier could store them, and an update doesn't remove those entries.
To remove them, call `URLCache.shared.removeAllCachedResponses()` once,
and do the same with the cache of a session that you passed.
The call returns before the entries are gone, so the app must keep running for a few seconds after it.
A command-line tool can instead delete the complete folder
`~/Library/Caches/<bundle identifier or process name>`,
as larger answers are in `fsCachedData` and the key is usually in `Cache.db-wal`.

The remote backends follow a redirect only to the same scheme, host, and port,
and keep the API key when they do.
For any other redirect, they throw a `DecisionError` of the kind `httpError`
with the redirect response, and send nothing to the other server,
also when the delegate of your `URLSession` would.
The error has the new address in `response?.headerFields[.location]`.
Set `baseURL` to that address, without the path that the backend adds,
such as `/v1beta/decisions` for Gemini.
After a 301, 302, or 303 redirect, the backends send a `GET` request without the body.
After a 307 or 308 redirect, the backends send the body again, but only on Apple platforms.
On Linux, each request also opens its own connection.

### MLX

`MLXDecisionModel` loads models through
[mlx-swift-lm](https://github.com/ml-explore/mlx-swift-lm)
and downloads them from the Hugging Face Hub.
Pass `directory:` to load a model from disk.

For each question, the model builds a prompt with the state, the question,
and a one-token label for each allowed answer,
then reads the probability of each label as the next token after the prompt.
Binary questions use "yes" and "no",
choices use A to Z, and scores use 0 to 9.
So a choice can have at most 26 options and a score at most 10 levels.
With this prompt, a JSON state with NaN or an infinity throws `DecisionError.unsupportedState`,
because JSON can't represent the number.
Replace it with `null` or a string, or leave it out.

Language models tend to prefer an option because of its position in the list.
Set `rotationDebiasing: true` to ask each choice question once per rotation of the options
and average the probabilities.
A choice with _n_ options then costs _n_ prompt evaluations.

Prefix caching is off by default.
With `prefixCaching: true`, each session evaluates its state once
and each question runs on a copy of that cache.
Compare cached and uncached results for your model before enabling it.

The model computes in float32.
When it loads a model, it converts the half-precision parameters to float32,
so that prefix caching and batching don't change the rounding of results.
This makes Qwen3 4B 4-bit 11% larger
and doubles the size of an unquantized half-precision model.

#### GPU memory

MLX keeps freed GPU buffers in a cache for reuse.
Its own limit on that cache is close to the memory of the device,
so prompts of many different lengths can fill it with several times the size of the model.
`MLXDecisionModel` and `MLXHeadDecisionModel` set a lower limit by default,
and `gpuMemory:` changes it:

```swift
let limit = 256 * 1024 * 1024
let model = MLXDecisionModel(
    modelID: "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    gpuMemory: .init(activeCacheLimit: limit, idleCacheLimit: limit)
)
```

The active limit applies while a request or a prewarm is in progress,
and the idle limit applies after the last one ends.
The default, `.automatic`, has an active limit of 128 to 768 MB,
depending on the memory of the device, and an idle limit of 50 MB.
`.unconstrained` turns the limit off.
The limit doesn't include the weights or the arrays that a request is using,
and MLX can exceed it by one buffer.

When the last request or prewarm ends,
the models free all of MLX's cached buffers in the process
if the cache is larger than the idle limit
and an active limit since the models were last idle was higher than the idle limit.
Removing a model from the shared cache also frees them,
unless `clearCacheOnEviction` is `false`, as it is in `.unconstrained`.
If a request or a prewarm is in progress, that happens when the last one ends.
The configuration with the largest idle limit of all that the process has used decides this,
not the configuration of the removed model.
If several have that limit, `true` in any of them frees the buffers.

The limit, `MLX.Memory.cacheLimit`, is one setting for the whole process.
When models have different configurations,
the largest active limit of the requests in progress applies,
and the idle limit is the largest of every configuration that the process has used.
The models don't read the limit before they change it, and they don't restore an earlier value.
If your app or another MLX package, such as AnyLanguageModel, also sets the limit,
the last value written applies until the next change:
your value lasts until a request or a prewarm starts or ends,
or until you remove a model while none is in progress,
and a value set during a request replaces the active limit.
To keep one limit, give every model in each package the same value for both limits,
and don't set `MLX.Memory.cacheLimit` yourself.

#### Liquid AI d1

`MLXDecisionModel` also runs Liquid AI's
[d1-3B](https://huggingface.co/LiquidAI/d1-3B) decision model,
which is built on LFM2-VL
and reads answers from next-token probabilities with its own prompt:

```swift
let model = MLXDecisionModel(modelID: "LiquidAI/d1-3B-MLX-8bit")
```

[`LiquidAI/d1-3B-MLX-8bit`](https://huggingface.co/LiquidAI/d1-3B-MLX-8bit)
is a 3.72 GB download.
The model reads `config.json` when it loads,
and uses d1's prompt and readout
when `model_type` is `lfm2_vl` and `auto_map.AutoModel` ends in `.D1Model`,
as mlx-vlm and llama.cpp do.
Pass `promptFormat: .d1LFM2` to use them for a model without that entry,
or `promptFormat: .standard` to use the package's prompt.
Other models keep the package's prompt.
A model whose `model_type` is `lfm2_vl` loads through mlx-swift-lm's `MLXVLM` library
with or without the entry;
every other model loads through `MLXLLM`.

With the `.d1LFM2` format, the model follows `prompt.py` in the d1-3B repository:
no system prompt,
the state and the question in d1's own layout,
d1's option codes,
and for each answer the largest log-probability among its token variants,
followed by a softmax.
`systemPrompt` and `closedThinkFallback` don't apply.
A JSON state can differ from what `prompt.py` writes in three ways,
because of how `JSONValue` stores and decodes values:

- d1 orders the keys of a JSON object as given,
  but `JSONValue` objects have no key order,
  so the model writes a JSON state with sorted keys.
- `JSONDecoder` reads a JSON number such as `27.0`, `-0.0`, or `1e+16`
  as a whole number,
  so a state decoded from JSON text has `.int` for it,
  and the model writes it as an integer, such as `27`, `0`, or `10000000000000000`.
  Python reads such a number as a `float` and writes it as it is.
  A `.double` value that you create, such as `.double(27)`,
  is written as Python writes a `float`, `27.0`.
- An integer outside the range of `Int`, such as `-9223372036854775809`,
  decodes as the nearest `.double`, which can lose digits,
  and the model writes it in exponent form, such as `-9.223372036854776e+18`.
  Python keeps every digit of an `int`.
  For an exact identifier outside the range of `Int`,
  send a JSON string if the input schema allows one.

A top-level JSON null is d1's empty state:
the prompt has the question only, with no state and no `QUESTION:` line.
Confidence for choices and scores is the entropy measure of the other local models,
not d1's probability of the top answer.

For nine questions over text and JSON states,
including a choice with six options, scores with five and seven levels,
and options without descriptions,
the probabilities match mlx-vlm 0.8.0 on the same 8-bit weights
within 3e-6 when mlx-vlm also computes in float32,
and within 0.001 with mlx-vlm's float16 computation.
The JSON states in these cases have sorted keys,
and their whole numbers are integers in the range of `Int`,
so the differences above don't apply to them.
Prefix caching gives the same answers.
These results need swift-transformers 1.4.0 or later:
earlier versions split some runs of newlines differently from Hugging Face's tokenizers,
which changes d1's prompt tokens and moved one probability by 0.013.
d1's layers don't all use plain key-value caches,
so the model evaluates d1 prompts one at a time rather than in batches.

The d1 support has these limits:

- d1 reads images, but this model reads text and JSON states only.
  A state with attachments throws `DecisionError.unsupportedState`.
- `prompt.py` codes choices with more than 26 options as 00, 01, and so on.
  The model allows at most 26 options, so it doesn't use those codes.
- d1's question types are `noul`, `choice`, and `score`,
  which match binary, choice, and score questions.
  `prompt.py` also writes a state of images alone, with no text,
  which this model can't send.
- The model loads d1 through mlx-swift-lm's `MLXVLM` library,
  so the vision tower stays in memory, unused.
- Only the 8-bit export was tested.
- Liquid AI's d1 models on LFM3, such as d1-2B and d1-Omni-2B,
  use a different prompt and readout, which `.d1LFM2` doesn't follow,
  and `.automatic` doesn't select it for them.

#### NVIDIA Nemotron 3.5 Decision on MLX

`MLXDecisionModel` also runs NVIDIA's
[Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16),
which reads the state and each question with attention in both directions
and reads each answer at a readout token.
To run it, convert the BF16 checkpoint with mlx-lm,
and add the checkpoint's decision and tokenizer files to the result:

```sh
uvx --from mlx-lm mlx_lm.convert --hf-path nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
    --mlx-path Nemotron-3.5-Decision-8B-MLX-8bit -q --q-bits 8 --q-group-size 64
uvx --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
    decision.json decision_template.jinja tokenizer.json tokenizer_config.json special_tokens_map.json \
    --local-dir Nemotron-3.5-Decision-8B-MLX-8bit
```

The tests used mlx-lm 0.32.2 for the conversion.
The download replaces mlx-lm's copy of the tokenizer configuration with the checkpoint's own.

```swift
let model = MLXDecisionModel(
    modelID: "Nemotron-3.5-Decision-8B-MLX-8bit",
    directory: URL(fileURLWithPath: "path/to/Nemotron-3.5-Decision-8B-MLX-8bit"),
    promptFormat: .nemotronDecision(layout: .stateSeesNoQuestions)
)
```

The 8-bit conversion is 8.4 GB.
The model reads `config.json` when it loads,
and uses the `.nemotronDecision` format when `architectures` includes `NemotronForDecision`,
as vLLM and SGLang do.
Any other format throws `DecisionError.unsupportedOption` for this model,
and `.nemotronDecision` throws it for any other model.
The format follows `decision_utils.py` in the BF16 repository:
the prompt template in `decision_template.jinja`, not the chat template,
the option codes, temperatures, and limits in `decision.json`,
and the logits of the option codes at the readout token, followed by a softmax.
This is readout scoring, not next-token scoring:
the readout token is part of the input,
and the option codes are the whole answer space,
so each answer's `allowedAnswerMass` diagnostic is 1.
The text of a control token in the state or a question, such as `<|im_end|>`,
is encoded as ordinary text, as Transformers does with `sanitize_control_tokens`.
For that encoding, the model builds a second tokenizer without added tokens
from `tokenizer.json` and `tokenizer_config.json`.
Before its first read, the model checks that every option code is one known token,
that the state-end token is an added token,
and that these tokens and the readout token are in the model's vocabulary;
a mismatch between the tokenizer and `decision.json` throws `DecisionError.modelUnavailable`.

`layout:` selects the checkpoint's mode:

- `.stateSeesOwnQuestion` is accuracy mode.
  Each question runs in its own forward pass with a copy of the state,
  and the state attends to the question.
- `.stateSeesNoQuestions` is throughput mode.
  The state runs once, attending only to itself,
  and each question then runs on a copy of the state's keys and values.
  A session keeps the state's keys and values for its next request with the same state,
  and drops them when the model is removed from the cache and loads again.
  Each answer's `duration` diagnostic includes a share of the state's forward pass.
- `nil`, the default, uses the layout in `decision.json`, which is accuracy mode.

In throughput mode, `decision_utils.py` packs the state and all the questions into one read,
and rejects a request whose read has more than 131,072 tokens
or more than 1,024 option codes in total (`max_candidates_per_read`).
This model reads each question in its own forward pass after the state,
so it checks the tokens of the state and each question alone,
and `max_candidates_per_read` doesn't apply.
It can answer a request that `decision_utils.py` rejects,
such as five questions with 256 options each.

With `.nemotronDecision`, the model's `capabilities` have no fixed limits,
and a request over the checkpoint's limits,
512 questions, 256 options or levels, and 131,072 tokens in one read,
throws when the model reads it.
With `.automatic`, the capabilities keep the limits of the other formats,
26 options and 10 levels,
because they can't depend on a model that hasn't loaded.

For six cases with text and JSON states,
including a binary question with and without criteria,
a choice with six options, two of them without a description,
a score with seven levels, a state with control tokens,
and a request with three questions,
the token IDs of every read match Transformers 5.23 running the checkpoint's own code.
In both modes, the probabilities match that code within 0.020
when its BF16 weights go through the same 8-bit round trip,
and within 0.054 of the unquantized BF16 weights,
with the same top answer in every case.
The reference computes in bfloat16 and this model in float32,
which accounts for some of the difference.

The Nemotron support has these limits:

- The model reads text and JSON states only.
  A state with attachments throws `DecisionError.unsupportedState`,
  and so does a JSON state with NaN or an infinity,
  which `decision_utils.py` also rejects.
- The checkpoint's third layout, `state_sees_all_questions`, isn't supported.
  A checkpoint whose `decision.json` selects it needs an explicit `layout:`.
- A JSON state differs from what `decision_utils.py` writes
  in the same three ways as with d1:
  keys are sorted,
  a number that `JSONDecoder` reads as a whole number, such as `27.0`,
  is written as an integer,
  and an integer outside the range of `Int` loses digits
  and is written in exponent form.
  For an exact identifier outside the range of `Int`,
  send a JSON string if the input schema allows one.
- `systemPrompt`, `closedThinkFallback`, `rotationDebiasing`, `prefixCaching`,
  and `maximumBatchSize` don't apply.
  Each question runs in its own forward pass.
- Confidence is the entropy measure of the other local models,
  not the confidence that the servers report.
- Only the 8-bit conversion was tested.

#### SenseNova Decision on MLX

`MLXDecisionModel` also runs
[SenseNova Decision 4B](https://huggingface.co/sensenova/SenseNova-Decision-4B)
for choice, binary, and score questions about text and JSON states.
The original model also reads images and video, and locates boxes and events;
this package doesn't support those.

```swift
let model = MLXDecisionModel(
    modelID: "mattt/SenseNova-Decision-4B-MLX-8bit",
    promptFormat: .senseNovaDecision
)
```

[`mattt/SenseNova-Decision-4B-MLX-8bit`](https://huggingface.co/mattt/SenseNova-Decision-4B-MLX-8bit)
is 4.5 GB.
It has the text layers in 8 bits and the classifier in float32,
without the vision encoder and the box and event heads.
A process that answered questions of up to 1,849 tokens used at most 7.0 GB of memory.

For other weights, download the original files (9.1 GB)
and convert them with the script in this repository:

```sh
uvx --from huggingface_hub hf download sensenova/SenseNova-Decision-4B \
    --revision e45a98aeb216903eb96e8f0b446b93a2e1d4a454 --local-dir SenseNova-Decision-4B
uv run scripts/convert-sensenova-decision.py SenseNova-Decision-4B SenseNova-Decision-4B-MLX-4bit --bits 4
```

With `--bits 4`, the checkpoint is 2.4 GB, with a peak of 5.1 GB of memory.
On 108 questions, 4 bits changed 5 top answers of the unquantized model and moved a probability by up to 0.63;
8 bits changed 2, both near even odds, and moved a probability by up to 0.10.
Pass `--bf16` instead to keep the text layers in bfloat16.
That takes 8.4 GB on disk and 16.8 GB in memory, because the package computes in float32.
The script reads the original weights as data and doesn't run the publisher's code.
To load a converted checkpoint, pass its folder as `directory`:

```swift
let model = MLXDecisionModel(
    modelID: "SenseNova-Decision-4B-MLX-4bit",
    directory: URL(fileURLWithPath: "path/to/SenseNova-Decision-4B-MLX-4bit"),
    promptFormat: .senseNovaDecision
)
```

With the default format, `.automatic`,
the model uses `.senseNovaDecision` when `architectures` in `config.json` includes `SenseNovaDecisionModel`.
Any other format throws `DecisionError.unsupportedOption` for this model,
and `.senseNovaDecision` throws it for any other model.

The format follows `processing.py` and `model.py` in the original repository.
Each question runs in one forward pass with its own copy of the state.
The full-attention layers attend in both directions,
and the Gated DeltaNet layers between them read from start to end.
The classifier gives one logit for each option at the last token, followed by a softmax.
The options are the whole answer space, so each answer's `allowedAnswerMass` diagnostic is 1.
In the state, the instructions, and the options, the angle brackets of `<|…|>`, `<think>`, and `</think>`
become full-width brackets, as in the original code,
so that text such as `<|im_end|>` can't write a control token.

A binary question lists true and then false,
with the descriptions "Yes" and "No" if it has no criteria.
The original code also uses this order for a question without criteria,
but keeps a request's own order otherwise.
`SystemOneDecisionModel` sends criteria with `false` first,
so the original server can give a slightly different probability for the same question.

With `.senseNovaDecision`, the model's `capabilities` allow 255 options and 10 levels.
With `.automatic`, they keep the limit of 26 options,
because they can't depend on a model that hasn't loaded.
A prompt can have at most 262,144 tokens, and on most devices fewer, because of memory.
When the model loads, the package subtracts the weights and 1.5 GiB
from the memory that Metal recommends for the GPU,
and allows one token for each 252 KiB that remain.
With the 8-bit checkpoint, that is about 92,000 tokens on an M4 Max with 36 GB of memory.
A longer prompt throws `DecisionError.unsupportedQuestion` before inference.
If no memory remains, the model throws `DecisionError.modelUnavailable` when it loads;
a 4-bit checkpoint needs less.
On that Mac, a prompt of 1,991 tokens took 2 seconds and a peak of 6.8 GB of process memory,
one of 15,242 tokens took 21 seconds and 9.3 GB,
and one of 60,288 tokens took about 160 seconds and 19 GB.

For 20 cases with text and JSON states,
including choices with up to 26 options and three prompts of more than 1,024 tokens,
the prompts and token IDs match the original PyTorch code.
Three of the cases are binary questions whose reference lists false first,
so the comparison writes those three in the reference's order.
The other 17 use the order that the package always uses.
With the bfloat16 checkpoint, the probabilities match that code within 0.019.
With the 8-bit checkpoint, they match it within 0.014, with the same top answers.
Rounding can change a close answer,
so check a quantized checkpoint on your own questions before you rely on it.

The SenseNova support has these limits:

- A state with attachments throws `DecisionError.unsupportedState`,
  and so does a JSON state that is a number, a Boolean, or null,
  that has NaN or an infinity, or that has more than 64 levels of nesting.
  The original server rejects these JSON states too.
- A JSON state differs from what the original code writes
  in the same three ways as with d1:
  keys are sorted,
  a number that `JSONDecoder` reads as a whole number, such as `27.0`,
  is written as an integer,
  and an integer outside the range of `Int` loses digits
  and is written in exponent form.
- `systemPrompt`, `closedThinkFallback`, `rotationDebiasing`, `prefixCaching`,
  and `maximumBatchSize` don't apply.
  `prewarm()` loads the model but can't read the state early,
  because the state attends to the question.
- Confidence is the entropy measure of the other local models,
  not the confidence that the original server reports.
- The bfloat16 checkpoint was tested only on the 20 cases.

### MLX decision heads

`MLXHeadDecisionModel` runs a model that has its own trained decision head.
It reads each decision from the head rather than from next-token probabilities,
so it has no limit on the number of options or levels.
It uses the `MLX` trait.

```swift
let model = MLXHeadDecisionModel(
    modelID: "mlx-community/clef-flash-4bit",
    head: .jointSchema
)
```

The only head format is `.jointSchema`,
the joint schema head of Cloudflare's [Clef](https://huggingface.co/Cloudflare/clef) models.
[`mlx-community/clef-flash-4bit`](https://huggingface.co/mlx-community/clef-flash-4bit)
is a 6.2 GB download, and its model card recommends a Mac with at least 16 GB of memory.
Clef can read images and video, but this model reads text and JSON states only.
The reference also sorts keys,
but a JSON state can differ from what it writes in the two numeric ways listed for d1.
A prompt can have at most 16,384 tokens;
a longer prompt throws `DecisionError.unsupportedQuestion` before inference.
Prefix caching is on by default.
The `gpuMemory:` parameter limits MLX's buffer cache, as [GPU memory](#gpu-memory) describes.

### Core AI

`CoreAIDecisionModel` runs a Core AI language bundle through
[coreai-kit](https://github.com/john-rocky/coreai-kit).
It uses the `CoreAI` trait and is available only on macOS 27 and iOS 27:

```swift
if #available(macOS 27, iOS 27, *) {
    let model = CoreAIDecisionModel(modelID: "qwen3-4b")
    let session = DecisionSession(model: model, state: .text(ticket))
    let urgent = try await session.probability(of: "Does this convey urgency?")
}
```

Pass a chat model's identifier from the coreai-kit catalog with `modelID:`;
`qwen3-0.6b` is a 352 MB download.
Pass `bundle:` to load a bundle that is already on disk.
The model uses the same prompt, labels, and limits as the MLX backend's standard format,
and has its `rotationDebiasing`, `prefixCaching`, `closedThinkFallback`, and `systemPrompt` options.
Prefix caching is on by default.
The model has no `maximumBatchSize` or `promptFormat`,
so it doesn't run d1, Nemotron Decision, or SenseNova Decision models.

If a file imports both `AnyDecisionModel` and `CoreAIKit`,
write `AnyDecisionModel.DecisionError`,
because both modules declare a `DecisionError`.

### llama.cpp

`LlamaDecisionModel` runs a GGUF model through
[llama.swift](https://github.com/mattt/llama.swift),
which packages llama.cpp for Swift.
It uses the `Llama` trait:

```swift
let model = LlamaDecisionModel(modelPath: "/path/to/model.gguf")
let session = DecisionSession(model: model, state: .text(ticket))
let urgent = try await session.probability(of: "Does this convey urgency?")
```

Pass the path of a GGUF file with `modelPath:`.
The prompt uses the chat template embedded in the GGUF file,
applied by `llama_chat_apply_template`,
which supports a predefined list of templates rather than full Jinja.
A decision with a file that has no template throws `DecisionError.modelUnavailable`,
because the package doesn't guess the prompt format.
The model uses the same prompt, labels, and limits as the MLX backend's standard format,
and has its `rotationDebiasing`, `closedThinkFallback`, and `systemPrompt` options.
The text of a control token in the state or a question, such as `<|im_end|>`,
is encoded as ordinary text, so it can't end the user's turn.
A model with an RWKV vocabulary is an exception:
llama.cpp's RWKV tokenizer always reads such text as the control token.
It has no `prefixCaching`:
each session clears its context between questions,
so the state is evaluated again for every question.
It also has no `maximumBatchSize` or `promptFormat`.
llama.cpp reads each message up to its first null character (U+0000),
so a null character in a text state, a question, or the system prompt throws a `DecisionError`
that names the text to change.
Remove or replace the character, which text from a PDF file or a binary log can have.
A JSON object or array can have it, because JSON escapes it.
Pass `gpuLayers: 0` for CPU-only execution,
and `closedThinkFallback: true` for reasoning models
whose templates open a thinking block.

llama.cpp's Metal backend stops a process with an assertion
if the process exits while a model has layers on the GPU,
and a decision that is still running at exit can crash on the GPU or the CPU.
So `LlamaDecisionModel` registers an exit handler when a load ends.
The handler stops new loads and decisions,
waits up to three seconds for running work to stop at its next batch of prompt tokens,
and then frees every loaded model and session context.
After the handler starts,
loads and decisions throw `DecisionError.modelUnavailable`.

The handler is best effort.
The process can still stop with the assertion in these cases:

- It exits during the first load,
  because the handler is registered when a load ends.
- It exits from inside a load, a decision, or the release of a model or a session,
  for example from a llama.cpp callback.
  On the thread that runs that work,
  the handler returns at once and frees nothing.
  On a thread that llama.cpp or another library owns,
  the handler waits the full three seconds and then frees nothing.
- Work is still running after three seconds.
  The handler then frees nothing.
  On the CPU, one batch of `batchSize` prompt tokens can take longer;
  a smaller batch size shortens the wait.
- It exits without running exit handlers,
  for example with `_exit` or after a crash.

If freeing the models takes more than ten seconds,
for example because another library's log callback blocks,
the handler aborts the process, so that the exit can't hang.
A crash report for this abort shows
`LlamaLifecycle.abortAfterExitCleanupTimeout()` in its backtrace,
which first tries to write one line to standard error,
but aborts whether or not the line can be written.
If the cleanup ends just after the limit,
the cleanup's own thread can abort first,
without the line,
and the backtrace shows `LlamaLifecycle.abortAfterLateExitCleanup()`.

To be certain that no model is loaded when the process exits,
wait until every call to a session that uses a `LlamaDecisionModel` returns,
start no new calls,
release every such session,
and then call `LlamaDecisionModel.removeAllFromCache()`
or `removeFromCache()` on each model.
A session keeps its weights until it is released,
and neither call waits for a load that is still running.
After the handler starts, both calls still release the cache's references;
weights that the handler freed are not freed again.

To be certain that the assertion can't stop the process,
even with a model loaded on the GPU,
set the environment variable `GGML_METAL_NO_RESIDENCY` to any value
before the first model loads:
in the process's environment,
or with `setenv("GGML_METAL_NO_RESIDENCY", "1", 1)` before the first load,
because this package starts llama.cpp's backend at the first load.
If another library in the process uses llama.cpp,
set the variable before that library starts llama.cpp with `llama_backend_init`.
The Metal backend then doesn't use residency sets,
so the assertion has nothing to count.
Residency sets keep a model's Metal buffers wired for a keep-alive period;
without them, the OS can reclaim that memory while the GPU is idle,
and the next decision waits for it again.
This package doesn't set the variable.
A decision that is still running at exit can still crash.

`LlamaDecisionModel.logLevel` sets the minimum level of the llama.cpp messages
that are written to standard error, and you can set it at any time.
The model installs its log callback once, before its first call to llama.cpp.
If AnyLanguageModel's `LlamaLanguageModel` or AnyEmbeddingModel's `LlamaEmbeddingModel`
runs in the same process,
each package installs its own callback and its own exit handler.
llama.cpp keeps one callback for the process,
so the callback that was installed last decides which messages appear,
and the other packages' log levels have no effect.
Each exit handler waits only for its own package's work
and frees only its own package's models,
so an exit can wait up to three seconds for each package,
and a model that another package still has on the GPU can still cause the assertion.

### Jev

`SystemOneDecisionModel.jev(…)` returns a model
that sends each batch to `POST /v1/systemone`.
The API key comes from `TYPESAFE_AI_API_KEY`
(or `TYPESAFE_API_KEY`), or you can pass it as `apiKey:`.
The model retries HTTP 429, 503, and 529 with exponential backoff
and honors `Retry-After`;
pass `retryPolicy: .never` to disable retries.
Jev's probabilities and confidence values are returned unchanged.
If the server rounds the probabilities,
they can sum to slightly more or less than 1.

The model works with any server that implements the System One API,
such as [Kev](https://github.com/jaredpalmer/kev)
or [Ollaya](https://github.com/ollaya-dev/ollaya).
Pass the server's URL, a placeholder API key, and its model name:

```swift
let model = SystemOneDecisionModel.jev(
    baseURL: URL(string: "http://127.0.0.1:11435")!,
    apiKey: "local",
    modelID: "laya"
)
```

The API key must not be empty, even when the server ignores it.
The [`SystemOneDecisionModel` initializer](#system-one) needs no placeholder key.

### Ollama

`SystemOneDecisionModel.ollama(…)` returns a model
that sends each batch to `POST /v1/systemone` on an Ollama server.
Pass the name of a decision model, such as
[Nimble](https://ollama.com/library/nimble):

```swift
let model = SystemOneDecisionModel.ollama(modelID: "nimble")
let session = DecisionSession(model: model, state: .text(ticket))
let urgent = try await session.probability(of: "Does this convey urgency?")
```

Local requests need no API key.
For Ollama's cloud, set `OLLAMA_API_KEY` (or pass `apiKey:`)
and point `baseURL:` at `https://ollama.com`,
or add `:cloud` to the model name to go through a local server.
Pass `keepAlive:` to control how long the model stays loaded, in seconds.
The model does not retry failed requests by default;
pass a `retryPolicy`, such as `.default`, to retry HTTP 429, 503, and 529.
Ollama's probabilities and confidence values are returned unchanged.
If the server rounds the probabilities,
they can sum to slightly more or less than 1.

### System One

`SystemOneDecisionModel` works with servers that implement the System One API.
Pass the server's URL and model name,
and the path, API key, headers, limits, and extra request fields that the server needs:

```swift
let model = try SystemOneDecisionModel(
    baseURL: URL(string: "http://127.0.0.1:8000")!,
    path: "v1/systemone",
    modelID: "my-model",
    apiKey: ProcessInfo.processInfo.environment["MY_API_KEY"],
    headers: ["traceparent": traceparent],
    capabilities: DecisionCapabilities(maximumQuestions: 64, maximumChoiceOptions: 26),
    extraBody: ["cache_salt": "tenant-1"]
)
```

The model sends the API key, if any, as a bearer token.
It sends the questions in batch order
and each choice question's options in the question's order,
and sorts the other object keys,
so the same request always has the same bytes.
The session checks each batch against `capabilities` before it sends a request.
The response's `metadata` keeps the top-level fields that the model doesn't read,
and the `usage` fields other than `input_tokens`, `output_tokens`, and `cached_tokens`
in an object under the key `usage`.
An integer in the range of `Int` is kept exactly,
and a larger integer becomes the nearest `Double`.
A field is left out if its value can't decode as a `JSONValue`,
such as a number outside the range of `Double`,
or an object or array that contains one.
An answer's `label_mass` becomes its decision's `diagnostics.allowedAnswerMass`.
`extraBody` cannot set `model`, `state`, `questions`, or `images`,
and `headers` cannot set `Authorization` or `Content-Type`;
the initializer throws a `DecisionError` with the kind `unsupportedOption`,
whose message names the key, if they do.
These headers and body fields are the model's defaults.
A request can add to them or override them with
`options[custom: SystemOneDecisionModel.self]`,
which holds `extraBody` and `extraHeaders`:

```swift
var options = DecisionOptions()
options[custom: SystemOneDecisionModel.self] = .init(
    extraBody: ["cache_salt": "tenant-2"],
    extraHeaders: ["traceparent": requestTraceparent]
)
let urgent = try await session.probability(of: "Does this convey urgency?", options: options)
```

A request option overrides a default with the same top-level body key,
or a header with the same name in any letter case.
The other defaults stay.
Request options have the same reserved keys,
and the request throws a `DecisionError` with the kind `unsupportedOption`
before it is sent if one is set.
Every `SystemOneDecisionModel` reads the same request options,
so put a field that belongs to one server, such as provider routing, on the model.
The model retries like the Jev model; pass `retryPolicy: .never` to disable retries.

#### Images

By default, `SystemOneDecisionModel` sends text and JSON states only,
and a session rejects a state with attachments before it sends a request.
To send images, set `imageEncoding`.
The model then sends the images of a segments state
in a top-level `images` array, in segment order,
and sends the text segments, joined by newlines, as the state.
Empty text segments are left out of a state with images;
a state of text segments only keeps them.
The servers differ in the form of each image:

- `.dataURL` sends a data URL, such as `data:image/jpeg;base64,/9j/4AAQ…`.
  llama.cpp's `llama-server` and Liquid's API document this form.
- `.base64` sends a base64-encoded string with no prefix, such as `/9j/4AAQ…`.
  Ollama documents this form.

For example, this model asks a local `llama-server` about a picture:

```swift
// llama-server -hf LiquidAI/d1-Omni-2B-GGUF:Q8_0 -b 8192 -ub 8192
let model = try SystemOneDecisionModel(
    baseURL: URL(string: "http://127.0.0.1:9931")!,
    modelID: "LiquidAI/d1-Omni-2B-GGUF:Q8_0",
    imageEncoding: .dataURL
)
let state = DecisionState.segments([
    .text("A photo from a customer's damage claim:"),
    .attachment(DecisionState.Attachment(imageData: jpeg, mimeType: "image/jpeg")),
])
let session = DecisionSession(model: model, state: state)
let damaged = try await session.probability(of: "Is the item damaged?")
```

This configuration was checked by hand with llama.cpp 1.0.0 and that model,
with one JPEG image, a yes-or-no question, and a choice question.
Images have not been run against Liquid's API or Ollama.
llama.cpp places every image before the state in the prompt,
and returns HTTP status 501 if the model or its projector does not read images;
the model throws a `DecisionError` with the kind `httpError` for that response.

A model with an image encoding declares `.image` in `capabilities.supportedAttachmentKinds`,
and a model without one declares no attachment kinds,
whatever kinds the `capabilities` argument lists.
The session rejects audio, video, and document attachments before it sends a request,
and the model rejects an image with a URL source or with no data,
because these servers read image bytes only.
The model checks typed attachments only.
Fields that a caller adds in `extraBody` or inside a JSON state,
such as llama.cpp's `files` or image parts in chat messages,
go to the server unchecked.
The model does not send TypeSafe's `assets` form of images,
audio or video, or images in question instructions,
and it does not ask `box` questions.
`SystemOneDecisionModel.jev(…)` and `SystemOneDecisionModel.ollama(…)` send no image attachments.

#### NVIDIA Nemotron 3.5 Decision

[NVIDIA Nemotron 3.5 Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
is an 8B decision model,
which vLLM, SGLang, and `transformers serve` answer at `/v1/systemone`.
For vLLM or SGLang,
pass the server's URL, the model ID, and the limits of the checkpoint's `decision.json`:

```swift
let model = try SystemOneDecisionModel(
    baseURL: URL(string: "http://127.0.0.1:8000")!,
    modelID: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
    capabilities: DecisionCapabilities(
        maximumQuestions: 512,
        maximumChoiceOptions: 256,
        maximumScoreLevels: 256,
        probabilitySource: .native
    )
)
```

By default, the server reads each question with its own copy of the state,
which the model card calls accuracy mode.
vLLM and SGLang also have a throughput mode,
which reads the state once for all the questions in a request.
In that mode, the state can't attend to the questions, so answers can change.
To use throughput mode for every request, add this field to `extraBody`:

```swift
extraBody: ["read_kwargs": ["decision_attention_layout": "state_sees_no_questions"]]
```

To use it for one request,
set the same field in `options[custom: SystemOneDecisionModel.self]`.
The package has no preset for this model,
because the limits and the mode depend on the server:

- `transformers serve` 5.23 accepts at most 64 questions,
  and at most 26 options or levels in a question,
  so pass `maximumQuestions: 64`, `maximumChoiceOptions: 26`, and `maximumScoreLevels: 26`.
  It rejects `read_kwargs`, so it has accuracy mode only.
  It also rejects a JSON state that is a number, a Boolean, or `null`.
  Its decision models don't include this architecture,
  so it loads the model only from the checkpoint's own Python files,
  which needs `transformers serve --trust-remote-code`.
  That option runs the repository's Python code on the server,
  so review `modeling_nemotron_decision.py` and `decision_utils.py` at a pinned revision
  before you turn it on.
- Each server also limits the tokens in one read,
  such as vLLM's `--max-model-len`.
  The model can't check this limit before it sends a request.

An option without a description is sent with a `null` meaning,
which the checkpoint's `decision_utils.py` writes into the prompt as `null`,
and which vLLM documents for a choice without a description.
The checkpoint reads text and JSON only,
so don't set an image encoding.
The tests check the request bytes and a response that follows vLLM's documentation;
no server has been run against them.

### Gemini

`GeminiDecisionModel` sends each batch to `POST /v1beta/decisions`
on the [Gemini Decisions API](https://aistudio.google.com/docs/decisions-api).
The API key comes from `GEMINI_API_KEY`, or you can pass it to the initializer:

```swift
let model = GeminiDecisionModel()
let session = DecisionSession(model: model, state: .text(ticket))
let urgent = try await session.probability(of: "Does this convey urgency?")
```

The model defaults to `gemini-decision-2`,
which Google released in preview on December 15, 2026.
To keep the earlier model, pass its identifier:

```swift
let model = GeminiDecisionModel(modelID: "gemini-decision-1")
```

Google says that the upgrade
["isn't a drop-in swap for thresholded logic"](https://aistudio.google.com/docs/decisions-api).
Decision 2 returns binary probabilities from 0 through 1,
and its score confidence reflects how closely the level probabilities
cluster around the score,
in place of the largest level probability.
Recalibrate the thresholds that you tuned for `gemini-decision-1`
on labeled data before you switch.

A text state is sent as the input text,
and a JSON state is sent as compact JSON text with sorted keys.
The model sends the questions in batch order
and each choice question's options in the question's order,
and sorts the other object keys,
so the same request always has the same bytes.
A request can have at most 1,000 questions,
a choice must have 2 to 255 options,
and a score must have 2 to 255 non-empty levels.
The session checks these limits before it sends a request,
and the model checks Gemini's rules for option names and score levels.
If Gemini blocks the input, the model throws a `DecisionError` with the kind `guardrailViolation`.

To ask about images, audio, video, or PDF documents,
pass a state of text and attachment segments:

```swift
let state = DecisionState.segments([
    .text("A photo from a customer's damage claim:"),
    .attachment(DecisionState.Attachment(imageData: jpeg, mimeType: "image/jpeg")),
    .attachment(DecisionState.Attachment(documentURL: receiptURL)),
])
let session = DecisionSession(model: GeminiDecisionModel(), state: state)
let damaged = try await session.probability(of: "Is the item damaged?")
```

The model sends the segments in order as Gemini content blocks.
Gemini joins adjacent text blocks with no separator,
so the model joins adjacent text segments with a newline.
Attachment URLs must use HTTPS,
and the model checks MIME types against Gemini's documented types,
which include only PDF for documents.
Inline data can total at most 100 MB in one request, and each inline PDF can be at most 50 MB.
The model rejects an empty input, including text with only whitespace,
an attachment with no data,
and a JSON state with NaN or an infinity.
Only Gemini checks the context window and the sizes of files at URLs.

Gemini reads images, videos, and PDF documents at a resolution that you can choose.
A higher resolution uses more input tokens.
Set a resolution for each kind of attachment in the Gemini custom options:

```swift
var options = DecisionOptions()
options[custom: GeminiDecisionModel.self] = .init(
    imageResolution: .high,
    documentResolution: .low
)
let session = DecisionSession(model: GeminiDecisionModel(), state: state, options: options)
```

The values are `low`, `medium`, `high`, and `ultraHigh`.
A resolution applies to every attachment of its kind in the request.
A kind without a resolution is sent without one, so Gemini uses its default;
Google documents `medium` as the default for PDF documents.

The options have no audio resolution,
because Gemini rejects a `resolution` field on an audio block with HTTP 400.
Gemini also rejects `ultra_high` for a PDF document with HTTP 400,
so the model rejects a `documentResolution` of `ultraHigh`
before it sends a request with a document.
The model rejects a `videoResolution` of `ultraHigh`
before it sends a request with a video.
That restriction is this package's choice,
because Google's guide shows `ultra_high` only for images;
it has not been checked against Gemini.
The model checks a resolution only when the request has an attachment of its kind.
Google documents `resolution` in its examples for `gemini-decision-2`.

Gemini's probabilities and confidence values are returned unchanged,
including the confidence value of a binary answer.
`gemini-decision-1` clamps the probability of a binary answer to 0.01 through 0.99,
so its binary answers are never 0 or 1;
`gemini-decision-2` returns the full range.
The response usage includes Gemini's input token counts for each modality
in `inputTokenCountsByModality`,
keyed by the modality strings that Gemini sends, such as `text`, `image`, and `audio`.
Gemini counts the tokens of a PDF document as `image`.
The dictionary is empty if the counts are missing, malformed, or negative.
Failed requests with HTTP status 429, 503, or 529 are retried with the `retryPolicy`,
which defaults to `RetryPolicy.default`;
pass `retryPolicy: .never` to disable retries.

### OpenAI

`OpenAIDecisionModel` sends each batch to `POST /v1/decisions`
on OpenAI's [Decisions API](https://developers.openai.com/api/docs/guides/decisions).
The API key comes from `OPENAI_API_KEY`, or you can pass it to the initializer:

```swift
let model = OpenAIDecisionModel()
let session = DecisionSession(model: model, state: .text(ticket))
let urgent = try await session.probability(of: "Does this convey urgency?")
```

The model defaults to `gpt-6-luna`,
which OpenAI documents as the only model for the Decisions API.
The base URL includes the API version, as in AnyLanguageModel's `OpenAILanguageModel`,
and defaults to `https://api.openai.com/v1/`.
Failed requests with HTTP status 429, 503, or 529 are retried with the `retryPolicy`,
which defaults to `RetryPolicy.default`.

A request can have at most 400 questions,
a choice must have 2 to 255 options,
and a score must have 2 to 10 levels.
The session checks these limits before it sends a request.
OpenAI's `predicate` questions have no field for binary criteria,
so the model rejects a binary question with `BinaryCriteria`
with the kind `unsupportedQuestion`.
Put the criteria in the instructions instead.
A choice option is sent as a string `value` with its `description`,
and a score level as a `label` with its `description`.
The API also accepts Boolean option values;
the model does not send them,
and an answer with a Boolean value fails its decision with the kind `decodingError`.

A text state is sent as the input string.
A JSON object, or an array of JSON objects, is sent as an `input_json` part.
OpenAI documents limits for that part:
32 levels of containers, 10,000 values, and 256 KiB of compact UTF-8 JSON.
The model does not check them; OpenAI does.
A JSON string is sent as its text, without JSON quotes,
so `.json(.string("true"))` and `.json(.bool(true))` send the same input.
Any other JSON value is sent as compact JSON text with sorted keys.
A JSON value that can't be encoded, such as a number that isn't finite,
throws a `DecisionError` with the kind `invalidRequest` before any request is sent.
To ask about images, pass a state of text and image segments:

```swift
let state = DecisionState.segments([
    .text("A photo from a customer's damage claim:"),
    .attachment(DecisionState.Attachment(imageData: jpeg, mimeType: "image/jpeg")),
])
var options = DecisionOptions()
options[custom: OpenAIDecisionModel.self] = .init(imageDetail: .high)
let session = DecisionSession(model: OpenAIDecisionModel(), state: state, options: options)
let damaged = try await session.probability(of: "Is the item damaged?")
```

The model sends the segments in order as one user message,
with adjacent text segments joined by a newline.
Image data is sent as a data URL,
and an image URL must use HTTP or HTTPS.
The model rejects other attachment kinds,
other URL schemes, and an image with no data before it sends a request.
OpenAI documents no limit on the number of images, so only OpenAI checks it.
`imageDetail` is `low`, `high`, `auto`, or `original`;
without it, OpenAI uses `auto`.

`DecisionOptions.cacheKey` is sent as `prompt_cache_key`,
and `userID` as `safety_identifier`.
OpenAI documents limits of 64 and 128 characters,
which the model counts as Unicode scalars, as the Gemini backend does for option names.
How OpenAI counts them is not verified.
Use `extraBody` in the custom options for other request fields,
such as `prompt_cache_options`.
It cannot set `model`, `input`, `questions`, `prompt_cache_key`, or `safety_identifier`.

OpenAI's probabilities and confidence values are returned unchanged.
A binary answer has no confidence value, so its `confidence` is `nil`.
A `refusal` answer fails only its question's decision, with the kind `refusal`.
`cached_tokens` is returned as `cachedInputTokenCount`,
which OpenAI includes in `inputTokenCount`.
Other usage fields, such as `total_tokens` and `cache_write_tokens`,
are in the response's `metadata`.

### Custom backends

To add a backend, conform a type to `DecisionModel`
and return an executor that conforms to `DecisionModelExecutor`.
The executor gets each batch as a `DecisionRequest`,
which holds the state, the questions, and the options:

```swift
struct MyDecisionModel: DecisionModel {
    struct CustomOptions: CustomDecisionOptions {
        var temperature: Double?
    }

    var modelID: String { "my-model" }
    var capabilities: DecisionCapabilities { DecisionCapabilities() }

    func makeExecutor() -> any DecisionModelExecutor { Executor() }

    struct Executor: DecisionModelExecutor {
        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            let temperature = request.options[custom: MyDecisionModel.self]?.temperature
            // Answer request.questions about request.state.
        }
    }
}
```

Omit `CustomOptions` if the model has no options of its own.

Build each answer with a public initializer,
such as `.binary(Binary(probability: 0.92))`,
`.choice(Choice(value: "billing", distribution: outcomes, confidence: 0.5))`,
or `.score(Score(value: 1.2, probabilities: [0.1, 0.6, 0.3], confidence: 0.4))`.
Return one decision for each question, in the order of the questions:

```swift
return DecisionSession.Response(
    modelID: "my-model",
    decisions: answers.map { DecisionSession.Decision(.success($0)) },
    usage: DecisionSession.Usage(inputTokenCount: inputTokens)
)
```

Put an error that belongs to one question, such as a refusal,
in that question's decision with `.failure(error)`,
and throw an error that concerns the whole request.
Leave a `Usage` or `Diagnostics` field `nil` if the backend doesn't measure it,
and put provider fields that have no typed property in `metadata`.
The session checks each answer against its question,
orders a choice's outcomes as the question's options,
fills in a score's levels,
and sets each decision's `id` and each error's `questionIndex`,
so the executor can list the outcomes in any order and leave the levels out.
Add an `@unknown default` case to a `switch` over `request.questions`,
and throw `DecisionError.unsupportedQuestion` there.
Later versions can also add cases to `DecisionState`, `DecisionState.Segment`,
`DecisionState.Attachment.Kind`, and `DecisionState.Attachment.Source`.
Add an `@unknown default` case to a `switch` over `request.state`,
its segments, or an attachment's kind or source,
and throw `DecisionError.unsupportedState(_:)` there.

## Calibration and confidence

Raw probabilities from language models are often overconfident.
Local backends accept a `Calibration` that applies a temperature
to every answer and a bias to binary answers:

```swift
var model = MLXDecisionModel(modelID: "mlx-community/Qwen3-4B-Instruct-2507-4bit")
model.calibration = Calibration(temperature: 6.5, binaryBias: 1.0)
```

The temperature must be finite and greater than 0.
Decoding a `Calibration` with any other temperature throws a `DecodingError`,
and creating one or setting its `temperature` stops the process,
so check a value that your code computes before you use it.

Fit a calibration on data that is separate from the data you evaluate.
The values above come from one historical fit and are an example,
not a recommended setting.

Local answers report confidence as
$1 - H(p) / \log n$,
the normalized complement of the
[entropy](https://en.wikipedia.org/wiki/Entropy_(information_theory))
of the answer probabilities,
with $n = 2$ for the "yes" and "no" of a binary answer.
This measures how concentrated the distribution is,
not the probability that the answer is correct.
The model can be confident and wrong,
so measure the error rate on your own data before you choose a threshold.
Jev, other System One servers, Gemini, and OpenAI compute confidence with their own formulas,
so do not compare confidence values between backends.
A remote binary answer has a confidence of `nil` if the server sends none or sends `null`.
A remote binary confidence outside -0.01 through 1.01, or one that isn't a number,
fails the answer's decision.

Each local answer also reports an allowed-answer mass in its decision's `diagnostics`:
the share of next-token probability that fell on the answer labels before normalization.
A low value means that the model wanted to reply with something else.

## Limitations

- Wire compatibility with Jev, Ollama, Gemini, and OpenAI is tested against fixtures, not live services.
  A live Gemini test runs when `GEMINI_API_KEY` is set,
  and a live OpenAI test runs when `OPENAI_API_KEY` is set.
  Two OpenAI fixtures are recordings from December 17, 2026:
  a successful response from `gpt-6-luna`
  and an HTTP 400 error body for a question with an unknown type.
  The other OpenAI fixtures are synthetic,
  built from OpenAI's documented examples.
- Calibration was fitted on two tasks.
  Whether it transfers to other tasks is untested.
- Do not rely on typed output alone to resist injected instructions.
- The MLX backend's standard format and the Core AI backend
  encode the text of a control token in the state or a question, such as `<|im_end|>`,
  as the control token itself,
  so a state from an untrusted source can end the user's turn and start another.
  Remove such text before you create the state.
- Inference is not optimized beyond prefix caching and the MLX backend's batches of prompts.

## Migrating from version 0.11

Version 1.0 changes the API in the ways below.
Most code that asks questions,
such as `session.probability(of:)`, `session.choice(_:from:)`,
or `.binary(instructions:criteria:)`, compiles unchanged.

### Questions and answers

Each case of `Question` and `Answer` holds a payload structure
in place of associated values.
Code that builds questions with `.binary(instructions:criteria:)`,
`.choice(instructions:options:)`, or `.score(instructions:levels:)` compiles unchanged.
Code that matches the cases needs these changes:

- `case .choice(let instructions, let options)` becomes `case .choice(let question)`,
  with `question.instructions` and `question.options`.
  The binary and score cases change in the same way.
- A score question's levels are `ScoreLevel` values.
  `levels[i]` becomes `levels[i].label`.
- `case .binary(let probability)` becomes `case .binary(let binary)`,
  with `binary.probability`.
- `case .choice(let name, let probabilities, let confidence)` becomes `case .choice(let choice)`,
  with `choice.value`, `choice.probability(of:)`, and `choice.confidence`.
  `probabilities["name"]` returned `nil` for a name that isn't an option,
  but `choice.probability(of:)` returns 0.
  To tell a missing option from one with a probability of 0,
  look the option up in `choice.distribution`.
- `case .score(let value, let probabilities, let legend, let confidence)`
  becomes `case .score(let score)`.
  The `legend` is removed; `score.levels` holds the question's levels.
- `Score.levels` is `[ScoreLevel]`, so `score.levels[i]` becomes `score.levels[i].label`.
  A comparison with an array of string literals, such as `score.levels == ["Calm", "Angry"]`,
  compiles unchanged.
- A bare reference to a case name, such as `let make = Question.binary`,
  now selects the case constructor, of type `(BinaryQuestion) -> Question`,
  so a later call such as `make("Urgent?", nil)` doesn't compile.
  Use a closure, as in `let make = { Question.binary(instructions: $0, criteria: $1) }`,
  or the full name, `Question.binary(instructions:criteria:id:)`,
  which takes the question's identifier as a third argument.
  The same applies to `Question.choice` and `Question.score`.
- A backend that built answers with the old case constructors,
  such as `.binary(probability: p)` or `.choice(name:probabilities:confidence:)`,
  builds them with the [public initializers](#custom-backends) instead,
  as in `.binary(Binary(probability: p))`.
  A reference such as `Answer.binary(probability:)` has no replacement with the same name;
  use a closure, as in `let make: (Double) -> Answer = { .binary(Binary(probability: $0)) }`.
- Version 0.11 ignored a remote binary answer's `confidence`.
  Now a confidence outside -0.01 through 1.01, or one that isn't a number,
  fails the answer's decision, as an out-of-range choice or score confidence does.
  A missing or `null` confidence still succeeds, with a `confidence` of `nil`.

### Responses

A response holds a decision for each question
in place of an array of answers and a parallel array of diagnostics:

- `response.answers[1]` becomes `try response.decisions[1].answer` or `try response.answers()[1]`.
  The first form throws only that question's error,
  and the second throws the first error in the batch.
- `response.diagnostics[i]` becomes `response.decisions[i].diagnostics`,
  which is optional, as are its four fields.
  A backend that leaves out `duration` now gets `nil`, not `.zero`,
  so its diagnostics aren't equal to diagnostics with a `duration` of `.zero`.
- A batch with a refusal or a malformed answer no longer throws from `decide(_:)`.
  Check each decision, or call `answers()` to throw as before.
- A System One `refusal` answer has the kind `refusal`,
  where version 0.11 failed the whole response with the kind `decodingError`.
  A `catch` for `decodingError` no longer catches it,
  in a batch or in a call that asks one question.
  Catch the kind `refusal` too.
- A System One response's `usage.cached_tokens` is now read as `cachedInputTokenCount`.
  Version 0.11 ignored the field,
  but now a value that isn't an integer, such as `"96"`, fails the whole request
  with the kind `decodingError`.
  A server must send an integer or leave the field out.
- `response.usage.inputTokenCount` and `outputTokenCount` are `Int?`,
  and `Usage()` has `nil` counts, not 0.
  Unwrap them, as in `response.usage.inputTokenCount ?? 0`, where 0 is the right default.
- `Response` stays `Hashable`, and the new `Decision` type is `Hashable`,
  with the equality that [Batches](#batches) describes.
- A backend builds a response with
  `Response(modelID:decisions:usage:metadata:)`,
  wrapping each answer as `Decision(.success(answer), diagnostics: diagnostics)`.
  `Response(modelID:answers:usage:diagnostics:)` is removed.

### Function references and protocol conformances

Version 1.0 removes the overloads that kept older parameter lists,
and gives the remaining parameters default values,
as [API compatibility](#api-compatibility) describes.
Calls compile unchanged, but these uses change:

- A reference to a method or initializer as a function value
  includes every parameter of the declaration,
  including parameters with default values.
  `Question.binary(instructions:criteria:)`, `DecisionSession.init(model:state:)`,
  and `session.score(_:levels:)` no longer compile.
  Use the full name, such as `session.score(_:levels:options:)`, or a closure.
  The same applies to the initializers of `DecisionSession.Usage`, `DecisionCapabilities`,
  `SystemOneDecisionModel`, and `MLXDecisionModel`.
- A protocol requirement that a `DecisionSession` method met no longer has a witness
  if it leaves out `options:` or takes it as `DecisionOptions`.
  Each method has one declaration, whose `options:` parameter is `DecisionOptions?` with a default value,
  and a default argument doesn't create a shorter method.
  For example, `extension DecisionSession: Scoring {}` fails
  for a requirement `func score(_ text: String, levels: [String]) async throws -> Score`,
  and also for `func score(_ text: String, levels: [String], options: DecisionOptions) async throws -> Score`.
  The same applies to `decide`, `probability`, and `choice`.
  Change the requirement's parameter to `options: DecisionOptions?`,
  or implement the requirement with a method that calls the session.
- `GeminiDecisionModel.init` and `SystemOneDecisionModel.ollama(…)` have a new `retryPolicy:` parameter,
  so the references `GeminiDecisionModel.init(baseURL:apiKey:modelID:session:)`
  and `SystemOneDecisionModel.ollama(modelID:baseURL:apiKey:keepAlive:session:)` don't compile.
  Add `retryPolicy:` to the name or use a closure.
- `GeminiDecisionModel` now has its own `CustomOptions` type, in place of `Never`.
  A generic function constrained to `M.CustomOptions == Never` no longer accepts it.
  Remove the constraint if the function doesn't read options.
- `RetryPolicy` is no longer a `Sequence`,
  and its `Retrier` iterator and `makeIterator()` are no longer public.
  If your code reads the delays from a policy,
  compute them from its `strategy`, `maximumInterval`, `maximumRetries`, and `timeout`.

### Enumerations

- Later versions can add cases to `Question`, `Answer`,
  `DecisionState`, `DecisionState.Segment`,
  `DecisionState.Attachment.Kind`, `DecisionState.Attachment.Source`,
  `DecisionState.Attachment.ImageEncodingError`,
  `GeminiDecisionModel.MediaResolution`, and `RetryPolicy.Strategy`.
  With Swift 6.2.3 or later, a `switch` over one of them in your package
  that has no fallback case is an error in the Swift 6 language mode
  and a warning in the Swift 5 language mode.
  Add an `@unknown default` case rather than `default`,
  so that the compiler still warns about a known case that the `switch` leaves out.
  A backend can throw `DecisionError.unsupportedQuestion` or `DecisionError.unsupportedState(_:)` there.
- `MLXDecisionModel.PromptFormat` has a new case, `.nemotronDecision(layout:)`.
  A `switch` that lists the three 0.11 cases and `@unknown default` now warns about it;
  add a case for it.
- `JSONValue` has the same cases as `JSONValue` in AnyLanguageModel:
  `case number(Double)` becomes `case int(Int)` and `case double(Double)`.
  Decoding tries `Int` first, then `Double`,
  and fails for a number that neither type can hold, such as `1e400`.
  `JSONDecoder` reads a whole number such as `27.0` as an `Int`,
  so it decodes as `.int`.
  An integer literal creates `.int` and a floating-point literal creates `.double`,
  and `.int(27)` isn't equal to `.double(27)`.
  Replace a pattern such as `case .number(let x)` with a case for each.
  The two packages still declare separate types,
  so a file that imports both must qualify the name, such as `AnyDecisionModel.JSONValue`.
- Some code that compiles unchanged now gives different results because of the `JSONValue` cases:
  - A floating-point literal with a whole value, such as `let state: JSONValue = 27.0`,
    is now `.double(27)`, which the d1 and Clef prompts write as `27.0`, as Python does.
    Version 0.11 wrote `27`.
    Use `.int(27)` or the literal `27` to keep the earlier text.
  - The Ollama factory stores `keepAlive:` as `.double` in `extraBody["keep_alive"]`,
    so `model.extraBody["keep_alive"] == -1` is `false` for `keepAlive: -1`.
    Compare with `.double(-1)` or `-1.0`,
    or keep the `keepAlive` value that you passed.
  - An integer literal larger than 2^53, such as `9007199254740993`,
    is now sent exactly in a state or `extraBody`.
    Version 0.11 rounded it to the nearest `Double`.

### Errors

Version 1.0 gives each factory the name of the kind it creates,
and removes the error type that duplicated a kind:

- `DecisionError.inputBlocked(reason:message:)` becomes
  `DecisionError.guardrailViolation(reason:message:)`.
  The error is the same.
- `DecisionError.requestFailed(statusCode:detail:headers:)` becomes
  `DecisionError(response:body:)`,
  which takes an `HTTPResponse` and the body as `Data`.
  It maps the status code to a kind in the same way.
  A file that creates an `HTTPResponse` needs `import HTTPTypes`,
  and its target needs the `HTTPTypes` product
  of [swift-http-types](https://github.com/apple/swift-http-types).
- `catch let error as SystemOneDecisionModel.ConfigurationError`
  around the `SystemOneDecisionModel` initializer becomes
  `catch let error as DecisionError where error.kind == .unsupportedOption`.
  The message names the key.

Version 1.0 also throws `DecisionError.unsupportedState`
for a JSON state with NaN or an infinity
in the package's standard local prompt and in Gemini requests.
In version 0.11, the standard prompt left the whole state out and the model still answered,
and Gemini's error said that the input was empty.

### Backends

- Version 1.0 removes `JevDecisionModel` and `OllamaDecisionModel`.
  Call `SystemOneDecisionModel.jev(…)` or `SystemOneDecisionModel.ollama(…)`
  with the same arguments.
  Without request options, a factory sends the same request as the type that it replaces would send in 1.0.
  The requests still differ from those of 0.11
  in the order of questions and options, as the next item describes,
  and in the precision of large integers, as [Enumerations](#enumerations) describes.
  The 0.11 types ignored `options[custom: SystemOneDecisionModel.self]`,
  but the factories apply its `extraBody` and `extraHeaders` to each request.
  If your session or request options set them,
  the request changes: for example, `extraBody["keep_alive"]` replaces the `keepAlive:` value,
  and a reserved key, such as `Authorization`, throws before the request is sent.
  The members of the removed types have these replacements:
  - `JevDecisionModel.RetryPolicy` becomes the top-level `RetryPolicy`.
  - `JevDecisionModel.defaultBaseURL` and `OllamaDecisionModel.defaultBaseURL` have no public replacement.
    Read `baseURL` on a model from the factory with the default URL,
    as in `SystemOneDecisionModel.jev().baseURL`.
  - `OllamaDecisionModel.keepAlive` has no replacement.
    Keep the value that you pass to `keepAlive:` if you need it later.
  - `environmentAPIKey()` has no replacement.
    Read `TYPESAFE_AI_API_KEY` (or `TYPESAFE_API_KEY`) for Jev
    and `OLLAMA_API_KEY` for Ollama.
- System One and Gemini requests send the questions in batch order
  and each choice question's options in the question's order.
  Version 0.11 sorted the keys of a System One request,
  so options were in name order and question `"10"` came before `"2"`,
  and a Gemini request had no fixed order.
  A server that reads position can return different probabilities.
- `LlamaDecisionModel` encodes the text of a control token in the state or a question,
  such as `<|im_end|>`, as ordinary text, except with an RWKV vocabulary.
  Version 0.11 encoded it as the control token,
  so the probabilities for such a state or question change.
- `GeminiDecisionModel` defaults to `gemini-decision-2`.
  Pass `modelID: "gemini-decision-1"` to keep the earlier model,
  and see [Gemini](#gemini) before you switch.
- A `Calibration` temperature must be finite and greater than 0 wherever it is set.
  Version 0.11 checked only the initializer, and accepted infinity there.
  Now decoding an invalid temperature throws a `DecodingError`,
  and assigning one to `temperature` stops the process.
- `GeminiDecisionModel` retries HTTP 429, 503, and 529 with `RetryPolicy.default`.
  Pass `retryPolicy: .never` if you retry the requests yourself.
- `LlamaDecisionModel` throws for a null character (U+0000)
  in a text state, a question, or the system prompt.
  Version 0.11 left out the rest of the message after the character.
- The `CoreAI` trait accepts only coreai-kit 0.8.1 and later 0.8 releases,
  and the package needs swift-huggingface 1.0 or later,
  as [Installation](#installation) describes.
- `LlamaDecisionModel` throws `DecisionError.modelUnavailable`
  for a GGUF file that has no chat template.
  Version 0.11 used the ChatML format for such a file.
  If the model was trained on ChatML,
  add the template to the file's `tokenizer.chat_template` value,
  for example with llama.cpp's `gguf_new_metadata.py --chat-template`.

## Development

The repository uses [mise](https://mise.jdx.dev/) tasks:

| Task | Description |
| --- | --- |
| `mise run setup` | Resolve package dependencies. |
| `mise run lint` | Check Swift formatting. |
| `mise run format` | Format Swift files. |
| `mise run build:ios` | Build for iOS. |
| `mise run build:linux` | Build and test in Docker on Linux. |
| `mise run build` | Build the core library. |
| `mise run build:mlx` | Build with the MLX trait. |
| `mise run build:coreai` | Build with the CoreAI trait. |
| `mise run build:llama` | Build with the Llama trait. |
| `mise run test` | Run the tests without MLX. |
| `mise run test:mlx` | Run the MLX integration tests. Downloads Qwen3 4B. |
| `mise run test:mlx:head` | Run the MLX decision head integration tests. Downloads Clef-flash 4-bit. |
| `mise run test:mlx:d1` | Run the Liquid AI d1 integration tests. Downloads d1-3B 8-bit. |
| `mise run test:mlx:nemotron` | Run the Nemotron 3.5 Decision integration tests. Needs `MLX_NEMOTRON_MODEL_DIRECTORY`. |
| `mise run test:mlx:sensenova` | Run the SenseNova Decision integration tests. Needs `MLX_SENSENOVA_MODEL_DIRECTORY`. |
| `mise run test:coreai` | Run the Core AI integration tests. Downloads Qwen3 0.6B. |
| `mise run test:llama` | Run the tests with the Llama trait. Set `LLAMA_MODEL_PATH` to a GGUF file for inference tests. |

MLX tasks need Xcode's Swift 6.4 or later and the Metal compiler.
Core AI tasks need Xcode 27, and their integration tests run only on macOS 27.
Set `MLX_HEAD_MODEL_DIRECTORY`, `MLX_D1_MODEL_DIRECTORY`, or `COREAI_MODEL_BUNDLE`
to test a model from a local directory.
The Nemotron tests need `MLX_NEMOTRON_MODEL_DIRECTORY`,
set to an 8-bit conversion made as in
[NVIDIA Nemotron 3.5 Decision on MLX](#nvidia-nemotron-35-decision-on-mlx).
The SenseNova tests need `MLX_SENSENOVA_MODEL_DIRECTORY`,
set to an 8-bit conversion made as in
[SenseNova Decision on MLX](#sensenova-decision-on-mlx).

### API compatibility

The package follows [Semantic Versioning](https://semver.org) for its source API.
In version 1.x, a new parameter with a default value is not a breaking change.
Add it to the existing declaration, after the parameters it relates to,
and do not add an overload to keep the old parameter list.
A call that leaves the parameter out compiles unchanged.
A reference to the declaration as a function value,
such as `DecisionSession.init(model:state:options:)`,
names every parameter, so it can stop compiling.
A client protocol whose requirement the declaration meets
can also stop compiling,
because a default argument doesn't create a declaration without the parameter.
The package does not keep such references and conformances working across minor versions.

A minor release in version 1.x can raise the required version of coreai-kit.
`CoreAIDecisionModel` has public properties of the types `ModelStore` and `EngineVariant`,
which come from that 0.x package,
so a new minor release of coreai-kit can change them.

Use an overload only for a parameter of a different type,
such as `[String]` and `ScoreLevel` levels,
and check that literals and references still select one overload.
The `ScoreLevel` levels are generic, as `some Collection<ScoreLevel>`,
so that the compiler prefers the `[String]` overload when both match.
A generic parameter has no single type for an implicit member expression,
such as `.init(slice)`, so a caller names the type, as in `Array(slice)`.
Do not use `@_disfavoredOverload`.
Removing or renaming a parameter, changing its type,
or changing what its default value does is a breaking change and waits for version 2.0.

## Related projects

- [AnyDecisionModel-Examples](https://github.com/mattt/AnyDecisionModel-Examples):
  a ticket-routing command-line tool, Chess and Emoji Magnet macOS apps,
  and evaluation tools for this package.
- [Kev](https://github.com/jaredpalmer/kev):
  small Jev-like decision models with training code, evaluation data, and a System One server.
- [SemIf](https://github.com/TheoLeeCJ/SemIf) and
  [jev-ood-calibration](https://github.com/scienthoon/jev-ood-calibration):
  test sets for decision models, with published Jev results.

## Acknowledgments

The HTTP helpers, Linux request coordination, lock, test stub,
and model-loading patterns are adapted from
[AnyLanguageModel](https://github.com/huggingface/AnyLanguageModel),
licensed under the Apache License, Version 2.0.

The prompt text, option codes, and escaping rules in `SenseNovaDecisionPrompt.swift`,
and the prompts in its test fixture,
are ported from the inference code of
[SenseNova Decision 4B](https://huggingface.co/sensenova/SenseNova-Decision-4B),
which SenseNova provides under the Apache License, Version 2.0.
They were changed from Python to Swift, and cover text questions only.
SenseNova's notice says that the model is based on Qwen3.5,
Copyright 2026 Alibaba Cloud, licensed under the Apache License, Version 2.0.
This repository's [LICENSE](LICENSE) has the text of that license.

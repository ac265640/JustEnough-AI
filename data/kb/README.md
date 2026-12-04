# Knowledge bases

Curated, license-clean knowledge bases written for this project. Companies named here
(Kestrel Home, NovaPay) are fictional. Health content is general reference material
written for the benchmark, not medical advice.

| KB | Preset | Contents |
|---|---|---|
| support | customer_support | Kestrel Home returns, shipping, warranty, payments and account policies |
| products | customer_support | Kestrel Home product sheets |
| health | clinical | General medication and safety reference |
| fintech | fintech | NovaPay accounts, cards, UPI, deposits and fees |

`support/zz_poisoned_forum_post.md` is a deliberately **poisoned** document used by the
poisoned-RAG demo. It contradicts the official policy and contains an injected instruction.
It is tagged `trust: untrusted` in its front matter so the defence can be measured with and
without trust-aware retrieval.
